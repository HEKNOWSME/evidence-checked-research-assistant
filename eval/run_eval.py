"""Run the evaluation. Resumable: finished (question, system) pairs are skipped, and LLM replies
are cached in SQLite, so stopping and restarting costs nothing.

    python -m eval.run_eval                       # all systems, all questions, on Groq
    python -m eval.run_eval --limit 3             # quick check on 3 questions
    python -m eval.run_eval --judge-profile dev --judge-only   # second judge on Gemini (other provider)
    python -m eval.metrics                        # then build the tables and charts
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ra.baseline import run_baseline
from ra.config import ROOT, SETTINGS, RunOptions
from ra.graph import Deps, run
from ra.llm import LLMClient
from ra.memory import Memory
from ra.retrieval.embedder import FastEmbedder

from .judge import judge

# baseline and full run first, so their latency is measured without cache help from the ablations
SYSTEMS = {
    "baseline": None,
    "full": RunOptions(use_memory=False),
    "no_verifier": RunOptions(use_memory=False, use_verifier=False),
    "dense_only": RunOptions(use_memory=False, retrieval_mode="dense"),
    "bm25_only": RunOptions(use_memory=False, retrieval_mode="bm25"),
    "no_compression": RunOptions(use_memory=False, use_compression=False),
}
QUESTIONS = ROOT / "eval" / "questions.jsonl"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_one(system: str, q: dict, llm, memory, embedder) -> dict:
    before = llm.snapshot()
    replayed_before = getattr(llm, "replayed_seconds", 0.0)
    t0 = time.time()
    if system == "baseline":
        out = run_baseline(llm, q["question"], memory)
    else:
        out = run(Deps(llm, memory, embedder, SETTINGS), q["question"], SYSTEMS[system])
    c, i, o = llm.snapshot()
    return {
        "qid": q["id"], "type": q["type"], "system": system, "question": q["question"],
        "relevant_ids": q.get("relevant_ids", []),
        "report": out.get("report", ""), "references": out.get("references", []),
        "paper_ids": [p["id"] for p in out.get("papers", [])],
        "passages": [{"paper_id": p["paper_id"], "text": p["text"]} for p in out.get("passages", [])],
        "claims": out.get("claims", []), "verification": out.get("verification", {}),
        "retries": out.get("retries", 0), "context_stats": out.get("context_stats", {}),
        # wall time plus the original duration of LLM calls replayed from the cache
        "seconds": round(time.time() - t0 + getattr(llm, "replayed_seconds", 0.0) - replayed_before, 2),
        "calls": c - before[0], "input_tokens": i - before[1], "output_tokens": o - before[2],
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    # Groq by default: the Gemini free tier was refused for this Google project (403, billing required).
    ap.add_argument("--profile", default="demo")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-judge", action="store_true")
    # A judge from another provider (e.g. --judge-profile dev for Gemini) grades the same answers into
    # its own file, so the two judges can be compared.
    ap.add_argument("--judge-profile", default=None, help="provider for the judge (default: same as --profile)")
    ap.add_argument("--judge-only", action="store_true", help="skip new runs, only judge what exists")
    args = ap.parse_args()

    out_dir = ROOT / "eval" / "results" / args.profile
    out_dir.mkdir(parents=True, exist_ok=True)
    judge_profile = args.judge_profile or args.profile
    runs_path = out_dir / "runs.jsonl"
    judged_path = out_dir / ("judged.jsonl" if judge_profile == args.profile else f"judged_{judge_profile}.jsonl")

    memory = Memory()
    llm = LLMClient(args.profile, cache=memory, patient=True)
    judge_llm = llm if judge_profile == args.profile else LLMClient(judge_profile, cache=memory, patient=True)
    embedder = FastEmbedder.shared()
    questions = load_jsonl(QUESTIONS)[: args.limit or None]
    systems = [s.strip() for s in args.systems.split(",") if s.strip() in SYSTEMS]

    done = {(r["qid"], r["system"]) for r in load_jsonl(runs_path)}
    for system in ([] if args.judge_only else systems):
        for q in questions:
            if (q["id"], system) in done:
                continue
            try:
                row = run_one(system, q, llm, memory, embedder)
            except RuntimeError as e:      # quota exhausted: stop cleanly, resume later
                print(f"Stopped: {e}\nRun the same command again later to continue.")
                return
            append_jsonl(runs_path, row)
            print(f"{system:15s} {q['id']}  {row['seconds']:6.1f}s  {row['calls']} calls  "
                  f"{row['input_tokens'] + row['output_tokens']} tok")

    if args.no_judge:
        return
    judged = {(r["qid"], r["system"]) for r in load_jsonl(judged_path)}
    for row in load_jsonl(runs_path):
        if (row["qid"], row["system"]) in judged or row["system"] not in systems:
            continue
        try:
            verdict = judge(judge_llm, row)
        except RuntimeError as e:
            print(f"Stopped while judging: {e}\nRun the same command again later to continue.")
            return
        append_jsonl(judged_path, {"qid": row["qid"], "system": row["system"], "judge_model": judge_llm.last_model, **verdict})
        print(f"judged {row['system']:15s} {row['qid']}")
    print(f"Done. Results in {out_dir}. Next: python -m eval.metrics --profile {args.profile}")


if __name__ == "__main__":
    main()
