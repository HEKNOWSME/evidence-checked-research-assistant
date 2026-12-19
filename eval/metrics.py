"""Turn evaluation results into a summary table and charts.

    python -m eval.metrics [--profile demo|dev]

Writes eval/results/<profile>/summary.csv, summary.md, charts/*.png and human_check.csv
(a sample of judged claims to label by hand; fill the `my_label` column with 1 or 0 and rerun to
get judge/human agreement)."""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from ra.config import ROOT  # noqa: E402

from .run_eval import SYSTEMS, load_jsonl  # noqa: E402

LABELS = {"baseline": "Baseline (1 prompt)", "full": "Full system", "no_verifier": "No verifier",
          "dense_only": "Dense only", "bm25_only": "BM25 only", "no_compression": "No compression"}
BLUE, BLUE_LIGHT, INK, INK2, GRID = "#257de0", "#9dc8f7", "#191919", "#666666", "#e6e6e6"


# ---------- per-record metrics ----------
def citation_validity(row: dict) -> float | None:
    """Pipeline: every [n] must point to a reference built from retrieved papers.
    Baseline: every [arXiv:id] must be one of the papers it was actually given."""
    if row["system"] == "baseline":
        cited = re.findall(r"arXiv:(\d{4}\.\d{4,5})", row["report"])
        if not cited:
            return None
        return sum(c in set(row["paper_ids"]) for c in cited) / len(cited)
    body = row["report"].split("**Could not be verified**")[0]
    nums = re.findall(r"\[(\d+)\]", body)
    if not nums:
        return None
    valid = {str(r["n"]) for r in row.get("references", [])}
    return sum(n in valid for n in nums) / len(nums)


def recall(row: dict) -> float | None:
    rel = row.get("relevant_ids") or []
    if not rel:
        return None
    return sum(r in set(row["paper_ids"]) for r in rel) / len(rel)


def evidence_precision(row: dict) -> float | None:
    """Share of the passages given to the LLM that come from the expected papers.
    This is what the retrieval mode (hybrid / dense / BM25) actually changes."""
    rel = set(row.get("relevant_ids") or [])
    if not rel or not row.get("passages"):
        return None
    return sum(p["paper_id"] in rel for p in row["passages"]) / len(row["passages"])


def build_frame(runs: list[dict], judged: list[dict]) -> pd.DataFrame:
    jmap = {(j["qid"], j["system"]): j for j in judged}
    rows = []
    for r in runs:
        j = jmap.get((r["qid"], r["system"]))
        n_claims = len(j["claims"]) if j else 0
        rows.append({
            "qid": r["qid"], "type": r["type"], "system": r["system"],
            "citation_validity": citation_validity(r),
            "supported_rate": (sum(c["supported"] for c in j["claims"]) / n_claims) if j and n_claims else None,
            "flags_uncertainty": j["flags_uncertainty"] if j else None,
            "recall": recall(r),
            "evidence_precision": evidence_precision(r),
            "tokens": r["input_tokens"] + r["output_tokens"], "calls": r["calls"],
            "seconds": r["seconds"], "retries": r.get("retries", 0),
            "compression_ratio": (r.get("context_stats") or {}).get("ratio"),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for system in [s for s in SYSTEMS if s in set(df["system"])]:
        d = df[df.system == system]
        trap = d[d.type == "trap"]["flags_uncertainty"].dropna()
        out.append({
            "system": system,
            "n": len(d),
            "citation_validity": d["citation_validity"].mean(),
            "supported_claim_rate": d["supported_rate"].mean(),
            "trap_handling": trap.mean() if len(trap) else None,
            "recall": d["recall"].mean(),
            "evidence_precision": d["evidence_precision"].mean(),
            "tokens_per_q": d["tokens"].mean(),
            "calls_per_q": d["calls"].mean(),
            # Ablations reuse cached LLM replies, so only baseline and full have honest latency.
            "seconds_per_q": d["seconds"].mean() if system in ("baseline", "full") else None,
            "retry_rate": (d["retries"] > 0).mean() if system != "baseline" else None,
        })
    return pd.DataFrame(out)


# ---------- charts ----------
def _style(ax, title: str, pct: bool) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if pct:
        ax.set_xlim(0, 1.08)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    else:
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))


def _bars(ax, summary: pd.DataFrame, col: str, title: str, pct: bool, fmt: str) -> None:
    d = summary.dropna(subset=[col])
    names = [LABELS[s] for s in d["system"]][::-1]
    vals = list(d[col])[::-1]
    colors = [BLUE if s == "full" else BLUE_LIGHT for s in d["system"]][::-1]
    ax.barh(names, vals, color=colors, height=0.6, edgecolor="white", linewidth=2)
    if len(vals) < 4:   # keep bars thin when a panel has only a few
        ax.set_ylim(-0.5 - (4 - len(vals)), len(vals) - 0.5)
    for y, v in enumerate(vals):
        ax.text(v, y, " " + (f"{v:.0%}" if pct else format(v, fmt)), va="center", fontsize=9, color=INK)
    _style(ax, title, pct)


def charts(summary: pd.DataFrame, out_dir) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    _bars(axes[0], summary, "supported_claim_rate", "Claims backed by the cited text", True, "")
    _bars(axes[1], summary, "citation_validity", "Citations that point to retrieved papers", True, "")
    _bars(axes[2], summary, "trap_handling", "Trap questions flagged", True, "")
    fig.suptitle("Answer quality by system (higher is better; dark bar = full system)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    paths.append(out_dir / "quality.png")
    fig.savefig(paths[-1], dpi=200, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=False)
    _bars(axes[0], summary, "tokens_per_q", "Tokens per question", False, ",.0f")
    _bars(axes[1], summary, "seconds_per_q", "Seconds per question", False, ".1f")
    fig.suptitle("Cost of each system", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    paths.append(out_dir / "cost.png")
    fig.savefig(paths[-1], dpi=200, facecolor="white")
    plt.close(fig)

    retr = summary[summary.system.isin(["full", "dense_only", "bm25_only"])]
    if len(retr):
        fig, ax = plt.subplots(figsize=(6, 2.6))
        _bars(ax, retr, "evidence_precision", "Evidence passages from the expected papers", True, "")
        ax.set_yticks(range(len(retr)), [{"full": "Hybrid (full)", "dense_only": "Dense only",
                                          "bm25_only": "BM25 only"}[s] for s in retr["system"]][::-1])
        fig.tight_layout()
        paths.append(out_dir / "retrieval.png")
        fig.savefig(paths[-1], dpi=200, facecolor="white")
        plt.close(fig)
    return paths


# ---------- human check ----------
def human_check(judged: list[dict], path, n: int = 30) -> float | None:
    if path.exists():
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        labelled = [r for r in rows if r.get("my_label", "").strip() in ("0", "1")]
        if labelled:
            return sum(int(r["my_label"]) == int(r["judge_label"]) for r in labelled) / len(labelled)
        return None
    pool = [(j["qid"], j["system"], c) for j in judged for c in j["claims"]]
    random.Random(7).shuffle(pool)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "system", "claim", "judge_label", "my_label"])
        for qid, system, c in pool[:n]:
            w.writerow([qid, system, c["text"], int(c["supported"]), ""])
    return None


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="demo")
    args = ap.parse_args()
    d = ROOT / "eval" / "results" / args.profile
    runs, judged = load_jsonl(d / "runs.jsonl"), load_jsonl(d / "judged.jsonl")
    if not runs:
        raise SystemExit(f"No runs in {d}. Run: python -m eval.run_eval --profile {args.profile}")

    df = build_frame(runs, judged)
    df.to_csv(d / "per_question.csv", index=False)
    summary = summarise(df)

    # Second judge from another provider (written by run_eval --judge-profile dev), if present.
    second = load_jsonl(d / "judged_dev.jsonl")
    if second:
        df2 = build_frame(runs, second)
        s2 = summarise(df2)[["system", "supported_claim_rate", "trap_handling"]]
        summary = summary.merge(s2.rename(columns={"supported_claim_rate": "supported_claim_rate_gemini",
                                                   "trap_handling": "trap_handling_gemini"}), on="system", how="left")
        both = df.merge(df2[["qid", "system", "supported_rate", "flags_uncertainty"]], on=["qid", "system"],
                        suffixes=("", "_g")).dropna(subset=["supported_rate", "supported_rate_g"])
        if len(both):
            gap = (both["supported_rate"] - both["supported_rate_g"]).abs().mean()
            flags = (both["flags_uncertainty"] == both["flags_uncertainty_g"]).mean()
            (d / "judge_agreement.txt").write_text(f"{len(both)} {gap:.3f} {flags:.3f}", encoding="utf-8")
            print(f"Judges compared on {len(both)} answers: mean gap in supported rate {gap:.1%}, "
                  f"same uncertainty verdict {flags:.0%}.")

    summary.to_csv(d / "summary.csv", index=False)
    (d / "summary.md").write_text(summary.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    agreement = human_check(judged, d / "human_check.csv") if judged else None
    paths = charts(summary, d / "charts")
    print(summary.to_string(index=False))
    if agreement is not None:
        print(f"\nJudge agrees with your labels on {agreement:.0%} of checked claims.")
        (d / "agreement.txt").write_text(f"{agreement:.3f}", encoding="utf-8")
    print("\nCharts: " + ", ".join(str(p) for p in paths))


if __name__ == "__main__":
    main()
