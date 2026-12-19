"""Load evaluation results for the report and slides, and turn them into plain sentences.
Every number in the documents comes from here, so nothing is typed in by hand."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ra.config import ROOT

RESULTS = ROOT / "eval" / "results"
NAMES = {"baseline": "Baseline (1 prompt)", "full": "Full system", "no_verifier": "No verifier",
         "dense_only": "Dense only", "bm25_only": "BM25 only", "no_compression": "No compression"}


class Results:
    def __init__(self, profile: str | None = None):
        # The main run is on Groq ("demo"); use Gemini ("dev") results only if they exist.
        profile = profile or ("dev" if (RESULTS / "dev" / "summary.csv").exists() else "demo")
        self.profile = profile
        self.dir = RESULTS / profile
        path = self.dir / "summary.csv"
        self.summary = pd.read_csv(path) if path.exists() else None
        self.charts = {p.stem: p for p in (self.dir / "charts").glob("*.png")} if self.ready else {}
        groq = RESULTS / "demo" / "summary.csv"
        self.groq = pd.read_csv(groq) if profile == "dev" and groq.exists() else None
        judged = self.dir / "judged.jsonl"
        self.judge_models: dict[str, int] = {}
        if judged.exists():
            import json
            for line in judged.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    m = json.loads(line).get("judge_model") or "unknown"
                    self.judge_models[m] = self.judge_models.get(m, 0) + 1
        agr = self.dir / "agreement.txt"
        self.agreement = float(agr.read_text()) if agr.exists() else None

    @property
    def ready(self) -> bool:
        return self.summary is not None and len(self.summary) > 0

    def get(self, system: str, col: str):
        if not self.ready:
            return None
        row = self.summary[self.summary.system == system]
        if row.empty or pd.isna(row.iloc[0][col]):
            return None
        return float(row.iloc[0][col])

    def n_questions(self) -> int:
        return int(self.summary["n"].max()) if self.ready else 0

    def table(self) -> list[list[str]]:
        """Rows for a results table: system, supported, citations, traps, tokens, seconds."""
        def pct(v):
            return "-" if v is None or pd.isna(v) else f"{v:.0%}"

        def num(v, f):
            return "-" if v is None or pd.isna(v) else format(v, f)

        rows = [["System", "Claims supported", "Valid citations", "Traps flagged", "Tokens / question", "Seconds / question"]]
        for _, r in self.summary.iterrows():
            rows.append([NAMES.get(r.system, r.system), pct(r.supported_claim_rate), pct(r.citation_validity),
                         pct(r.trap_handling), num(r.tokens_per_q, ",.0f"), num(r.seconds_per_q, ".1f")])
        return rows

    # ---------- sentences ----------
    def findings(self) -> list[str]:
        if not self.ready:
            return ["Results are not generated yet. Run `python -m eval.run_eval` and `python -m eval.metrics`, "
                    "then rebuild this document."]
        out = []
        f, b = self.get("full", "supported_claim_rate"), self.get("baseline", "supported_claim_rate")
        if f is not None and b is not None:
            word = "higher" if f > b else "lower" if f < b else "the same as"
            out.append(f"The full system had {f:.0%} of its claims backed by the cited text, {word} "
                       f"{'than ' if word != 'the same as' else ''}the single-prompt baseline ({b:.0%}).")
        nv = self.get("no_verifier", "supported_claim_rate")
        if f is not None and nv is not None:
            out.append(f"Removing the Verifier changed this to {nv:.0%} "
                       f"({(nv - f) * 100:+.0f} percentage points), which is the clearest test of whether checking claims helps.")
        ft, bt = self.get("full", "trap_handling"), self.get("baseline", "trap_handling")
        if ft is not None and bt is not None:
            out.append(f"On trap questions, the full system pointed out the problem in {ft:.0%} of cases, "
                       f"against {bt:.0%} for the baseline.")
        fc, bc = self.get("full", "citation_validity"), self.get("baseline", "citation_validity")
        if fc is not None and bc is not None:
            out.append(f"{fc:.0%} of the full system's citations pointed to papers it had actually retrieved, "
                       f"against {bc:.0%} for the baseline. In the pipeline the reference list is built by code, "
                       f"so a wrong citation can only come from a wrong bracket number.")
        tf, tb = self.get("full", "tokens_per_q"), self.get("baseline", "tokens_per_q")
        sf, sb = self.get("full", "seconds_per_q"), self.get("baseline", "seconds_per_q")
        if tf and tb:
            line = f"The price is cost: the full system used about {tf / tb:.1f} times as many tokens per question ({tf:,.0f} against {tb:,.0f})"
            line += f" and took {sf:.0f} s against {sb:.0f} s." if sf and sb else "."
            out.append(line)
        tn = self.get("no_compression", "tokens_per_q")
        cn = self.get("no_compression", "supported_claim_rate")
        if tf and tn:
            out.append(f"Turning compression off raised token use to {tn:,.0f} per question "
                       f"({(tn / tf - 1) * 100:+.0f}%)" + (f" with {cn:.0%} of claims supported." if cn is not None else "."))
        ep = {s: self.get(s, "evidence_precision") for s in ("full", "dense_only", "bm25_only")}
        if all(v is not None for v in ep.values()):
            out.append(f"Of the evidence passages, {ep['full']:.0%} came from the expected papers with hybrid search, "
                       f"{ep['dense_only']:.0%} with embeddings only and {ep['bm25_only']:.0%} with BM25 only.")
        rr = self.get("full", "retry_rate")
        if rr is not None:
            out.append(f"The retry loop was triggered on {rr:.0%} of questions.")
        if self.agreement is not None:
            out.append(f"On a hand-checked sample, the LLM judge agreed with my own labels {self.agreement:.0%} of the time.")
        if self.judge_models:
            total = sum(self.judge_models.values())
            qwen = sum(n for m, n in self.judge_models.items() if "qwen" in m)
            out.append(f"{qwen} of {total} judgements ({qwen / total:.0%}) were made by Qwen, a different model "
                       f"family from the answer writer; the rest fell back to another model when Qwen was rate-limited.")
        ja = self.dir / "judge_agreement.txt"
        if ja.exists():
            n, gap, flags = ja.read_text().split()
            out.append(f"A second judge from another provider (Gemini) graded the same {n} answers. The two judges' "
                       f"supported-claim rates differed by {float(gap):.0%} on average per answer, and they gave the "
                       f"same verdict on whether the answer flagged uncertainty {float(flags):.0%} of the time.")
            g = self.get("full", "supported_claim_rate_gemini") if "supported_claim_rate_gemini" in self.summary else None
            b = self.get("baseline", "supported_claim_rate_gemini") if "supported_claim_rate_gemini" in self.summary else None
            if g is not None and b is not None:
                out.append(f"With the Gemini judge, the full system scored {g:.0%} supported claims against {b:.0%} "
                           f"for the baseline.")
        if self.groq is not None:
            g = self.groq[self.groq.system == "full"]
            if not g.empty and not pd.isna(g.iloc[0].supported_claim_rate):
                out.append(f"Rerunning {int(g.iloc[0].n)} questions on Groq (the public demo) gave "
                           f"{g.iloc[0].supported_claim_rate:.0%} supported claims, so the demo behaves similarly.")
        return out


def chart(results: Results, name: str) -> Path | None:
    return results.charts.get(name)
