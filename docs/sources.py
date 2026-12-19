"""Read content that lives in Markdown/CSV files so the report and slides have one source of truth:
the risk log (docs/RISKS.md) and the classmate trial (eval/user_trial.csv)."""
from __future__ import annotations

import csv
import re

from ra.config import ROOT

RISKS = ROOT / "docs" / "RISKS.md"
TRIAL = ROOT / "eval" / "user_trial.csv"
TRIAL_QUESTIONS = {
    "useful": "The answer was useful for my question",
    "trust": "I trusted the answer more because of the citations and checks",
    "trace": "The agent steps helped me understand how the answer was made",
    "speed": "The waiting time was acceptable",
    "again": "I would use this tool again for course work",
}


def _plain(cell: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", cell.replace("`", "")).strip()


def md_tables(path=RISKS) -> dict[str, list[list[str]]]:
    """Every Markdown table in the file, keyed by the heading above it."""
    tables: dict[str, list[list[str]]] = {}
    heading, rows = "", []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
        if line.startswith("|"):
            cells = [_plain(c) for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        elif rows:
            tables[heading] = rows
            rows = []
    return tables


def trial_summary() -> dict | None:
    """Mean score (1 to 5) per statement, number of people, and their comments."""
    if not TRIAL.exists():
        return None
    rows = [r for r in csv.DictReader(TRIAL.open(encoding="utf-8")) if any((r.get(k) or "").strip() for k in TRIAL_QUESTIONS)]
    if not rows:
        return None
    means = {}
    for k in TRIAL_QUESTIONS:
        vals = [float(r[k]) for r in rows if (r.get(k) or "").strip()]
        means[k] = sum(vals) / len(vals) if vals else None
    comments = [r["comment"].strip() for r in rows if (r.get("comment") or "").strip()]
    return {"n": len(rows), "means": means, "comments": comments}
