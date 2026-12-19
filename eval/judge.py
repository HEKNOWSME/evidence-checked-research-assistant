"""LLM judge, used the same way for every system.

It gets the final answer (citations rewritten as [arXiv:id]) and the source text that system
actually had, splits the answer into factual claims, and marks each one as supported by the cited
source or not. It also says whether the answer flags uncertainty or rejects a false premise,
which is what we want on trap questions."""
from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from ra.llm import text_of
from ra.util import parse_json

JUDGE_SYSTEM = """You are a strict evaluator of research answers. You get an ANSWER and the SOURCES
(text from arXiv papers, labelled by arXiv id) that the system had when writing it.
1. Split the answer into its factual claims (ignore sentences that only say evidence is missing).
2. For each claim decide "supported": true only if the cited source text states it. A claim with no
   citation, or whose citation does not back it, is false. Do not use outside knowledge.
3. "flags_uncertainty": true if the answer clearly says the question cannot be answered from the
   evidence, or points out that the question's premise is wrong.
Return only JSON:
{"claims": [{"text": "...", "supported": true}], "flags_uncertainty": false}"""


def answer_for_judging(record: dict) -> str:
    """Rewrite [n] markers into [arXiv:id] and drop the 'Could not be verified' appendix."""
    report = record["report"].split("**Could not be verified**")[0].strip()
    refs = {str(r["n"]): r["id"] for r in record.get("references", [])}
    if refs:
        report = re.sub(r"\[(\d+)\]", lambda m: f"[arXiv:{refs.get(m.group(1), '?' + m.group(1))}]", report)
    return report


def sources_for_judging(record: dict, max_chars: int = 12000) -> str:
    by_paper: dict[str, list[str]] = {}
    for p in record.get("passages", []):
        by_paper.setdefault(p["paper_id"], []).append(p["text"])
    text = "\n\n".join(f"[arXiv:{pid}]\n" + "\n".join(chunks) for pid, chunks in by_paper.items())
    return text[:max_chars]


def judge(llm, record: dict) -> dict:
    answer = answer_for_judging(record)
    msg = llm.invoke("judge", [SystemMessage(JUDGE_SYSTEM), HumanMessage(
        f"QUESTION: {record['question']}\n\nANSWER:\n{answer}\n\nSOURCES:\n{sources_for_judging(record)}")])
    data = parse_json(text_of(msg), {"claims": [], "flags_uncertainty": False})
    claims = [c for c in data.get("claims", []) if isinstance(c, dict) and c.get("text")]
    return {"claims": [{"text": str(c["text"]), "supported": bool(c.get("supported"))} for c in claims],
            "flags_uncertainty": bool(data.get("flags_uncertainty"))}
