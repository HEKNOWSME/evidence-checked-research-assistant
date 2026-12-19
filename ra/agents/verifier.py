"""Verifier agent: one batched LLM call labels every claim, then a deterministic check makes
sure each quoted piece of evidence really occurs in the cited passage. If too many claims are
unsupported, it asks for another search round (at most `max_retries` times)."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .. import prompts
from ..llm import text_of
from ..progress import emit, thought
from ..state import REPLAN
from ..util import parse_json, quote_in_text, usage_entry

STATUSES = {"supported", "weak", "unsupported"}


class VerifierAgent:
    def __init__(self, llm, settings):
        self.llm, self.s = llm, settings

    def verify(self, question: str, claims: list[dict], passages: list[dict]) -> tuple[list[dict], str]:
        by_pid = {p["pid"]: p for p in passages}
        to_check = [c for c in claims if c["passage_ids"]]
        verdicts, follow_up = {}, ""
        if to_check:
            cited = sorted({pid for c in to_check for pid in c["passage_ids"]}, key=lambda x: int(x[1:]))
            evidence = "\n\n".join(f"[{pid}] {by_pid[pid]['text']}" for pid in cited)
            listing = "\n".join(f"{c['id']}: {c['text']} (cites {', '.join(c['passage_ids'])})" for c in to_check)
            emit("verify", f"Checking {len(to_check)} claims against the passages they cite")
            msg = self.llm.invoke("verify", [SystemMessage(prompts.VERIFY_SYSTEM), HumanMessage(
                f"Question: {question}\n\nPassages:\n{evidence}\n\nClaims:\n{listing}")])
            data = parse_json(text_of(msg), {"verdicts": [], "follow_up_query": ""})
            verdicts = {str(v.get("claim_id")): v for v in data.get("verdicts", []) if isinstance(v, dict)}
            follow_up = str(data.get("follow_up_query") or "").strip()
            thought("verify", self.llm)

        out = []
        for c in claims:
            c = dict(c)
            v = verdicts.get(c["id"])
            if not c["passage_ids"]:
                c.update(status="unsupported", reason="Cites no passage.")
            elif not v or str(v.get("status")).lower() not in STATUSES:
                c.update(status="unsupported", reason="Verifier returned no verdict.")
            else:
                c.update(status=str(v["status"]).lower(), evidence=str(v.get("evidence") or ""),
                         reason=str(v.get("reason") or ""))
                # Deterministic check: the quote must really be in one of the cited passages.
                if c["status"] in ("supported", "weak"):
                    texts = [by_pid[p]["text"] for p in c["passage_ids"]]
                    if not any(quote_in_text(c["evidence"], t) for t in texts):
                        c["status"] = "weak" if c["status"] == "supported" else "unsupported"
                        emit("verify", f"{c['id']}: the quoted evidence is not in the passage, so it is downgraded to {c['status']}")
                        c["reason"] = (c["reason"] + " [Quoted evidence not found in the passage; downgraded.]").strip()
            out.append(c)
        return out, follow_up

    def __call__(self, state: dict) -> dict:
        before = self.llm.snapshot()
        claims, follow_up = self.verify(state["question"], state.get("claims", []), state.get("passages", []))
        counts = {s: sum(c["status"] == s for c in claims) for s in STATUSES}
        share = counts["unsupported"] / len(claims) if claims else 1.0
        retries = state.get("retries", 0)
        retry = share > self.s.unsupported_threshold and retries < self.s.max_retries
        if retry:
            emit("verify", f"{share:.0%} of claims are unsupported (limit {self.s.unsupported_threshold:.0%}), so I will search again")
        elif claims:
            emit("verify", f"{counts['supported'] + counts['weak']} of {len(claims)} claims hold up, moving on to writing")
        update = {
            "claims": claims,
            "verification": {**counts, "total": len(claims), "share_unsupported": round(share, 3),
                             "retry": retry},
            "feedback": _next_query(follow_up, state.get("queries", [])) if retry else "",
            "usage": usage_entry("verify", self.llm, before),
        }
        if retry:
            update["retries"] = retries + 1
        return update


def _next_query(follow_up: str, previous: list[str]) -> str:
    """Use the verifier's suggestion only if it is new; otherwise ask Search to plan new keywords."""
    if follow_up and follow_up.lower().strip() not in {q.lower().strip() for q in previous}:
        return follow_up
    return REPLAN


def route_after_verify(state: dict) -> str:
    return "retry" if state.get("feedback") else "write"
