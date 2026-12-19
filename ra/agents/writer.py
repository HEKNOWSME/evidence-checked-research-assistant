"""Writer agent: writes the answer from verified claims only. The reference list and the
"could not be verified" section are built in code, so the LLM cannot invent sources."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from .. import prompts
from ..llm import text_of
from ..progress import emit, thought
from ..util import usage_entry

USABLE = {"supported", "weak", "unchecked"}   # unchecked = verifier switched off (ablation)


class WriterAgent:
    def __init__(self, llm):
        self.llm = llm

    def write(self, question: str, claims: list[dict], passages: list[dict], papers: list[dict]):
        by_pid = {p["pid"]: p for p in passages}
        paper_by_id = {p["id"]: p for p in papers}
        usable = [c for c in claims if c["status"] in USABLE and c["passage_ids"]]

        ref_num: dict[str, int] = {}
        lines = []
        for c in usable:
            nums = []
            for pid in c["passage_ids"]:
                paper_id = by_pid[pid]["paper_id"]
                ref_num.setdefault(paper_id, len(ref_num) + 1)
                if ref_num[paper_id] not in nums:
                    nums.append(ref_num[paper_id])
            lines.append(f"- ({c['status']}) {c['text']} " + "".join(f"[{n}]" for n in nums))

        references = [{"n": n, "id": pid, "title": paper_by_id.get(pid, {}).get("title", pid),
                       "published": paper_by_id.get(pid, {}).get("published", ""),
                       "url": f"https://arxiv.org/abs/{pid}"} for pid, n in ref_num.items()]

        if not usable:
            body = ("I could not find evidence in the retrieved arXiv papers that answers this question "
                    "reliably, so I am not giving an answer. Try rephrasing it or naming specific methods.")
        else:
            emit("write", f"Writing the answer from {len(usable)} verified claims")
            msg = self.llm.invoke("write", [SystemMessage(prompts.WRITE_SYSTEM), HumanMessage(
                f"Question: {question}\n\nVerified claims:\n" + "\n".join(lines))])
            body = text_of(msg).strip()
            thought("write", self.llm)

        unverified = [c for c in claims if c["status"] == "unsupported"]
        if unverified:
            body += "\n\n**Could not be verified** (left out of the answer):\n" + "\n".join(
                f"- {c['text']}" for c in unverified)
        return body, references

    def __call__(self, state: dict) -> dict:
        before = self.llm.snapshot()
        report, refs = self.write(state["question"], state.get("claims", []),
                                  state.get("passages", []), state.get("papers", []))
        return {"report": report, "references": refs, "usage": usage_entry("write", self.llm, before)}
