"""Single-prompt baseline: search arXiv with the raw question, give the abstracts to the LLM
in one call, ask for a cited answer. No query planning, no full text, no verification."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from . import prompts
from .llm import text_of
from .tools import arxiv_client


def run_baseline(llm, question: str, memory=None, n_papers: int = 6) -> dict:
    before = llm.snapshot()
    papers = arxiv_client.search(question, n_papers, memory=memory)
    abstracts = "\n\n".join(f"[arXiv:{p['id']}] {p['title']}: {p['summary']}" for p in papers)
    msg = llm.invoke("baseline", [SystemMessage(prompts.BASELINE_SYSTEM),
                                  HumanMessage(f"Question: {question}\n\nAbstracts:\n{abstracts}")])
    c, i, o = llm.snapshot()
    return {"question": question, "papers": papers, "report": text_of(msg).strip(),
            "passages": [{"pid": f"A{k}", "paper_id": p["id"], "title": p["title"], "text": p["summary"]}
                         for k, p in enumerate(papers, 1)],
            "usage": [{"node": "baseline", "calls": c - before[0], "input_tokens": i - before[1],
                       "output_tokens": o - before[2]}]}
