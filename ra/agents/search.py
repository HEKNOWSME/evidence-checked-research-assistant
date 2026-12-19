"""Search agent: the LLM decides which arXiv queries to run by calling the `search_arxiv` tool
(tool calling). On a retry it uses the Verifier's follow-up query directly, without an LLM call."""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from .. import prompts
from ..progress import emit, thought
from ..state import REPLAN
from ..tools import arxiv_client
from ..util import usage_entry


@tool
def search_arxiv(query: str) -> str:
    """Search arXiv for machine learning / AI papers. `query` is 2-5 specific keywords."""
    return ""  # never executed by LangChain: the Search agent runs the real search itself


class SearchAgent:
    def __init__(self, llm, memory, settings):
        self.llm, self.memory, self.s = llm, memory, settings

    def plan_queries(self, question: str, failed: list[str] | None = None) -> list[str]:
        emit("search", "Choosing new keywords" if failed else "Deciding what to search for")
        prompt = question
        if failed:
            prompt += ("\n\nThese queries did not find enough evidence: " + "; ".join(failed)
                       + ". Use different keywords.")
        msg = self.llm.invoke("search", [SystemMessage(prompts.SEARCH_SYSTEM), HumanMessage(prompt)],
                              tools=[search_arxiv])
        queries = [tc["args"].get("query", "").strip() for tc in (msg.tool_calls or [])]
        seen = {q.lower() for q in (failed or [])}
        queries = [q for q in queries if q and q.lower() not in seen][:3]
        thought("search", self.llm)
        return queries or [question]     # fallback if the model did not call the tool

    def __call__(self, state: dict) -> dict:
        before = self.llm.snapshot()
        feedback = state.get("feedback")
        if feedback and feedback != REPLAN:
            emit("search", f"Searching again with the Verifier's suggestion: {feedback}")
            queries = [feedback]
        else:
            queries = self.plan_queries(state["question"], failed=state.get("queries", []) if feedback else None)

        papers = list(state.get("papers", []))
        seen = {p["id"] for p in papers}
        cap = self.s.max_papers + state.get("retries", 0) * self.s.papers_per_query
        for q in queries:
            emit("search", f"Searching arXiv: {q}")
            found = arxiv_client.search(q, self.s.papers_per_query, memory=self.memory)
            emit("search", f"{len(found)} results for \"{q}\"",
                 detail="\n".join(f"{p['id']}  {p['title']}" for p in found))
            for p in found:
                if p["id"] not in seen and len(papers) < cap:
                    papers.append(p)
                    seen.add(p["id"])

        return {"queries": state.get("queries", []) + queries, "papers": papers, "feedback": "",
                "usage": usage_entry("search", self.llm, before)}
