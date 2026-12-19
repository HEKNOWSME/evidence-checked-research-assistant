"""The shared state that flows through the LangGraph pipeline. Everything is JSON-serialisable,
so a run can be saved and replayed in the app as a trace."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict

# Feedback value meaning "retry, but plan new keywords": the verifier had no new query to suggest.
REPLAN = "__replan__"


class Paper(TypedDict):
    id: str            # arXiv id without version, e.g. "2106.09685"
    title: str
    authors: list[str]
    published: str
    summary: str
    pdf_url: str


class Passage(TypedDict, total=False):
    pid: str           # "P1", "P2", ... : what the LLM cites
    paper_id: str
    title: str
    text: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class Claim(TypedDict, total=False):
    id: str            # "C1", ...
    text: str
    passage_ids: list[str]
    status: str        # supported | weak | unsupported | unchecked
    evidence: str      # verbatim quote from a passage
    reason: str


class ResearchState(TypedDict, total=False):
    question: str
    queries: list[str]
    papers: list[Paper]
    passages: list[Passage]
    context_stats: dict
    claims: list[Claim]
    verification: dict          # counts and share unsupported
    feedback: str               # verifier's follow-up query for a retry
    retries: int
    report: str
    references: list[dict]
    from_memory: bool
    usage: Annotated[list[dict], operator.add]   # one entry per node: calls and tokens
