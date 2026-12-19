"""The LangGraph pipeline.

    START -> memory --hit--> END
               |miss
               v
            search -> read -> verify --retry--> search
                                 |write
                                 v
                               write -> END

With the verifier switched off (ablation) the graph is search -> read -> write.
"""
from __future__ import annotations

from dataclasses import dataclass

from langgraph.graph import END, START, StateGraph

from .agents.reader import ReaderAgent
from .agents.search import SearchAgent
from .agents.verifier import VerifierAgent, route_after_verify
from .agents.writer import WriterAgent
from .config import SETTINGS, RunOptions, Settings
from .state import ResearchState

NODE_LABELS = {
    "memory": "Memory check",
    "search": "Search agent",
    "read": "Reader agent",
    "verify": "Verifier agent",
    "write": "Writer agent",
}


@dataclass
class Deps:
    llm: object
    memory: object | None
    embedder: object
    settings: Settings = SETTINGS


def build_graph(deps: Deps, opts: RunOptions | None = None):
    opts = opts or RunOptions()
    s = deps.settings
    search = SearchAgent(deps.llm, deps.memory, s)
    reader = ReaderAgent(deps.llm, deps.memory, deps.embedder, s, opts)
    verifier = VerifierAgent(deps.llm, s)
    writer = WriterAgent(deps.llm)

    def memory_node(state: dict) -> dict:
        if not (opts.use_memory and deps.memory is not None):
            return {"from_memory": False}
        q_vec = deps.embedder.embed([state["question"]])[0]
        hit = deps.memory.find_answer(state["question"], q_vec)
        if not hit:
            return {"from_memory": False}
        hit = {k: v for k, v in hit.items() if k not in ("usage", "question")}
        return {**hit, "from_memory": True}

    def write_node(state: dict) -> dict:
        update = writer(state)
        if opts.use_memory and deps.memory is not None and state.get("claims"):
            final = {**state, **update}
            final = {k: v for k, v in final.items() if k != "usage"}
            deps.memory.save_answer(state["question"], deps.embedder.embed([state["question"]])[0], final)
        return update

    g = StateGraph(ResearchState)
    g.add_node("memory", memory_node)
    g.add_node("search", search)
    g.add_node("read", reader)
    g.add_node("write", write_node)
    g.add_edge(START, "memory")
    g.add_conditional_edges("memory", lambda st: "hit" if st.get("from_memory") else "miss",
                            {"hit": END, "miss": "search"})
    g.add_edge("search", "read")
    if opts.use_verifier:
        g.add_node("verify", verifier)
        g.add_edge("read", "verify")
        g.add_conditional_edges("verify", route_after_verify, {"retry": "search", "write": "write"})
    else:
        g.add_edge("read", "write")
    g.add_edge("write", END)
    return g.compile()


def initial_state(question: str) -> dict:
    return {"question": question.strip(), "retries": 0, "usage": []}


def run(deps: Deps, question: str, opts: RunOptions | None = None) -> dict:
    return build_graph(deps, opts).invoke(initial_state(question), {"recursion_limit": 25})


def stream(deps: Deps, question: str, opts: RunOptions | None = None):
    """Drive the live trace. Yields ("event", {...}) while an agent works (what it is doing, its
    thinking) and (node_name, update) when an agent finishes."""
    graph = build_graph(deps, opts)
    for mode, chunk in graph.stream(initial_state(question), {"recursion_limit": 25},
                                    stream_mode=["updates", "custom"]):
        if mode == "custom":
            yield "event", chunk
        else:
            for node, update in chunk.items():
                yield node, update or {}
