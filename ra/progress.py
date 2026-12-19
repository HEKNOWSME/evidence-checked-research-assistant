"""Live progress events from inside the agents ("Searching arXiv: ...", the model's thinking, ...).

They travel through LangGraph's custom stream, so the app can show what each agent is doing
while it works. Outside a streamed graph (tests, evaluation, plain invoke) emit() does nothing."""
from __future__ import annotations


def emit(agent: str, text: str, kind: str = "step", detail: str = "") -> None:
    try:
        from langgraph.config import get_stream_writer
        writer = get_stream_writer()
    except Exception:  # noqa: BLE001 - not inside a graph run, or no stream: progress is optional
        return
    try:
        writer({"agent": agent, "kind": kind, "text": text, "detail": detail})
    except Exception:  # noqa: BLE001
        return


def thought(agent: str, llm) -> None:
    """Show the reasoning text of the agent's last LLM call, if the model produced any."""
    reasoning = (getattr(llm, "last_reasoning", "") or "").strip()
    if reasoning:
        emit(agent, "Thinking", kind="thought", detail=reasoning)
