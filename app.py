"""Streamlit app: a chat where four agents answer questions about ML research.

Each answer shows the agents' work in a collapsible block above it (the live agent trace),
then the answer, its sources and anything that could not be verified."""
from __future__ import annotations

import html
import json
import time

import pandas as pd
import streamlit as st

from ra.config import ROOT, SETTINGS, RunOptions
from ra.graph import Deps, stream
from ra.llm import LLMClient
from ra.memory import Memory
from ra.retrieval.embedder import FastEmbedder
from ra.state import REPLAN

st.set_page_config(page_title="Research Assistant", page_icon="🔎", layout="centered")

EXAMPLES = [
    "How does QLoRA reduce memory use compared with LoRA?",
    "What problem does LoRA solve, and does it add inference latency?",
    "How does direct preference optimization differ from RLHF with PPO?",
    "Did the original Transformer paper use recurrence?",
]
STATUS_ICON = {"supported": "✅", "weak": "🟡", "unsupported": "❌", "unchecked": "⚪"}
SAVED_DIR = ROOT / "examples" / "saved_runs"
SPLIT = "**Could not be verified**"
PIPELINE_DOT = """digraph {
  rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fillcolor="#f0eee6", color="#d9d4c7", fontname="Georgia", fontcolor="#3d3929"];
  edge [color="#8a8475", fontname="Helvetica", fontsize=10, fontcolor="#8a8475"];
  Q [label="Question", fillcolor="#faf9f5"]; M [label="Memory"]; S [label="Search"]; R [label="Reader"];
  V [label="Verifier"]; W [label="Writer"]; A [label="Answer", fillcolor="#faf9f5"];
  Q -> M; M -> A [label="seen before"]; M -> S; S -> R -> V;
  V -> S [label="retry", style=dashed, color="#c96442", fontcolor="#c96442"]; V -> W -> A;
}"""

CSS = """
<style>
.block-container { max-width: 46rem; padding-top: 2.5rem; padding-bottom: 7rem; }
header[data-testid="stHeader"] { background: transparent; }
/* user messages as soft bubbles, no avatar */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  background: #f0eee6; border-radius: 1rem; padding: 0.6rem 1rem; margin-left: 15%;
}
[data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"] { background: transparent; }
.hero { text-align: center; margin: 12vh 0 1.5rem 0; }
.hero h1 { font-family: ui-serif, Georgia, Cambria, serif; font-weight: 400; font-size: 2.3rem; margin-bottom: .4rem; }
.hero p { color: #7a7465; font-size: 1rem; }
.src { display: flex; gap: .55rem; align-items: baseline; padding: .45rem .7rem; border: 1px solid #e5e1d8;
       border-radius: .6rem; margin: .3rem 0; background: #fffdf8; font-size: .88rem; }
.src .n { color: #c96442; font-weight: 600; min-width: 1.2rem; }
.src a { color: #3d3929; text-decoration: none; }
.src a:hover { text-decoration: underline; }
.src .y { color: #8a8475; margin-left: auto; white-space: nowrap; }
.meta { color: #8a8475; font-size: .82rem; margin-top: .4rem; }
.pill { display: inline-block; padding: .05rem .55rem; border-radius: 1rem; background: #f0eee6; margin-right: .3rem; }
.head { font-family: ui-serif, Georgia, serif; font-size: 1rem; margin: .9rem 0 .25rem 0; color: #3d3929; }
.head:first-child { margin-top: .1rem; }
.ev { font-size: .9rem; color: #57534a; margin: .15rem 0 .15rem .2rem; }
.evd { font-size: .8rem; color: #8a8475; margin: 0 0 .3rem 1rem; line-height: 1.45; }
.think { font-size: .86rem; color: #6f6a5d; font-style: italic; border-left: 2px solid #d9d4c7;
         padding: .2rem 0 .2rem .8rem; margin: .3rem 0 .4rem .2rem; line-height: 1.5; }
.think span { display: block; font-style: normal; font-size: .72rem; letter-spacing: .04em;
              text-transform: uppercase; color: #a39d8e; margin-bottom: .15rem; }
</style>
"""


# ---------- shared resources ----------
@st.cache_resource
def get_memory() -> Memory:
    return Memory()


@st.cache_resource
def get_embedder() -> FastEmbedder:
    return FastEmbedder.shared()


@st.cache_resource
def get_llm() -> LLMClient:
    return LLMClient()


# ---------- the live agent trace ----------
AGENT_HEAD = {"search": "🔎 Search agent", "read": "📖 Reader agent", "verify": "🧪 Verifier agent",
              "write": "✍️ Writer agent", "memory": "🧠 Memory"}


def render_event(e: dict) -> None:
    """One thing an agent is doing right now, or its thinking."""
    if e.get("kind") == "thought":
        text = html.escape(e.get("detail", "")[:900]).replace("\n", "<br>")
        st.markdown(f'<div class="think"><span>Thinking</span>{text}</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<div class="ev">{html.escape(e.get("text", ""))}</div>', unsafe_allow_html=True)
    if e.get("detail"):
        lines = html.escape(e["detail"]).replace("\n", "<br>")
        st.markdown(f'<div class="evd">{lines}</div>', unsafe_allow_html=True)


def render_result(node: str, u: dict, retry_no: int) -> None:
    """Details shown when an agent finishes."""
    if node == "memory":
        if u.get("from_memory"):
            st.markdown('<div class="ev">Asked before: answered from memory with no API calls</div>',
                        unsafe_allow_html=True)
    elif node == "read" and u.get("passages"):
        st.dataframe(pd.DataFrame([{"": p["pid"], "BM25 rank": p.get("bm25_rank"), "embedding rank": p.get("dense_rank"),
                                    "passage": p["text"][:160] + ("…" if len(p["text"]) > 160 else "")}
                                   for p in u["passages"]]), hide_index=True, width="stretch", height=180)
    elif node == "verify":
        v = u.get("verification", {})
        st.markdown(f'<div class="ev">✅ {v.get("supported", 0)} supported · 🟡 {v.get("weak", 0)} weak · '
                    f'❌ {v.get("unsupported", 0)} unsupported</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{"": STATUS_ICON.get(c["status"], ""), "claim": c["text"],
                                    "evidence (exact quote)": c.get("evidence", ""), "why": c.get("reason", "")}
                                   for c in u.get("claims", [])]), hide_index=True, width="stretch", height=200)
        if v.get("retry"):
            fb = u.get("feedback", "")
            what = "new keywords" if fb == REPLAN else f"<code>{html.escape(fb)}</code>"
            st.markdown(f'<div class="ev" style="color:#a8502f">↻ Searching again with {what} '
                        f'(retry {retry_no + 1} of {SETTINGS.max_retries})</div>', unsafe_allow_html=True)

def summary_label(final: dict, trace: list, seconds: float | None) -> str:
    if final.get("from_memory"):
        return "Answered from memory · 0 API calls"
    calls = sum(u.get("calls", 0) for _, upd in trace for u in (upd.get("usage") or []))
    v = final.get("verification") or {}
    parts = [f"{len(final.get('papers', []))} papers", f"{v.get('supported', 0)}/{v.get('total', 0)} claims verified"]
    if final.get("retries"):
        parts.append(f"{final['retries']} retr{'y' if final['retries'] == 1 else 'ies'}")
    parts.append(f"{calls} LLM calls")
    if seconds:
        parts.append(f"{seconds:.0f}s")
    return "Agent steps · " + " · ".join(parts)


def render_answer(final: dict) -> None:
    report = final.get("report", "")
    body, _, unverified = report.partition(SPLIT)
    st.markdown(body.strip() or "_No answer._")
    refs = final.get("references", [])
    if refs:
        cards = "".join(
            f'<div class="src"><span class="n">{r["n"]}</span>'
            f'<a href="{html.escape(r["url"])}" target="_blank">{html.escape(r["title"])}</a>'
            f'<span class="y">arXiv {html.escape(r["id"])} · {html.escape(r.get("published", "")[:4])}</span></div>'
            for r in refs)
        st.markdown(cards, unsafe_allow_html=True)
    if unverified.strip():
        with st.expander("Left out: could not be verified"):
            st.markdown(unverified.split("\n", 1)[-1].strip())


def render_turn(trace_source, live: bool, seconds: float | None = None, saved: bool = False,
                opened: bool = False) -> list:
    """Draw one assistant turn. `trace_source` is a live stream or a saved list of (node, update)."""
    status = st.status("Thinking…" if live else "Agent steps", expanded=live)
    final, trace, retry_no, current = {}, [], 0, None
    t0 = time.time()
    for node, update in trace_source:
        trace.append([node, update])
        agent = update.get("agent") if node == "event" else node
        with status:
            if agent != current and agent in AGENT_HEAD and not (node == "memory" and not update.get("from_memory")):
                again = " (again)" if agent == "search" and retry_no else ""
                st.markdown(f'<div class="head">{AGENT_HEAD[agent]}{again}</div>', unsafe_allow_html=True)
                current = agent
            if node == "event":
                render_event(update)
            else:
                render_result(node, update, retry_no)
        if node == "event":
            if live:
                label = (f"{AGENT_HEAD.get(agent, agent)[2:]} is thinking…" if update.get("kind") == "thought"
                         else update.get("text", "") + "…")
                status.update(label=label)
            continue
        if node == "verify" and (update.get("verification") or {}).get("retry"):
            retry_no += 1
        final.update({k: v for k, v in update.items() if k != "usage"})
    elapsed = seconds if seconds is not None else (time.time() - t0 if live else None)
    status.update(label=summary_label(final, trace, elapsed), state="complete", expanded=opened)
    render_answer(final)
    if saved:
        st.markdown('<div class="meta"><span class="pill">saved run</span>replayed at no cost</div>', unsafe_allow_html=True)
    return trace

# ---------- state ----------
st.markdown(CSS, unsafe_allow_html=True)
if "messages" not in st.session_state:
    st.session_state.messages = []      # {"role": "user", "text"} or {"role": "assistant", "trace", "seconds", "saved"/"error"}
msgs = st.session_state.messages


def load_saved() -> dict:
    runs = {}
    for f in sorted(SAVED_DIR.glob("*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        runs[data["question"]] = data
    return runs


# A link like ?example=1 opens saved run number 1 (handy for sharing and screenshots).
if not msgs and "example" in st.query_params:
    _runs = list(load_saved().values())
    try:
        _data = _runs[int(st.query_params["example"]) - 1]
        msgs.append({"role": "user", "text": _data["question"]})
        msgs.append({"role": "assistant", "trace": _data["trace"], "seconds": _data.get("seconds"),
                     "saved": True, "open": st.query_params.get("open") == "1"})
    except (ValueError, IndexError):
        pass

# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Research Assistant")
    if st.button("＋  New chat", width="stretch"):
        st.session_state.messages = []
        st.rerun()
    saved = load_saved()
    if saved:
        st.markdown("**Saved examples**")
        for q, data in saved.items():
            if st.button(q, key=f"saved_{q}", width="stretch", type="tertiary"):
                msgs.append({"role": "user", "text": q})
                msgs.append({"role": "assistant", "trace": data["trace"], "seconds": data.get("seconds"), "saved": True})
    st.divider()
    with st.expander("How it works"):
        st.graphviz_chart(PIPELINE_DOT, width="stretch")
        st.caption("**Search** picks arXiv queries (tool calling). **Reader** ranks passages with BM25 + embeddings "
                   "and compresses them. **Verifier** checks each claim against an exact quote, and asks for another "
                   "search if too many fail. **Writer** answers from verified claims only.")
    left = max(0, SETTINGS.session_cap - st.session_state.get("asked", 0))
    provider = "Groq (free tier)" if SETTINGS.profile == "demo" else "Google Gemini"
    st.caption(f"{left} of {SETTINGS.session_cap} questions left this session · {provider} · papers from arXiv. "
               "Please don't enter personal information.")

# ---------- conversation ----------
for m in msgs:
    with st.chat_message(m["role"], avatar=None if m["role"] == "user" else "🔎"):
        if m["role"] == "user":
            st.markdown(m["text"])
        elif m.get("error"):
            st.error(m["error"])
        else:
            render_turn(m["trace"], live=False, seconds=m.get("seconds"), saved=m.get("saved", False),
                        opened=m.get("open", False))

pending = st.session_state.pop("pending", None)
if not msgs and not pending:
    st.markdown('<div class="hero"><h1>What would you like to know?</h1>'
                '<p>Ask about machine learning research. Four agents search arXiv, read the papers, '
                'check every claim against the text, and write a cited answer.</p></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex_{i}", width="stretch"):
            st.session_state.pending = ex
            st.rerun()

question = st.chat_input("Ask about ML research…", max_chars=SETTINGS.max_question_chars) or pending

if question:
    msgs.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🔎"):
        memory, embedder = get_memory(), get_embedder()
        seen = memory.find_answer(question, embedder.embed([question])[0]) is not None
        error = None
        if not seen and st.session_state.get("asked", 0) >= SETTINGS.session_cap:
            error = "You've used all questions for this session. Saved examples in the sidebar still work."
        elif not seen and memory.used_today() >= SETTINGS.daily_cap:
            error = "The demo has reached today's free quota. Try the saved examples, or come back tomorrow."
        if error:
            st.error(error)
            msgs.append({"role": "assistant", "error": error})
        else:
            try:
                deps = Deps(llm=get_llm(), memory=memory, embedder=embedder, settings=SETTINGS)
                t0 = time.time()
                trace = render_turn(stream(deps, question, RunOptions()), live=True)
                seconds = round(time.time() - t0, 1)
                if any(u.get("calls") for _, upd in trace for u in (upd.get("usage") or [])):
                    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
                    memory.count_question()
                msgs.append({"role": "assistant", "trace": trace, "seconds": seconds})
            except RuntimeError as e:
                error = f"{e} The saved examples in the sidebar still work."
                st.error(error)
                msgs.append({"role": "assistant", "error": error})
