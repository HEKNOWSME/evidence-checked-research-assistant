"""Streamlit app: ask a question and watch the four agents work, step by step."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from ra.config import ROOT, SETTINGS, RunOptions
from ra.graph import NODE_LABELS, Deps, stream
from ra.llm import LLMClient
from ra.memory import Memory
from ra.retrieval.embedder import FastEmbedder

st.set_page_config(page_title="Evidence-Checked Research Assistant", page_icon="🔎", layout="wide")

EXAMPLES = [
    "How does QLoRA reduce memory use compared with LoRA?",
    "What problem does LoRA solve and does it add inference latency?",
    "How does direct preference optimization differ from RLHF with PPO?",
    "Did the original Transformer paper use recurrence?",
]
STATUS_ICON = {"supported": "✅", "weak": "🟡", "unsupported": "❌", "unchecked": "⚪"}
SAVED_DIR = ROOT / "examples" / "saved_runs"
PIPELINE_DOT = """digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef2ff", fontname="Helvetica"];
  Q [label="Question", shape=oval, fillcolor="#ffffff"]; M [label="Memory\\n(SQLite)", fillcolor="#f1f5f9"];
  S [label="Search agent\\n(tool calling: arXiv)"]; R [label="Reader agent\\n(hybrid search +\\ncompression)"];
  V [label="Verifier agent\\n(claim check)"]; W [label="Writer agent\\n(cited report)"];
  A [label="Answer", shape=oval, fillcolor="#ffffff"];
  Q -> M; M -> A [label="seen before"]; M -> S [label="new"]; S -> R -> V;
  V -> S [label="unsupported claims\\n(max 2 retries)", style=dashed, color="#dc2626", fontcolor="#dc2626"];
  V -> W [label="verified"]; W -> A;
}"""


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


# ---------- trace rendering (used live and for saved runs) ----------
def render_step(node: str, update: dict, retry_no: int) -> None:
    if node == "memory":
        if update.get("from_memory"):
            st.success("Answered from memory: this question was seen before, so no API calls were made.")
        else:
            st.write("No stored answer for this question, so the agents run.")
    elif node == "search":
        st.markdown("**Queries chosen by the agent:** " + " · ".join(f"`{q}`" for q in update.get("queries", [])))
        papers = update.get("papers", [])
        st.dataframe(pd.DataFrame([{"arXiv": p["id"], "title": p["title"], "year": p["published"][:4]}
                                   for p in papers]), hide_index=True, width="stretch")
    elif node == "read":
        s = update.get("context_stats", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Chunks searched", s.get("chunks_total", "-"))
        c2.metric("Passages kept", s.get("passages_out", "-"))
        c3.metric("Evidence tokens", f"{s.get('tokens_before', 0)} → {s.get('tokens_after', 0)}")
        c4.metric("Compression", f"{100 * (1 - s.get('ratio', 1)):.0f}% smaller")
        st.dataframe(pd.DataFrame([{"id": p["pid"], "paper": p["paper_id"], "RRF score": p.get("score"),
                                    "BM25 rank": p.get("bm25_rank"), "dense rank": p.get("dense_rank"),
                                    "text": p["text"][:220] + ("…" if len(p["text"]) > 220 else "")}
                                   for p in update.get("passages", [])]), hide_index=True, width="stretch")
        st.markdown("**Draft claims:**")
        for c in update.get("claims", []):
            st.markdown(f"- **{c['id']}** {c['text']} _(cites {', '.join(c['passage_ids']) or 'nothing'})_")
    elif node == "verify":
        v = update.get("verification", {})
        st.markdown(f"✅ {v.get('supported', 0)} supported · 🟡 {v.get('weak', 0)} weak · "
                    f"❌ {v.get('unsupported', 0)} unsupported")
        st.dataframe(pd.DataFrame([{"": STATUS_ICON.get(c["status"], ""), "claim": c["id"], "text": c["text"],
                                    "evidence (verbatim quote)": c.get("evidence", ""), "reason": c.get("reason", "")}
                                   for c in update.get("claims", [])]), hide_index=True, width="stretch")
        if v.get("retry"):
            st.warning(f"{100 * v.get('share_unsupported', 0):.0f}% of claims are unsupported "
                       f"(limit {100 * SETTINGS.unsupported_threshold:.0f}%), so the Verifier sends the question back "
                       f"to Search with the query `{update.get('feedback', '')}` (retry {retry_no + 1} of "
                       f"{SETTINGS.max_retries}).")
    elif node == "write":
        st.write("Report written from verified claims only. References are added by code, not by the model.")


def step_label(node: str, update: dict, retry_no: int) -> str:
    label = NODE_LABELS.get(node, node)
    if node == "search" and retry_no:
        label += f" (retry {retry_no})"
    u = (update.get("usage") or [{}])[0]
    if u.get("calls"):
        label += f"  ·  {u['calls']} LLM call{'s' if u['calls'] > 1 else ''}, {u['input_tokens'] + u['output_tokens']} tokens"
    elif node in ("search", "read", "verify", "write"):
        label += "  ·  no LLM call"
    return label


def render_final(final: dict, trace: list) -> None:
    st.subheader("Answer")
    if final.get("from_memory"):
        st.caption("🧠 From memory")
    st.markdown(final.get("report", "_No report._"))
    refs = final.get("references", [])
    if refs:
        st.markdown("**References**\n" + "\n".join(
            f"{r['n']}. [{r['title']}]({r['url']}) ({r['published'][:4]})" for r in refs))
    usage = [u for _, upd in trace for u in (upd.get("usage") or [])]
    if usage:
        df = pd.DataFrame(usage)
        st.caption(f"{int(df['calls'].sum())} LLM calls · {int(df['input_tokens'].sum())} input + "
                   f"{int(df['output_tokens'].sum())} output tokens")


def replay(source):
    """Render each step as it arrives from `source` (a live stream or a saved trace), passing it on."""
    final, seen, retry_no = {}, [], 0
    for node, update in source:
        with st.status(step_label(node, update, retry_no), state="complete", expanded=False):
            render_step(node, update, retry_no)
        if node == "verify" and (update.get("verification") or {}).get("retry"):
            retry_no += 1
        final.update({k: v for k, v in update.items() if k != "usage"})
        seen.append((node, update))
        yield node, update
    render_final(final, seen)


# ---------- page ----------
st.title("🔎 Evidence-Checked Research Assistant")
st.caption("Four AI agents find arXiv papers, read them, check every claim against the text, "
           "and write a cited answer about machine learning research.")

with st.sidebar:
    st.header("About")
    st.markdown(f"**Model provider:** {'Groq (free tier)' if SETTINGS.profile == 'demo' else 'Google Gemini'}\n\n"
                "**Papers:** arXiv (open access)\n\n**Embeddings:** bge-small, running locally")
    asked = st.session_state.get("asked", 0)
    st.markdown(f"**Questions left this session:** {max(0, SETTINGS.session_cap - asked)} of {SETTINGS.session_cap}")
    st.caption("The demo runs on a free API quota, so questions are limited. Repeated questions are answered "
               "from memory and do not count. Do not enter personal information: questions are sent to the model provider.")

tab_ask, tab_saved, tab_how = st.tabs(["Ask", "Saved examples", "How it works"])

with tab_ask:
    pick = st.pills("Try an example", EXAMPLES, selection_mode="single")
    question = st.text_input("Your question about ML/AI research", value=pick or "",
                             max_chars=SETTINGS.max_question_chars,
                             placeholder="e.g. How does QLoRA reduce memory use compared with LoRA?")
    go = st.button("Ask the agents", type="primary", disabled=not question.strip())

    if go:
        memory, embedder = get_memory(), get_embedder()
        seen = memory.find_answer(question, embedder.embed([question])[0]) is not None
        if not seen and st.session_state.get("asked", 0) >= SETTINGS.session_cap:
            st.error("You have used all questions for this session. See the Saved examples tab.")
        elif not seen and memory.used_today() >= SETTINGS.daily_cap:
            st.error("The demo has reached today's free quota. See the Saved examples tab, or come back tomorrow.")
        else:
            try:
                llm = get_llm()
                deps = Deps(llm=llm, memory=memory, embedder=embedder, settings=SETTINGS)
                trace, t0 = [], time.time()
                with st.spinner("Agents working… (first run downloads papers, about 30 to 60 s)"):
                    for node, update in replay(stream(deps, question, RunOptions())):
                        trace.append([node, update])
                st.caption(f"Finished in {time.time() - t0:.1f} s")
                if any(u.get("calls") for _, upd in trace for u in (upd.get("usage") or [])):
                    st.session_state["asked"] = st.session_state.get("asked", 0) + 1
                    memory.count_question()
                st.session_state["last"] = trace
            except RuntimeError as e:
                st.error(f"{e} Meanwhile, the Saved examples tab shows complete runs.")
    elif st.session_state.get("last"):
        for _ in replay(st.session_state["last"]):
            pass

with tab_saved:
    files = sorted(SAVED_DIR.glob("*.json"))
    if not files:
        st.info("No saved runs yet. Create one with: python -m ra \"question\" --save examples/saved_runs/name.json")
    else:
        runs = {json.loads(f.read_text(encoding="utf-8"))["question"]: f for f in files}
        chosen = st.selectbox("Saved run", list(runs))
        data = json.loads(runs[chosen].read_text(encoding="utf-8"))
        st.caption(f"Recorded with {data.get('provider', '?')} in {data.get('seconds', '?')} s. Replayed here at no cost.")
        for _ in replay(data["trace"]):
            pass

with tab_how:
    st.graphviz_chart(PIPELINE_DOT, width="stretch")
    st.markdown("""
**Search agent** asks the LLM which arXiv queries to run (tool calling), then runs them.
**Reader agent** splits the papers into chunks and ranks them with **hybrid search**: BM25 keyword scores and
embedding similarity, merged with Reciprocal Rank Fusion. It **compresses** the best passages to the sentences that
matter, then writes short claims that cite the passages.
**Verifier agent** labels each claim as supported, weak or unsupported, and quotes its evidence. Code then checks that
the quote really occurs in the passage. If too many claims are unsupported, it sends a new query back to Search
(at most twice).
**Writer agent** answers using only verified claims. The reference list is built by code, so sources cannot be invented.
**Memory** (SQLite) stores past answers, papers and embeddings, so repeated work costs nothing.
""")
