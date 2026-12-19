"""Reader agent: gets paper text (cached), ranks chunks with hybrid search, compresses them,
then makes one LLM call to write atomic claims that cite the passages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage

from .. import prompts
from ..llm import text_of
from ..progress import emit, thought
from ..retrieval import compress as cmp
from ..retrieval import hybrid
from ..tools import pdf
from ..util import parse_json, usage_entry


class ReaderAgent:
    def __init__(self, llm, memory, embedder, settings, opts):
        self.llm, self.memory, self.embedder, self.s, self.opts = llm, memory, embedder, settings, opts

    # ---------- paper text ----------
    def _paper_text(self, paper: dict) -> tuple[str, str]:
        """Return the paper text and where it came from (for the live trace)."""
        if self.memory is not None and (t := self.memory.get_paper_text(paper["id"])):
            return t, "from memory"
        try:
            text = pdf.download_text(paper["pdf_url"], self.s.max_pdf_pages)
            how = "downloaded PDF"
        except Exception:  # noqa: BLE001 - a broken PDF should not stop the run
            text, how = "", ""
        if not text:
            # Not saved to memory: a later run should try the PDF again.
            return paper["summary"], "abstract only, PDF unavailable"
        if self.memory is not None:
            self.memory.save_paper(paper, text)
        return text, how

    def build_chunks(self, papers: list[dict]) -> list[dict]:
        emit("read", f"Reading {len(papers)} papers")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(self._paper_text, papers))
        emit("read", "Papers read", detail="\n".join(
            f"{p['title'][:80]}  ({len(text.split()):,} words, {how})" for p, (text, how) in zip(papers, results, strict=True)))
        chunks = []
        for p, (text, _) in zip(papers, results, strict=True):
            chunks.append({"paper_id": p["id"], "title": p["title"], "text": p["summary"]})
            if text != p["summary"]:
                chunks += [{"paper_id": p["id"], "title": p["title"], "text": c}
                           for c in pdf.chunk(text, self.s.chunk_words, self.s.chunk_overlap)]
        return chunks

    # ---------- evidence ----------
    def select_passages(self, question: str, papers: list[dict]) -> tuple[list[dict], dict]:
        chunks = self.build_chunks(papers)
        method = {"hybrid": "BM25 + embeddings", "dense": "embeddings only", "bm25": "BM25 only"}[self.opts.retrieval_mode]
        emit("read", f"Ranking {len(chunks)} chunks with {method}")
        top = hybrid.rank(question, chunks, self.embedder, self.opts.retrieval_mode,
                          self.s.top_k_passages, memory=self.memory)
        if self.opts.use_compression:
            passages, stats = cmp.compress(question, top, self.embedder, self.s.context_token_budget)
        else:
            passages, stats = cmp.truncate(top, self.s.uncompressed_token_cap)
        if self.opts.use_compression:
            emit("read", f"Compressed the evidence from {stats['tokens_before']:,} to {stats['tokens_after']:,} tokens")
        for i, p in enumerate(passages, 1):
            p["pid"] = f"P{i}"
        stats["chunks_total"] = len(chunks)
        return passages, stats

    def draft_claims(self, question: str, passages: list[dict]) -> list[dict]:
        if not passages:
            return []
        emit("read", f"Writing short claims from {len(passages)} passages")
        evidence = "\n\n".join(f"[{p['pid']}] ({p['title']}) {p['text']}" for p in passages)
        msg = self.llm.invoke("read", [SystemMessage(prompts.READ_SYSTEM),
                                       HumanMessage(f"Question: {question}\n\nPassages:\n{evidence}")])
        thought("read", self.llm)
        raw = parse_json(text_of(msg), {"claims": []}).get("claims", [])
        valid = {p["pid"] for p in passages}
        claims = []
        for c in raw[:8]:
            if not isinstance(c, dict) or not str(c.get("text", "")).strip():
                continue
            ids = [str(x).strip() for x in (c.get("passage_ids") or []) if str(x).strip() in valid]
            claims.append({"id": f"C{len(claims) + 1}", "text": str(c["text"]).strip(),
                           "passage_ids": ids, "status": "unchecked", "evidence": "", "reason": ""})
        return claims

    def __call__(self, state: dict) -> dict:
        before = self.llm.snapshot()
        passages, stats = self.select_passages(state["question"], state.get("papers", []))
        claims = self.draft_claims(state["question"], passages)
        return {"passages": passages, "context_stats": stats, "claims": claims,
                "usage": usage_entry("read", self.llm, before)}
