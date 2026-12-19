"""Reader agent: gets paper text (cached), ranks chunks with hybrid search, compresses them,
then makes one LLM call to write atomic claims that cite the passages."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage

from .. import prompts
from ..llm import text_of
from ..retrieval import compress as cmp
from ..retrieval import hybrid
from ..tools import pdf
from ..util import parse_json, usage_entry


class ReaderAgent:
    def __init__(self, llm, memory, embedder, settings, opts):
        self.llm, self.memory, self.embedder, self.s, self.opts = llm, memory, embedder, settings, opts

    # ---------- paper text ----------
    def _paper_text(self, paper: dict) -> str:
        if self.memory is not None and (t := self.memory.get_paper_text(paper["id"])):
            return t
        try:
            text = pdf.download_text(paper["pdf_url"], self.s.max_pdf_pages)
        except Exception:  # noqa: BLE001 - a broken PDF should not stop the run
            text = ""
        text = text or paper["summary"]
        if self.memory is not None:
            self.memory.save_paper(paper, text)
        return text

    def build_chunks(self, papers: list[dict]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=4) as pool:
            texts = list(pool.map(self._paper_text, papers))
        chunks = []
        for p, text in zip(papers, texts):
            chunks.append({"paper_id": p["id"], "title": p["title"], "text": p["summary"]})
            if text != p["summary"]:
                chunks += [{"paper_id": p["id"], "title": p["title"], "text": c}
                           for c in pdf.chunk(text, self.s.chunk_words, self.s.chunk_overlap)]
        return chunks

    # ---------- evidence ----------
    def select_passages(self, question: str, papers: list[dict]) -> tuple[list[dict], dict]:
        chunks = self.build_chunks(papers)
        top = hybrid.rank(question, chunks, self.embedder, self.opts.retrieval_mode,
                          self.s.top_k_passages, memory=self.memory)
        if self.opts.use_compression:
            passages, stats = cmp.compress(question, top, self.embedder, self.s.context_token_budget)
        else:
            passages, stats = cmp.truncate(top, self.s.uncompressed_token_cap)
        for i, p in enumerate(passages, 1):
            p["pid"] = f"P{i}"
        stats["chunks_total"] = len(chunks)
        return passages, stats

    def draft_claims(self, question: str, passages: list[dict]) -> list[dict]:
        if not passages:
            return []
        evidence = "\n\n".join(f"[{p['pid']}] ({p['title']}) {p['text']}" for p in passages)
        msg = self.llm.invoke("read", [SystemMessage(prompts.READ_SYSTEM),
                                       HumanMessage(f"Question: {question}\n\nPassages:\n{evidence}")])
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
