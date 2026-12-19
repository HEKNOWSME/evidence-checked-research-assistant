"""Hybrid search: BM25 keyword scores + dense embedding similarity, merged with
Reciprocal Rank Fusion (RRF).

Why both? BM25 is good at exact terms ("QLoRA", "NF4"); embeddings are good at paraphrases
("reduce memory" ~ "lower GPU footprint"). RRF merges the two rankings without having to
calibrate their very different score scales: score(d) = sum over rankers of 1 / (k + rank(d)).
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
from rank_bm25 import BM25Okapi

RRF_K = 60
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def chunk_key(paper_id: str, text: str) -> str:
    return f"{paper_id}:{hashlib.md5(text.encode()).hexdigest()[:12]}"


def embed_chunks(chunks: list[dict], embedder, memory=None) -> np.ndarray:
    """Embed chunks, reusing vectors stored in memory."""
    keys = [chunk_key(c["paper_id"], c["text"]) for c in chunks]
    cached = memory.get_vectors(keys) if memory is not None else {}
    missing = [i for i, k in enumerate(keys) if k not in cached]
    if missing:
        new = embedder.embed([chunks[i]["text"] for i in missing])
        fresh = {keys[i]: new[j] for j, i in enumerate(missing)}
        if memory is not None:
            memory.save_vectors(fresh)
        cached.update(fresh)
    return np.stack([cached[k] for k in keys]) if keys else np.zeros((0, 384), dtype=np.float32)


def rank(question: str, chunks: list[dict], embedder, mode: str = "hybrid", k: int = 8,
         memory=None) -> list[dict]:
    """Return the top-k chunks with their scores and the rank each method gave them.
    `chunks` are dicts with at least paper_id, title and text."""
    if not chunks:
        return []
    n = len(chunks)
    bm25_rank: dict[int, int] = {}
    dense_rank: dict[int, int] = {}

    if mode in ("hybrid", "bm25"):
        bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        scores = bm25.get_scores(tokenize(question))
        bm25_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-scores))}

    if mode in ("hybrid", "dense"):
        vecs = embed_chunks(chunks, embedder, memory)
        q = embedder.embed([question])[0]
        sims = vecs @ q
        dense_rank = {int(i): r + 1 for r, i in enumerate(np.argsort(-sims))}

    fused = []
    for i in range(n):
        s = 0.0
        if bm25_rank:
            s += 1.0 / (RRF_K + bm25_rank[i])
        if dense_rank:
            s += 1.0 / (RRF_K + dense_rank[i])
        fused.append(s)

    order = sorted(range(n), key=lambda i: -fused[i])[:k]
    return [{**chunks[i], "score": round(fused[i], 5),
             "bm25_rank": bm25_rank.get(i), "dense_rank": dense_rank.get(i)} for i in order]
