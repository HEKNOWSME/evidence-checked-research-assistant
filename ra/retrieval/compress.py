"""Context compression: keep only the sentences of each passage that relate to the question,
drop near-duplicate sentences across passages, and stop at a token budget.

This matters on the free tier: Groq allows about 8K tokens per minute per model, and the
verifier and writer each need the evidence in their prompt.
"""
from __future__ import annotations

import re

import numpy as np

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def estimate_tokens(text: str) -> int:
    """About 4 characters per token for English; close enough for budgeting."""
    return max(1, len(text) // 4)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text) if len(s.strip()) > 20]


def compress(question: str, passages: list[dict], embedder, budget: int,
             keep_per_passage: int = 3, min_sim: float = 0.45, dedupe_sim: float = 0.92) -> tuple[list[dict], dict]:
    before = sum(estimate_tokens(p["text"]) for p in passages)
    q = embedder.embed([question])[0]
    kept_vecs: list[np.ndarray] = []
    out, used = [], 0

    for p in passages:                      # passages arrive best-first
        sents = split_sentences(p["text"]) or [p["text"]]
        vecs = embedder.embed(sents)
        sims = vecs @ q
        order = [int(i) for i in np.argsort(-sims)]
        chosen = [i for i in order if sims[i] >= min_sim][:keep_per_passage] or order[:1]
        picked = []
        for i in sorted(chosen):            # keep original sentence order for readability
            if any(float(vecs[i] @ v) > dedupe_sim for v in kept_vecs):
                continue
            picked.append(sents[i])
            kept_vecs.append(vecs[i])
        if not picked:
            continue
        text = " ".join(picked)
        cost = estimate_tokens(text)
        if used + cost > budget and out:
            break
        out.append({**p, "text": text})
        used += cost

    stats = {"tokens_before": before, "tokens_after": used,
             "ratio": round(used / before, 3) if before else 1.0,
             "passages_in": len(passages), "passages_out": len(out)}
    return out, stats


def truncate(passages: list[dict], cap: int) -> tuple[list[dict], dict]:
    """No-compression path (used by the ablation): full passages up to a hard cap."""
    before = sum(estimate_tokens(p["text"]) for p in passages)
    out, used = [], 0
    for p in passages:
        cost = estimate_tokens(p["text"])
        if used + cost > cap and out:
            break
        out.append(p)
        used += cost
    return out, {"tokens_before": before, "tokens_after": used, "ratio": round(used / before, 3) if before else 1.0,
                 "passages_in": len(passages), "passages_out": len(out)}
