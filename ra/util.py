from __future__ import annotations

import json
import re
from difflib import SequenceMatcher


def parse_json(text: str, default: dict) -> dict:
    """Extract the first JSON object from an LLM reply (tolerates code fences and chatter)."""
    if not text:
        return default
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return default
    try:
        value = json.loads(text[start:end + 1])
        return value if isinstance(value, dict) else default
    except json.JSONDecodeError:
        return default


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def quote_in_text(quote: str, text: str, min_ratio: float = 0.85) -> bool:
    """True if `quote` appears in `text`, allowing small differences (punctuation, a word or two)."""
    q, t = _norm(quote), _norm(text)
    if len(q) < 15:
        return False
    if q in t:
        return True
    m = SequenceMatcher(None, t, q, autojunk=False).find_longest_match(0, len(t), 0, len(q))
    return m.size / len(q) >= min_ratio


def usage_entry(node: str, llm, before: tuple[int, int, int]) -> list[dict]:
    c, i, o = llm.snapshot()
    return [{"node": node, "calls": c - before[0], "input_tokens": i - before[1], "output_tokens": o - before[2]}]
