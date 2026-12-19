"""Minimal arXiv API client: free, no key. Requests are spaced >= 3 s apart as arXiv asks,
and results are cached in memory so the same query is never sent twice."""
from __future__ import annotations

import re
import threading
import time
import xml.etree.ElementTree as ET

import requests

from ..config import SETTINGS

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom"}
ML_CATEGORIES = "(cat:cs.LG OR cat:cs.CL OR cat:cs.AI OR cat:cs.CV OR cat:stat.ML OR cat:cs.CR OR cat:cs.NE)"
HEADERS = {"User-Agent": "research-assistant-student-project/1.0"}

_lock = threading.Lock()
_last = 0.0


def _get(params: dict) -> str:
    global _last
    with _lock:
        wait = SETTINGS.arxiv_delay - (time.time() - _last)
        if wait > 0:
            time.sleep(wait)
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
        finally:
            _last = time.time()
    r.raise_for_status()
    return r.text


def strip_version(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip())


def _parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for e in root.findall("a:entry", NS):
        raw_id = (e.findtext("a:id", "", NS) or "").rsplit("/abs/", 1)[-1]
        if not raw_id:
            continue
        pid = strip_version(raw_id)
        pdf = next((link.get("href") for link in e.findall("a:link", NS) if link.get("title") == "pdf"),
                   f"https://arxiv.org/pdf/{pid}")
        papers.append({
            "id": pid,
            "title": " ".join((e.findtext("a:title", "", NS) or "").split()),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)],
            "published": (e.findtext("a:published", "", NS) or "")[:10],
            "summary": " ".join((e.findtext("a:summary", "", NS) or "").split()),
            "pdf_url": pdf,
        })
    return papers


def _keywords(query: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9\-]+", query)
    stop = {"the", "a", "an", "of", "and", "or", "in", "on", "for", "to", "with", "how", "what",
            "does", "do", "is", "are", "vs", "versus", "by", "from"}
    return [w for w in words if w.lower() not in stop][:6]


def _rerank(kws: list[str], papers: list[dict]) -> list[dict]:
    """Score = 3 x keywords in the title + keywords in the abstract, with a bonus when the title
    starts with a keyword (method papers are often titled 'LoRA: ...'). arXiv order breaks ties."""
    low = [k.lower() for k in kws]

    def score(item):
        i, p = item
        title, abstract = p["title"].lower(), p["summary"].lower()
        s = sum(3 * (k in title) + (k in abstract) for k in low)
        s += 2 * any(title.startswith(k + ":") or title.startswith(k + " ") for k in low)
        return (-s, i)

    return [p for _, p in sorted(enumerate(papers), key=score)]


def search(query: str, max_results: int | None = None, memory=None) -> list[dict]:
    """Search ML-related arXiv categories. All keywords must match; if that finds nothing,
    fall back to any keyword in title/abstract."""
    max_results = max_results or SETTINGS.papers_per_query
    cache_key = f"{query.lower().strip()}|{max_results}"
    if memory is not None and (hit := memory.get_search(cache_key)) is not None:
        return hit

    kws = _keywords(query)
    if not kws:
        return []
    # arXiv's own relevance ranking is weak, so fetch a wider pool and re-rank it locally.
    pool = max_results * 4
    strict = " AND ".join(f"all:{w}" for w in kws)
    papers = _parse(_get({"search_query": f"({strict}) AND {ML_CATEGORIES}",
                          "max_results": pool, "sortBy": "relevance"}))
    if len(papers) < max_results:
        loose = " OR ".join(f"abs:{w}" for w in kws)
        extra = _parse(_get({"search_query": f"({loose}) AND {ML_CATEGORIES}",
                             "max_results": pool, "sortBy": "relevance"}))
        seen = {p["id"] for p in papers}
        papers += [p for p in extra if p["id"] not in seen]
    papers = _rerank(kws, papers)[:max_results]
    if memory is not None:
        memory.save_search(cache_key, papers)
    return papers


def fetch_by_ids(ids: list[str]) -> list[dict]:
    """Look up papers by id (used to check that cited ids really exist)."""
    if not ids:
        return []
    return _parse(_get({"id_list": ",".join(strip_version(i) for i in ids), "max_results": len(ids)}))
