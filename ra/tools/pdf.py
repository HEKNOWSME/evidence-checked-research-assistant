"""Download a paper PDF, extract its text with PyMuPDF and split it into overlapping chunks."""
from __future__ import annotations

import re

import requests

from ..config import SETTINGS

HEADERS = {"User-Agent": "research-assistant-student-project/1.0"}


def download_text(pdf_url: str, max_pages: int | None = None) -> str:
    import pymupdf  # imported lazily: heavy module

    max_pages = max_pages or SETTINGS.max_pdf_pages
    r = requests.get(pdf_url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    with pymupdf.open(stream=r.content, filetype="pdf") as doc:
        pages = [doc[i].get_text() for i in range(min(max_pages, doc.page_count))]
    return clean(" ".join(pages))


def clean(text: str) -> str:
    text = re.sub(r"-\n(\w)", r"\1", text)      # re-join hyphenated line breaks
    text = re.sub(r"\s+", " ", text)
    # Drop the reference list: it matches many keywords but carries no claims.
    m = re.search(r"\b(References|REFERENCES|Bibliography)\b(?!.*\b(References|REFERENCES)\b)", text)
    if m and m.start() > len(text) * 0.5:
        text = text[: m.start()]
    return text.strip()


def chunk(text: str, words: int | None = None, overlap: int | None = None) -> list[str]:
    words = words or SETTINGS.chunk_words
    overlap = overlap if overlap is not None else SETTINGS.chunk_overlap
    toks = text.split()
    if not toks:
        return []
    step = max(1, words - overlap)
    return [" ".join(toks[i:i + words]) for i in range(0, max(1, len(toks) - overlap), step)]
