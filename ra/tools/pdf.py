"""Download a paper PDF, extract its text with PyMuPDF and split it into overlapping chunks."""
from __future__ import annotations

import re

import requests

from ..config import SETTINGS

HEADERS = {"User-Agent": "research-assistant-student-project/1.0"}


def _extract_pymupdf(data: bytes, max_pages: int) -> str:
    import pymupdf  # fast, but its DLL is blocked by Application Control on some Windows PCs

    with pymupdf.open(stream=data, filetype="pdf") as doc:
        return " ".join(doc[i].get_text() for i in range(min(max_pages, doc.page_count)))


def _extract_pypdf(data: bytes, max_pages: int) -> str:
    import io

    from pypdf import PdfReader  # pure Python: slower, but works everywhere

    reader = PdfReader(io.BytesIO(data))
    return " ".join((reader.pages[i].extract_text() or "") for i in range(min(max_pages, len(reader.pages))))


def download_text(pdf_url: str, max_pages: int | None = None) -> str:
    max_pages = max_pages or SETTINGS.max_pdf_pages
    r = requests.get(pdf_url, headers=HEADERS, timeout=60)
    r.raise_for_status()
    try:
        text = _extract_pymupdf(r.content, max_pages)
    except ImportError:
        text = _extract_pypdf(r.content, max_pages)
    return clean(text)


def clean(text: str) -> str:
    # PDF maths symbols can come out as unpaired surrogates, which are not valid UTF-8.
    text = text.encode("utf-8", "replace").decode("utf-8")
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
