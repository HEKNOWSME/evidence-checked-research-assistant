"""Persistent memory in one SQLite file.

- answers:     past questions with their full final state, reused for repeated questions
- papers:      downloaded paper text, so a PDF is fetched and parsed only once
- embeddings:  chunk vectors, so a chunk is embedded only once
- searches:    arXiv search results by query
- llm_cache:   LLM responses (used by the evaluation, so reruns cost nothing)
- usage:       question counters for the demo's daily cap
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import threading
from pathlib import Path

import numpy as np

from .config import SETTINGS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (qnorm TEXT PRIMARY KEY, question TEXT, vector BLOB, state TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS papers (id TEXT PRIMARY KEY, meta TEXT, text TEXT);
CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB);
CREATE TABLE IF NOT EXISTS searches (query TEXT PRIMARY KEY, result TEXT);
CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS usage (day TEXT PRIMARY KEY, count INTEGER);
"""


def normalise(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", q.lower())).strip()


def _to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def _from_blob(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32)


class Memory:
    def __init__(self, path: Path | str | None = None):
        path = Path(path) if path else SETTINGS.db_path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Streamlit runs callbacks on several threads, so share one connection behind a lock.
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(_SCHEMA)

    def _q(self, sql: str, args: tuple = ()) -> list[tuple]:
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
            self._db.commit()
        return rows

    # ---------- answers ----------
    def find_answer(self, question: str, q_vec: np.ndarray | None) -> dict | None:
        rows = self._q("SELECT state FROM answers WHERE qnorm=?", (normalise(question),))
        if rows:
            return json.loads(rows[0][0])
        if q_vec is None:
            return None
        best, best_sim = None, SETTINGS.memory_similarity
        for state, blob in self._q("SELECT state, vector FROM answers WHERE vector IS NOT NULL"):
            v = _from_blob(blob)
            sim = float(np.dot(v, q_vec) / (np.linalg.norm(v) * np.linalg.norm(q_vec) + 1e-9))
            if sim >= best_sim:
                best, best_sim = state, sim
        return json.loads(best) if best else None

    def save_answer(self, question: str, q_vec: np.ndarray | None, state: dict) -> None:
        self._q("INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?)",
                (normalise(question), question, _to_blob(q_vec) if q_vec is not None else None,
                 json.dumps(state), dt.datetime.now().isoformat(timespec="seconds")))

    # ---------- papers ----------
    def get_paper_text(self, paper_id: str) -> str | None:
        rows = self._q("SELECT text FROM papers WHERE id=?", (paper_id,))
        return rows[0][0] if rows else None

    def save_paper(self, paper: dict, text: str) -> None:
        self._q("INSERT OR REPLACE INTO papers VALUES (?,?,?)", (paper["id"], json.dumps(paper), text))

    # ---------- embeddings ----------
    def get_vectors(self, keys: list[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for i in range(0, len(keys), 500):
            part = keys[i:i + 500]
            marks = ",".join("?" * len(part))
            for k, b in self._q(f"SELECT key, vector FROM embeddings WHERE key IN ({marks})", tuple(part)):
                out[k] = _from_blob(b)
        return out

    def save_vectors(self, items: dict[str, np.ndarray]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO embeddings VALUES (?,?)",
                                 [(k, _to_blob(v)) for k, v in items.items()])
            self._db.commit()

    # ---------- searches ----------
    def get_search(self, query: str) -> list[dict] | None:
        rows = self._q("SELECT result FROM searches WHERE query=?", (query,))
        return json.loads(rows[0][0]) if rows else None

    def save_search(self, query: str, result: list[dict]) -> None:
        self._q("INSERT OR REPLACE INTO searches VALUES (?,?)", (query, json.dumps(result)))

    # ---------- LLM cache (implements llm.Cache) ----------
    def get(self, key: str) -> dict | None:
        rows = self._q("SELECT value FROM llm_cache WHERE key=?", (key,))
        return json.loads(rows[0][0]) if rows else None

    def put(self, key: str, value: dict) -> None:
        self._q("INSERT OR REPLACE INTO llm_cache VALUES (?,?)", (key, json.dumps(value)))

    # ---------- daily usage ----------
    def used_today(self) -> int:
        rows = self._q("SELECT count FROM usage WHERE day=?", (dt.date.today().isoformat(),))
        return rows[0][0] if rows else 0

    def count_question(self) -> None:
        day = dt.date.today().isoformat()
        self._q("INSERT INTO usage VALUES (?,1) ON CONFLICT(day) DO UPDATE SET count=count+1", (day,))
