"""Small local embedding model (bge-small, ~130 MB RAM, runs on CPU via ONNX).
Vectors are normalised, so a dot product equals cosine similarity."""
from __future__ import annotations

import threading
from typing import Protocol

import numpy as np

from ..config import SETTINGS


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    _instance = None
    _lock = threading.Lock()

    def __init__(self, model_name: str | None = None):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name or SETTINGS.embed_model,
                                   cache_dir=str(SETTINGS.model_dir))

    @classmethod
    def shared(cls) -> "FastEmbedder":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
        return cls._instance

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = np.array(list(self.model.embed(texts, batch_size=32)), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
