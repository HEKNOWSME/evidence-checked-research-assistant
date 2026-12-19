"""Central settings. Everything tunable lives here or in environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.getenv(name, default).strip()


def _env_list(name: str, default: str) -> list[str]:
    return [x.strip() for x in _env(name, default).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    # "dev" = Gemini (private development and evaluation), "demo" = Groq (shared app)
    profile: str = field(default_factory=lambda: _env("LLM_PROFILE", "dev"))

    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-flash-latest"))
    # Seconds between Gemini calls, to stay under the free per-minute limit.
    gemini_min_interval: float = field(default_factory=lambda: float(_env("GEMINI_MIN_INTERVAL", "4")))

    # Groq models in fallback order. Each has its own free quota, so rotating spreads the load.
    groq_models: list[str] = field(default_factory=lambda: _env_list(
        "GROQ_MODELS", "openai/gpt-oss-120b,openai/gpt-oss-20b,qwen/qwen3.8-27b"))

    # Pipeline
    max_retries: int = 2                 # verifier -> search loops
    unsupported_threshold: float = 0.3   # retry when more than this share of claims is unsupported
    papers_per_query: int = 4
    max_papers: int = 8
    max_pdf_pages: int = 12
    chunk_words: int = 180
    chunk_overlap: int = 40
    top_k_passages: int = 8
    context_token_budget: int = 2500     # compressed evidence sent to the LLM
    uncompressed_token_cap: int = 6000   # hard cap when compression is switched off
    arxiv_delay: float = 3.0             # arXiv asks for >= 3 s between requests
    embed_model: str = "BAAI/bge-small-en-v1.5"
    memory_similarity: float = 0.93      # cosine needed to reuse a past answer

    # Demo protection
    session_cap: int = field(default_factory=lambda: int(_env("SESSION_CAP", "5")))
    daily_cap: int = field(default_factory=lambda: int(_env("DAILY_CAP", "40")))
    max_question_chars: int = 300

    data_dir: Path = field(default_factory=lambda: Path(_env("DATA_DIR", str(ROOT / "data"))))
    model_dir: Path = field(default_factory=lambda: Path(_env("MODEL_DIR", str(ROOT / "data" / "models"))))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "memory.sqlite"


@dataclass
class RunOptions:
    """Switches used by the evaluation to build ablated versions of the system."""
    retrieval_mode: str = "hybrid"   # hybrid | dense | bm25
    use_compression: bool = True
    use_verifier: bool = True
    use_memory: bool = True


SETTINGS = Settings()
