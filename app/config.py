"""Central configuration.

All tunables live here so that retrieval behaviour can be changed without
touching logic. Secrets are read from the environment only -- never committed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "samples"
DATA_DIR = PROJECT_ROOT / "data"
INDEX_PATH = DATA_DIR / "index.pkl"
LOG_PATH = DATA_DIR / "events.jsonl"


@dataclass(frozen=True)
class Settings:
    """Runtime settings, resolved from environment variables with defaults."""

    # --- Chunking -------------------------------------------------------
    chunk_size: int = 900          # characters, not tokens: cheap and stable
    chunk_overlap: int = 150       # preserves sentences spanning a boundary

    # --- Retrieval ------------------------------------------------------
    top_k: int = 5                 # chunks handed to the LLM
    candidate_k: int = 20          # pre-MMR candidate pool
    min_similarity: float = 0.25   # abstention floor; below this we say "not found"
    mmr_lambda: float = 0.6        # 1.0 = pure relevance, 0.0 = pure diversity

    # --- Embeddings -----------------------------------------------------
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- LLM ------------------------------------------------------------
    # Chosen for latency: grounded extraction does not need a frontier model,
    # and flash-lite answers in ~3s against ~23s for gemini-3.5-flash.
    # Override with LLM_MODEL in the environment.
    llm_model: str = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")
    llm_timeout_s: int = 60
    max_output_tokens: int = 900

    # --- Uploads --------------------------------------------------------
    max_upload_mb: int = 20
    allowed_extensions: tuple = (".pdf", ".docx", ".txt", ".md")

    @property
    def google_api_key(self) -> str:
        return os.environ.get("GOOGLE_API_KEY", "").strip()

    @property
    def has_llm(self) -> bool:
        return bool(self.google_api_key)


SETTINGS = Settings()


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
