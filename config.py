"""
Centralized configuration management for the PDF RAG Chatbot.

Loads settings from environment variables (and `.env` if present) using
`python-dotenv`, exposing strongly typed defaults and directory paths.
API keys are never hardcoded and are read only from environment variables.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

# Base project directory (workspace root)
BASE_DIR: Path = Path(__file__).resolve().parent

# Load .env file if it exists without overriding already-set OS env vars
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _default_llm_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("GOOGLE_API_KEY", "").strip():
        return "gemini"
    return "ollama"


@dataclass(frozen=True)
class AppConfig:
    """Immutable application configuration loaded from environment variables."""

    # Paths
    base_dir: Path = BASE_DIR
    data_raw_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "raw")
    data_processed_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "processed")
    storage_dir: Path = field(default_factory=lambda: BASE_DIR / "storage")
    vector_index_path: Path = field(default_factory=lambda: BASE_DIR / "storage" / "vector_index.faiss")
    chunks_metadata_path: Path = field(default_factory=lambda: BASE_DIR / "storage" / "chunks.json")
    evaluation_dir: Path = field(default_factory=lambda: BASE_DIR / "evaluation")

    # Embedding model
    embedding_model_name: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )
    embedding_dimension: int = 384
    embedding_max_seq_length: int = 256  # all-MiniLM-L6-v2 default max sequence length

    # Chunking defaults
    chunk_size: int = field(default_factory=lambda: _get_int("CHUNK_SIZE", 200))
    chunk_overlap: int = field(default_factory=lambda: _get_int("CHUNK_OVERLAP", 40))
    chunking_strategy: Literal["tokens", "words"] = field(
        default_factory=lambda: (
            "words" if os.getenv("CHUNKING_STRATEGY", "tokens").lower() == "words" else "tokens"
        )
    )

    # Retrieval defaults
    top_k: int = field(default_factory=lambda: _get_int("TOP_K", 5))
    similarity_threshold: float = field(
        default_factory=lambda: _get_float("SIMILARITY_THRESHOLD", 0.20)
    )

    # LLM defaults
    llm_provider: str = field(default_factory=_default_llm_provider)
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2:3b"))
    ollama_timeout: int = field(default_factory=lambda: _get_int("OLLAMA_TIMEOUT", 120))

    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    gemini_timeout: int = field(default_factory=lambda: _get_int("GEMINI_TIMEOUT", 60))

    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    # Generation parameters
    temperature: float = field(default_factory=lambda: _get_float("TEMPERATURE", 0.1))
    top_p: float = field(default_factory=lambda: _get_float("TOP_P", 0.9))
    max_tokens: int = field(default_factory=lambda: _get_int("MAX_TOKENS", 512))
    context_window_tokens: int = 4096

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    @property
    def gemini_api_key(self) -> str | None:
        """Read Gemini API key dynamically from the environment (never stored in repr/logs)."""
        key = (os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")).strip()
        return key or None

    @property
    def openai_api_key(self) -> str | None:
        """Read OpenAI API key dynamically from the environment (never stored in repr/logs)."""
        key = os.getenv("OPENAI_API_KEY", "").strip()
        return key or None

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for directory in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.storage_dir,
            self.evaluation_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure application-wide logging without exposing sensitive content."""
    effective_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, effective_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger("pdf_rag_chatbot")


def reload_env_from_dotenv() -> None:
    """
    Reload `.env` values into `os.environ` when variables are missing or empty,
    or when `.env` itself has changed since startup.
    """
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    from dotenv import dotenv_values

    for key, value in dotenv_values(env_path).items():
        if value is None:
            continue
        current = os.getenv(key)
        # Update if unset/empty, or keep explicit non-empty runtime overrides
        if current is None or current.strip() == "":
            os.environ[key] = value


def get_config() -> AppConfig:
    """Return an initialized AppConfig instance and ensure directories exist."""
    reload_env_from_dotenv()
    cfg = AppConfig()
    cfg.ensure_directories()
    return cfg
