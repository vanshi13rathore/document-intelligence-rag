"""Application configuration loaded from environment variables or secrets.

Secrets are never hardcoded. Local runs can use environment variables and a
``.env`` file (python-dotenv). Streamlit deployments can pass ``st.secrets``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from dotenv import load_dotenv

DEMO_NAMESPACE = "public-demo"
DEMO_DOCUMENT_FILENAME = "public-demo-handbook.pdf"
DEMO_ALLOWED_FILENAMES = (
    DEMO_DOCUMENT_FILENAME,
    "os.pdf",
    "sample.pdf",
)
VALID_APP_MODES = ("local", "demo")


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


def _raw_value(name: str, secrets: Mapping[str, Any] | None = None) -> str | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        raw = None
        if secrets is not None:
            try:
                value = secrets.get(name)
            except Exception:
                value = None
            if value is not None and str(value).strip() != "":
                raw = str(value)
    return raw


def _env_str(
    name: str, default: str, secrets: Mapping[str, Any] | None = None
) -> str:
    value = _raw_value(name, secrets)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(
    name: str, default: int, secrets: Mapping[str, Any] | None = None
) -> int:
    raw = _raw_value(name, secrets)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(
    name: str, default: float, secrets: Mapping[str, Any] | None = None
) -> float:
    raw = _raw_value(name, secrets)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """All runtime settings for the RAG system."""

    # Gemini
    gemini_api_key: str = field(repr=False)
    chat_model: str
    embedding_model: str
    embedding_dimension: int
    gemini_embed_texts_per_minute: int
    gemini_embed_max_retries: int
    embedding_cache_path: str

    # Pinecone
    pinecone_api_key: str = field(repr=False)
    pinecone_index_name: str
    pinecone_cloud: str
    pinecone_region: str
    pinecone_namespace: str

    # RAG
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity_score: float
    history_max_turns: int

    # Upload
    max_file_size_mb: int

    # Application mode: local (full workspace) or demo (read-only public demo).
    app_mode: str = "local"

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def is_demo(self) -> bool:
        return self.app_mode == "demo"

    def require_gemini(self) -> str:
        """Return the Gemini API key or raise a clear error when it is missing."""
        if not self.gemini_api_key:
            raise ConfigError(
                "GEMINI_API_KEY is not set. Add it to your .env file or Streamlit secrets."
            )
        return self.gemini_api_key

    def require_pinecone(self) -> str:
        """Return the Pinecone API key or raise a clear error when it is missing."""
        if not self.pinecone_api_key:
            raise ConfigError(
                "PINECONE_API_KEY is not set. Add it to your .env file or Streamlit secrets."
            )
        return self.pinecone_api_key

    def validate(self) -> None:
        """Check that numeric settings are in a valid range."""
        if self.chunk_size <= 0:
            raise ConfigError("CHUNK_SIZE must be greater than 0.")
        if self.chunk_overlap < 0:
            raise ConfigError("CHUNK_OVERLAP must be 0 or greater.")
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.embedding_dimension <= 0:
            raise ConfigError("EMBEDDING_DIMENSION must be greater than 0.")
        if self.gemini_embed_texts_per_minute <= 0:
            raise ConfigError("GEMINI_EMBED_TEXTS_PER_MINUTE must be greater than 0.")
        if self.gemini_embed_max_retries < 0:
            raise ConfigError("GEMINI_EMBED_MAX_RETRIES must be 0 or greater.")
        if self.top_k <= 0:
            raise ConfigError("TOP_K must be greater than 0.")
        if not 0.0 <= self.min_similarity_score <= 1.0:
            raise ConfigError("MIN_SIMILARITY_SCORE must be between 0 and 1.")
        if self.history_max_turns < 0:
            raise ConfigError("HISTORY_MAX_TURNS must be 0 or greater.")
        if self.max_file_size_mb <= 0:
            raise ConfigError("MAX_FILE_SIZE_MB must be greater than 0.")
        if self.app_mode not in VALID_APP_MODES:
            raise ConfigError("APP_MODE must be 'local' or 'demo'.")
        if self.is_demo and self.pinecone_namespace != DEMO_NAMESPACE:
            raise ConfigError(
                f"APP_MODE=demo must use the dedicated '{DEMO_NAMESPACE}' namespace."
            )


def load_settings(
    env_file: str | None = ".env",
    secrets: Mapping[str, Any] | None = None,
) -> Settings:
    """Build Settings from the environment and optional secrets mapping.

    A missing .env file is fine: real environment variables are still used.
    Environment variables take precedence over the secrets mapping. API keys
    are optional here so unit tests and config checks work without credentials.
    Use ``require_gemini`` / ``require_pinecone`` before calls.
    """
    if env_file is not None:
        load_dotenv(env_file, override=False)

    app_mode = _env_str("APP_MODE", "local", secrets).lower()
    # In public demo mode the namespace is always fixed, so a missing or wrong
    # PINECONE_NAMESPACE value can never expose the private documents namespace.
    pinecone_namespace = (
        DEMO_NAMESPACE
        if app_mode == "demo"
        else _env_str("PINECONE_NAMESPACE", "documents", secrets)
    )

    settings = Settings(
        gemini_api_key=_env_str("GEMINI_API_KEY", "", secrets).strip(),
        chat_model=_env_str("GEMINI_CHAT_MODEL", "gemini-2.5-flash", secrets),
        embedding_model=_env_str(
            "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001", secrets
        ),
        embedding_dimension=_env_int("EMBEDDING_DIMENSION", 768, secrets),
        gemini_embed_texts_per_minute=_env_int(
            "GEMINI_EMBED_TEXTS_PER_MINUTE", 100, secrets
        ),
        gemini_embed_max_retries=_env_int("GEMINI_EMBED_MAX_RETRIES", 5, secrets),
        embedding_cache_path=_env_str(
            "EMBEDDING_CACHE_PATH", "data/embedding_cache.sqlite3", secrets
        ),
        pinecone_api_key=_env_str("PINECONE_API_KEY", "", secrets).strip(),
        pinecone_index_name=_env_str(
            "PINECONE_INDEX_NAME", "document-intelligence", secrets
        ),
        pinecone_cloud=_env_str("PINECONE_CLOUD", "aws", secrets),
        pinecone_region=_env_str("PINECONE_REGION", "us-east-1", secrets),
        pinecone_namespace=pinecone_namespace,
        chunk_size=_env_int("CHUNK_SIZE", 1000, secrets),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150, secrets),
        top_k=_env_int("TOP_K", 5, secrets),
        min_similarity_score=_env_float("MIN_SIMILARITY_SCORE", 0.35, secrets),
        history_max_turns=_env_int("HISTORY_MAX_TURNS", 6, secrets),
        max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 20, secrets),
        app_mode=app_mode,
    )
    settings.validate()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings for the running process."""
    return load_settings()
