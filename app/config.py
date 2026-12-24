"""Application configuration loaded from environment variables.

Secrets are never hardcoded. Values come from the environment, optionally
loaded from a local ``.env`` file by python-dotenv.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv


class ConfigError(RuntimeError):
    """Raised when a required setting is missing or invalid."""


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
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

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    def require_gemini(self) -> str:
        """Return the Gemini API key or raise a clear error when it is missing."""
        if not self.gemini_api_key:
            raise ConfigError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        return self.gemini_api_key

    def require_pinecone(self) -> str:
        """Return the Pinecone API key or raise a clear error when it is missing."""
        if not self.pinecone_api_key:
            raise ConfigError(
                "PINECONE_API_KEY is not set. Add it to your .env file."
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


def load_settings(env_file: str | None = ".env") -> Settings:
    """Build Settings from the environment.

    A missing .env file is fine: real environment variables are still used.
    API keys are optional here so unit tests and config checks work without
    credentials. Use ``require_gemini`` / ``require_pinecone`` before calls.
    """
    if env_file is not None:
        load_dotenv(env_file, override=False)

    settings = Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        chat_model=_env_str("GEMINI_CHAT_MODEL", "gemini-2.5-flash"),
        embedding_model=_env_str("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
        embedding_dimension=_env_int("EMBEDDING_DIMENSION", 768),
        gemini_embed_texts_per_minute=_env_int("GEMINI_EMBED_TEXTS_PER_MINUTE", 100),
        gemini_embed_max_retries=_env_int("GEMINI_EMBED_MAX_RETRIES", 5),
        embedding_cache_path=_env_str(
            "EMBEDDING_CACHE_PATH", "data/embedding_cache.sqlite3"
        ),
        pinecone_api_key=os.getenv("PINECONE_API_KEY", "").strip(),
        pinecone_index_name=_env_str("PINECONE_INDEX_NAME", "document-intelligence"),
        pinecone_cloud=_env_str("PINECONE_CLOUD", "aws"),
        pinecone_region=_env_str("PINECONE_REGION", "us-east-1"),
        pinecone_namespace=_env_str("PINECONE_NAMESPACE", "documents"),
        chunk_size=_env_int("CHUNK_SIZE", 1000),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        top_k=_env_int("TOP_K", 5),
        min_similarity_score=_env_float("MIN_SIMILARITY_SCORE", 0.35),
        history_max_turns=_env_int("HISTORY_MAX_TURNS", 6),
        max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 20),
    )
    settings.validate()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached settings for the running process."""
    return load_settings()
