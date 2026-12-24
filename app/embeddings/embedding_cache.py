"""Persistent SQLite cache for question (query) embeddings.

Only query embeddings are cached. Document embeddings for ingestion still use
``GeminiEmbedder.embed_documents`` directly and are not changed.

Cache identity:
- The question is normalized with Unicode NFKC, trimmed, and has repeated
  whitespace collapsed to one space. Letter case is preserved.
- The cache key is a SHA-256 hash of the cache format version, the normalized
  question, the embedding model, the embedding dimension, and the task type.
- Stored model, dimension, and vector values are checked again on every read.

Safety:
- A missing or unreadable database never breaks questions. The cache logs a
  warning and falls back to uncached Gemini requests.
- A corrupted database file is never deleted, renamed, or overwritten. The
  cache stops using it and leaves it as it is.
- The user question is never logged. Logs show only a short key prefix.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sqlite3
import threading
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.embeddings.embedder import TASK_QUERY, EmbeddingError

logger = logging.getLogger(__name__)

CACHE_FORMAT_VERSION = "v1"
DEFAULT_CACHE_PATH = "data/embedding_cache.sqlite3"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS query_embeddings (
    cache_key TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    vector_json TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def normalize_question(text: str) -> str:
    """Normalize a question for cache keys while preserving letter case."""
    if not isinstance(text, str):
        raise ValueError("Cannot embed an empty question.")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = " ".join(normalized.split())
    if not normalized:
        raise ValueError("Cannot embed an empty question.")
    return normalized


def _is_valid_vector(value: Any, dimension: int) -> bool:
    """Return True when ``value`` is a finite numeric vector of ``dimension``."""
    if not isinstance(value, list) or len(value) != dimension:
        return False
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        if not math.isfinite(float(item)):
            return False
    return True


def _parse_cached_vector(raw: str, dimension: int) -> list[float] | None:
    """Decode and validate a vector stored in SQLite. Return None if invalid."""
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if not _is_valid_vector(value, dimension):
        return None
    return [float(item) for item in value]


class QueryEmbeddingCache:
    """SQLite store for validated query embeddings.

    Each operation uses its own short-lived connection, so the cache is safe
    to share between threads. A busy timeout lets one writer wait for another
    instead of failing at once. This does not prevent two separate processes
    from both calling Gemini for the same question.
    """

    def __init__(self, path: str = DEFAULT_CACHE_PATH, *, timeout_seconds: float = 5.0) -> None:
        if timeout_seconds < 0:
            raise ValueError("timeout_seconds must be 0 or greater.")
        self.path = str(path)
        self.timeout_seconds = float(timeout_seconds)
        self._disabled = False
        self._initialized = False
        self._setup_guard = threading.Lock()
        self._setup()

    @property
    def disabled(self) -> bool:
        """True when the cache cannot be used and questions run uncached."""
        return self._disabled

    def _disable(self, reason: str, exc: BaseException | None = None) -> None:
        if not self._disabled:
            logger.warning(
                "Query embedding cache is unavailable at '%s': %s. "
                "Questions will use the Gemini API without the cache. "
                "The existing database file was left unchanged.",
                self.path,
                reason,
            )
            if exc is not None:
                logger.debug("Query embedding cache error", exc_info=exc)
        self._disabled = True

    @staticmethod
    def _is_transient_lock_error(exc: BaseException) -> bool:
        """Return True for a temporary SQLite busy or locked error."""
        code = getattr(exc, "sqlite_errorcode", None)
        if isinstance(code, int) and (code & 0xFF) in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        ):
            return True
        text = str(exc).lower()
        return "locked" in text or "busy" in text

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=self.timeout_seconds)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute(f"PRAGMA busy_timeout = {int(self.timeout_seconds * 1000)}")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _setup(self) -> None:
        with self._setup_guard:
            if self._initialized or self._disabled:
                return
            try:
                if self.path != ":memory:":
                    parent = Path(self.path).parent
                    parent.mkdir(parents=True, exist_ok=True)
                with self._connection() as conn:
                    conn.execute(_SCHEMA_SQL)
                self._initialized = True
            except (sqlite3.Error, OSError) as exc:
                if self._is_transient_lock_error(exc):
                    # A temporary lock is not a broken database. Try again on
                    # the next question instead of disabling the cache forever.
                    logger.warning(
                        "Query embedding cache is temporarily locked at '%s'. "
                        "Questions will use the Gemini API without the cache "
                        "for now. The cache will retry later.",
                        self.path,
                    )
                else:
                    # Never delete, rename, or overwrite a bad database. Keep
                    # the original file untouched and run without the cache.
                    self._disable("cannot open or initialize the database", exc)

    def _ensure_initialized(self) -> bool:
        if self._disabled:
            return False
        if not self._initialized:
            self._setup()
        return self._initialized

    @staticmethod
    def build_key(
        question: str,
        *,
        model: str,
        dimension: int,
        task_type: str = TASK_QUERY,
    ) -> str:
        """Return a stable SHA-256 key for the normalized question and model."""
        normalized = normalize_question(question)
        payload = json.dumps(
            [CACHE_FORMAT_VERSION, normalized, model, dimension, task_type],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def key_prefix(key: str) -> str:
        """Return a short key prefix that is safe to log."""
        return key[:12]

    def get(self, key: str, *, model: str, dimension: int) -> list[float] | None:
        """Return a validated cached vector, or None on a miss or bad data."""
        if not self._ensure_initialized():
            return None
        try:
            with self._connection() as conn:
                row = conn.execute(
                    "SELECT model, dimension, vector_json FROM query_embeddings "
                    "WHERE cache_key = ?",
                    (key,),
                ).fetchone()
        except (sqlite3.Error, OSError) as exc:
            if self._is_transient_lock_error(exc):
                logger.warning(
                    "Query embedding cache read skipped because the database is "
                    "temporarily locked (key=%s).",
                    self.key_prefix(key),
                )
                return None
            self._disable("database read failed", exc)
            return None
        if row is None:
            return None
        if row["model"] != model or row["dimension"] != dimension:
            logger.warning(
                "Ignoring cached query embedding with incompatible model or dimension (key=%s).",
                self.key_prefix(key),
            )
            return None
        vector = _parse_cached_vector(row["vector_json"], dimension)
        if vector is None:
            logger.warning(
                "Ignoring invalid cached query embedding (key=%s).",
                self.key_prefix(key),
            )
            return None
        return vector

    def put(
        self,
        key: str,
        vector: list[float],
        *,
        model: str,
        dimension: int,
    ) -> bool:
        """Store a validated vector. Return False when nothing was saved."""
        if not self._ensure_initialized():
            return False
        if not _is_valid_vector(vector, dimension):
            logger.warning(
                "Not caching an invalid query embedding (key=%s).",
                self.key_prefix(key),
            )
            return False
        payload = json.dumps([float(item) for item in vector], separators=(",", ":"))
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        try:
            with self._connection() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO query_embeddings "
                    "(cache_key, model, dimension, vector_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (key, model, dimension, payload, created_at),
                )
        except (sqlite3.Error, OSError) as exc:
            if self._is_transient_lock_error(exc):
                logger.warning(
                    "Query embedding cache write skipped because the database is "
                    "temporarily locked (key=%s).",
                    self.key_prefix(key),
                )
                return False
            self._disable("database write failed", exc)
            return False
        return True


class CachedQueryEmbedder:
    """Wrap a query embedder with a persistent cache and per-key locks.

    The per-key lock prevents two threads in this process from both calling
    Gemini for the same normalized question at the same time. Different
    questions use different locks, so they do not wait for each other. The
    lock only works inside one process. Separate processes can still make
    duplicate API calls for the same question.
    """

    def __init__(
        self,
        embedder: Any,
        cache: QueryEmbeddingCache,
        *,
        model: str,
        dimension: int,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        self.embedder = embedder
        self.cache = cache
        self.model = model
        self.dimension = dimension
        self._locks: dict[str, list[Any]] = {}
        self._locks_guard = threading.Lock()

    @contextmanager
    def _key_lock(self, key: str) -> Iterator[None]:
        with self._locks_guard:
            entry = self._locks.get(key)
            if entry is None:
                entry = [threading.Lock(), 0]
                self._locks[key] = entry
            entry[1] += 1
            lock = entry[0]
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._locks_guard:
                entry[1] -= 1
                if entry[1] == 0:
                    del self._locks[key]

    def embed_query(self, text: str) -> list[float]:
        """Return a cached query vector, or generate and cache a new one."""
        normalized = normalize_question(text)
        key = self.cache.build_key(
            normalized, model=self.model, dimension=self.dimension
        )
        cached = self.cache.get(key, model=self.model, dimension=self.dimension)
        if cached is not None:
            logger.info("Query embedding cache hit (key=%s).", self.cache.key_prefix(key))
            return cached

        with self._key_lock(key):
            # Another thread may have filled this key while we waited.
            cached = self.cache.get(key, model=self.model, dimension=self.dimension)
            if cached is not None:
                logger.info(
                    "Query embedding cache hit after wait (key=%s).",
                    self.cache.key_prefix(key),
                )
                return cached

            text_to_embed = text.strip()
            vector = self.embedder.embed_query(text_to_embed)
            if not _is_valid_vector(vector, self.dimension):
                raise EmbeddingError(
                    f"Query embedding has an invalid size or value, expected "
                    f"{self.dimension} finite numbers."
                )
            vector = [float(item) for item in vector]
            saved = self.cache.put(
                key, vector, model=self.model, dimension=self.dimension
            )
            logger.info(
                "Query embedding cache miss (key=%s, saved=%s).",
                self.cache.key_prefix(key),
                saved,
            )
            return vector
