"""Generate text embeddings with the Gemini API.

The same model, dimension, and client are used for document chunks and user
questions. Only the ``task_type`` differs, as the Gemini API recommends.

Rate limits:
- A ``RateLimiter`` limits how many texts are sent in any 60-second window, so
  the free-tier quota is respected across batches.
- On HTTP 429/503 responses, Gemini often sends a ``RetryInfo`` ``retryDelay``.
  The retry waits for at least that duration. Fixed exponential backoff is used
  only when Gemini gives no wait duration.
- A retry wait is never longer than ``max_retry_wait_seconds`` (default 120s).
  A daily quota error can ask for a wait of 19 to 21 hours. The embedder fails
  at once with a clear quota message instead of sleeping in the app process.
  Daily quota errors fail without a retry even when no wait time is given.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.retry import (
    format_wait as _format_wait,
    is_daily_quota_error as _is_daily_quota_error,
    is_retryable_error as _is_retryable_error,
    parse_retry_delay,
)

logger = logging.getLogger(__name__)

TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"
DEFAULT_BATCH_SIZE = 50


def batch_size_for_rate(texts_per_minute: int | float) -> int:
    """Return a batch size that does not exceed the configured text rate."""
    return max(1, min(DEFAULT_BATCH_SIZE, int(texts_per_minute)))


class EmbeddingError(RuntimeError):
    """Raised when embeddings cannot be generated."""


class RateLimiter:
    """Limit the number of texts sent in any sliding 60-second window.

    ``clock`` and ``sleep`` can be replaced in tests. With the defaults, the
    limiter uses the real monotonic clock and ``time.sleep``.
    """

    def __init__(
        self,
        texts_per_minute: float = 100.0,
        *,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if texts_per_minute <= 0:
            raise ValueError("texts_per_minute must be greater than 0.")
        self.texts_per_minute = float(texts_per_minute)
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[tuple[float, int]] = deque()
        self._lock = threading.Lock()

    def sleep(self, seconds: float) -> None:
        """Sleep for a retry wait, using the configured sleep function."""
        if seconds > 0:
            self._sleep(seconds)

    def acquire(self, texts: int) -> float:
        """Wait until ``texts`` more texts fit in the window. Returns the wait time."""
        if texts <= 0:
            raise ValueError("texts must be greater than 0.")
        if texts > self.texts_per_minute:
            raise ValueError(
                f"Cannot send {texts} texts at once. The limit is "
                f"{self.texts_per_minute:g} texts per minute."
            )
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._sent and now - self._sent[0][0] >= self.window_seconds:
                    self._sent.popleft()
                used = sum(count for _, count in self._sent)
                if used + texts <= self.texts_per_minute:
                    self._sent.append((now, texts))
                    return waited
                wait = max(0.0, self.window_seconds - (now - self._sent[0][0]))
            self._sleep(wait)
            waited += wait


class GeminiEmbedder:
    """Calls the Gemini embedding model for documents and queries."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimension: int = 768,
        *,
        client: genai.Client | None = None,
        batch_size: int | None = None,
        max_retries: int = 5,
        base_delay: float = 1.5,
        texts_per_minute: float = 100.0,
        retry_delay_margin: float = 0.25,
        max_retry_wait_seconds: float = 120.0,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        if not api_key and client is None:
            raise EmbeddingError("GEMINI_API_KEY is not set. Add it to your .env file.")
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        if max_retries < 0:
            raise ValueError("max_retries must be 0 or greater.")
        if texts_per_minute <= 0:
            raise ValueError("texts_per_minute must be greater than 0.")
        if batch_size is None:
            batch_size = batch_size_for_rate(texts_per_minute)
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")
        if batch_size > texts_per_minute:
            raise ValueError(
                f"batch_size ({batch_size}) must not be greater than "
                f"texts_per_minute ({texts_per_minute:g})."
            )
        if retry_delay_margin < 0:
            raise ValueError("retry_delay_margin must be 0 or greater.")
        if max_retry_wait_seconds < 0:
            raise ValueError("max_retry_wait_seconds must be 0 or greater.")

        self._api_key = api_key
        self.model = model
        self.dimension = dimension
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.texts_per_minute = texts_per_minute
        self.retry_delay_margin = retry_delay_margin
        self.max_retry_wait_seconds = max_retry_wait_seconds
        self._client = client
        self._closed_client = client is not None
        self._rate_limiter = rate_limiter or RateLimiter(texts_per_minute)

    def _get_client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _is_retryable(self, exc: Exception) -> bool:
        return _is_retryable_error(exc)

    def _retry_delay(self, exc: Exception, attempt: int) -> tuple[float, str]:
        """Return the wait time before the next attempt and a short reason."""
        hinted = parse_retry_delay(exc)
        if hinted is not None:
            return hinted + self.retry_delay_margin, f"Gemini asked to wait {hinted:g}s"
        return self.base_delay * (2**attempt), "exponential backoff"

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        client = self._get_client()
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.dimension,
        )
        last_error: Exception | None = None
        long_quota_wait: float | None = None
        daily_quota = False
        for attempt in range(self.max_retries + 1):
            self._rate_limiter.acquire(len(batch))
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=config,
                )
                embeddings = response.embeddings or []
                if len(embeddings) != len(batch):
                    raise EmbeddingError(
                        f"Gemini returned {len(embeddings)} embeddings for {len(batch)} inputs."
                    )
                vectors = [list(item.values or []) for item in embeddings]
                for vector in vectors:
                    if len(vector) != self.dimension:
                        raise EmbeddingError(
                            f"Gemini returned an embedding with {len(vector)} values, "
                            f"expected {self.dimension}. Check EMBEDDING_DIMENSION."
                        )
                return vectors
            except EmbeddingError:
                raise
            except (genai_errors.APIError, OSError) as exc:
                last_error = exc
                if not self._is_retryable(exc) or attempt == self.max_retries:
                    break
                hinted = parse_retry_delay(exc)
                is_daily = _is_daily_quota_error(exc)
                delay, reason = self._retry_delay(exc, attempt)
                if is_daily or delay > self.max_retry_wait_seconds:
                    daily_quota = is_daily
                    if hinted is not None and hinted > self.max_retry_wait_seconds:
                        long_quota_wait = hinted
                    elif not is_daily:
                        long_quota_wait = delay
                    logger.warning(
                        "Gemini embedding request failed (attempt %d/%d): %s. "
                        "Not retrying: the requested wait (%s) is too long for an "
                        "interactive app or the quota is a daily quota.",
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        reason,
                    )
                    break
                logger.warning(
                    "Gemini embedding request failed (attempt %d/%d): %s. Retrying in %.2fs (%s).",
                    attempt + 1,
                    self.max_retries + 1,
                    exc,
                    delay,
                    reason,
                )
                self._rate_limiter.sleep(delay)
            except Exception as exc:  # unexpected SDK error
                last_error = exc
                break

        message = f"Gemini embedding request failed: {last_error}"
        if last_error is not None:
            if long_quota_wait is not None:
                message += (
                    f" Gemini asked the app to wait about {_format_wait(long_quota_wait)} "
                    "before retrying. The app stopped instead of waiting. This usually "
                    "means the Gemini embedding quota is exhausted. Try again when the "
                    "quota resets, or check your Gemini plan and quota."
                )
            elif daily_quota:
                message += (
                    " The Gemini embedding daily quota is exhausted. Try again when "
                    "the quota resets, or check your Gemini plan and quota."
                )
            elif self._is_retryable(last_error):
                message += " The API rate limit or service is busy. Try again in a moment."
        raise EmbeddingError(message) from last_error

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        for index, text in enumerate(items):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Cannot embed empty or non-string text at position {index}.")

        vectors: list[list[float]] = []
        total_batches = (len(items) + self.batch_size - 1) // self.batch_size
        for batch_number, start in enumerate(range(0, len(items), self.batch_size), start=1):
            batch = items[start : start + self.batch_size]
            logger.info("Embedding batch %d/%d (%d texts)", batch_number, total_batches, len(batch))
            vectors.extend(self._embed_batch(batch, task_type))
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document chunks for indexing."""
        return self._embed(texts, TASK_DOCUMENT)

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question for similarity search."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Cannot embed an empty question.")
        return self._embed([text.strip()], TASK_QUERY)[0]

    def close(self) -> None:
        """Close the underlying Gemini client when this instance owns it."""
        if self._client is not None and not self._closed_client:
            close = getattr(self._client, "close", None)
            if callable(close):
                close()
            self._client = None
            self._closed_client = True
