"""Tests for embedding validation, retries, RetryInfo delays, and rate limits."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.embeddings.embedder import (
    TASK_DOCUMENT,
    TASK_QUERY,
    EmbeddingError,
    GeminiEmbedder,
    RateLimiter,
    parse_retry_delay,
)


class FakeTimeline:
    """Fake clock that records every sleep and moves time forward."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class FakeModels:
    def __init__(self, responses=None, error=None, errors=None):
        self.responses = list(responses or [])
        self.error = error
        self.errors = list(errors or [])
        self.calls = []

    def embed_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        elif self.error is not None:
            raise self.error
        if self.responses:
            vectors = self.responses.pop(0)
        else:
            vectors = [[0.1, 0.2, 0.3] for _ in contents]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=v) for v in vectors])


class FakeClient:
    def __init__(self, models):
        self.models = models


API_ERROR_429 = genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED", "status": "RESOURCE_EXHAUSTED"}})
API_ERROR_429_RETRY_37S = genai_errors.APIError(
    429,
    {
        "error": {
            "code": 429,
            "message": "Resource exhausted. Please retry in 37.5s.",
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "37s",
                }
            ],
        }
    },
)
API_ERROR_400 = genai_errors.APIError(400, {"error": {"message": "API key not valid", "status": "INVALID_ARGUMENT"}})
API_ERROR_429_DAILY_19H = genai_errors.APIError(
    429,
    {
        "error": {
            "code": 429,
            "message": (
                "Resource exhausted. Quota exceeded for metric: embedding requests per day. "
                "Please retry in 19h21m."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "70649s",
                }
            ],
        }
    },
)
API_ERROR_429_DAILY_NO_DELAY = genai_errors.APIError(
    429,
    {
        "error": {
            "code": 429,
            "message": "Resource exhausted: embedding requests per day quota exceeded",
            "status": "RESOURCE_EXHAUSTED",
        }
    },
)


def make_embedder(fake_client, timeline=None, **kwargs):
    timeline = timeline or FakeTimeline()
    params = {
        "api_key": "test-key",
        "model": "gemini-embedding-001",
        "dimension": 3,
        "client": fake_client,
        "base_delay": 0,
        "retry_delay_margin": 0,
    }
    texts_per_minute = kwargs.pop("texts_per_minute", 100)
    rate_limiter = kwargs.pop("rate_limiter", None)
    if rate_limiter is None:
        rate_limiter = RateLimiter(
            texts_per_minute, clock=timeline.clock, sleep=timeline.sleep
        )
    params["rate_limiter"] = rate_limiter
    params["texts_per_minute"] = texts_per_minute
    params.update(kwargs)
    embedder = GeminiEmbedder(**params)
    embedder.timeline = timeline
    return embedder


def test_requires_api_key_without_client():
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbedder(api_key="", model="m", dimension=3)


def test_embed_documents_uses_document_task_and_dimension():
    models = FakeModels()
    embedder = make_embedder(FakeClient(models))

    vectors = embedder.embed_documents(["chunk one", "chunk two"])

    assert vectors == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    call = models.calls[0]
    assert call["model"] == "gemini-embedding-001"
    assert call["contents"] == ["chunk one", "chunk two"]
    assert call["config"].task_type == TASK_DOCUMENT
    assert call["config"].output_dimensionality == 3


def test_embed_query_uses_query_task_and_strips_text():
    models = FakeModels()
    embedder = make_embedder(FakeClient(models))

    vector = embedder.embed_query("  What is the refund policy?  ")

    assert vector == [0.1, 0.2, 0.3]
    assert models.calls[0]["contents"] == ["What is the refund policy?"]
    assert models.calls[0]["config"].task_type == TASK_QUERY


def test_batches_are_split():
    models = FakeModels()
    embedder = make_embedder(FakeClient(models), batch_size=2)

    vectors = embedder.embed_documents(["a", "b", "c", "d", "e"])

    assert len(vectors) == 5
    assert [len(call["contents"]) for call in models.calls] == [2, 2, 1]


def test_empty_input_returns_empty_list_without_api_call():
    models = FakeModels()
    embedder = make_embedder(FakeClient(models))

    assert embedder.embed_documents([]) == []
    assert models.calls == []


@pytest.mark.parametrize("bad_text", ["", "   ", None, 123])
def test_rejects_empty_or_non_string_input(bad_text):
    embedder = make_embedder(FakeClient(FakeModels()))

    with pytest.raises(ValueError):
        embedder.embed_documents(["ok", bad_text])


def test_rejects_empty_question():
    embedder = make_embedder(FakeClient(FakeModels()))

    with pytest.raises(ValueError):
        embedder.embed_query("   ")


def test_rejects_wrong_dimension_from_api():
    models = FakeModels(responses=[[[0.1, 0.2]]])
    embedder = make_embedder(FakeClient(models))

    with pytest.raises(EmbeddingError, match="expected 3"):
        embedder.embed_documents(["text"])


def test_rejects_mismatched_embedding_count():
    models = FakeModels(responses=[[[0.1, 0.2, 0.3]]])
    embedder = make_embedder(FakeClient(models))

    with pytest.raises(EmbeddingError, match="1 embeddings for 2 inputs"):
        embedder.embed_documents(["one", "two"])


def test_retries_on_rate_limit_then_succeeds():
    models = FakeModels(error=API_ERROR_429)
    embedder = make_embedder(FakeClient(models), max_retries=2)

    with pytest.raises(EmbeddingError, match="rate limit"):
        embedder.embed_documents(["text"])
    assert len(models.calls) == 3


def test_does_not_retry_on_bad_request():
    models = FakeModels(error=API_ERROR_400)
    embedder = make_embedder(FakeClient(models), max_retries=3)

    with pytest.raises(EmbeddingError, match="API key not valid"):
        embedder.embed_documents(["text"])
    assert len(models.calls) == 1


# ----- RetryInfo parsing ---------------------------------------------------


def test_parse_retry_delay_reads_retry_info_from_api_error():
    assert parse_retry_delay(API_ERROR_429_RETRY_37S) == 37.0


def test_parse_retry_delay_reads_retry_after_header_and_text():
    header_error = SimpleNamespace(
        response=SimpleNamespace(headers={"Retry-After": "12"}),
        message="rate limited",
    )
    assert parse_retry_delay(header_error) == 12.0
    text_error = RuntimeError("RESOURCE_EXHAUSTED retryDelay: '2.5s'")
    assert parse_retry_delay(text_error) == 2.5
    assert parse_retry_delay(RuntimeError("no delay here")) is None


def test_parse_retry_delay_handles_json_body_and_milliseconds():
    error = SimpleNamespace(
        response_json=json.dumps(
            {"error": {"details": [{"retryDelay": "500ms"}]}}
        )
    )
    assert parse_retry_delay(error) == 0.5


def test_parse_retry_delay_reads_hours_from_error_text():
    error = RuntimeError("RESOURCE_EXHAUSTED Please retry in 19h21m.")
    assert parse_retry_delay(error) == 19 * 3600.0


# ----- Retry delay behavior ------------------------------------------------


def test_waits_for_retry_delay_before_next_attempt():
    timeline = FakeTimeline()
    models = FakeModels(errors=[API_ERROR_429_RETRY_37S, None])
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        max_retries=2,
        retry_delay_margin=0.25,
    )

    vectors = embedder.embed_documents(["text"])

    assert vectors == [[0.1, 0.2, 0.3]]
    assert len(models.calls) == 2
    # The retry did not happen before the duration Gemini asked for.
    assert timeline.sleeps == [37.25]
    assert timeline.now == pytest.approx(37.25)


def test_daily_quota_long_retry_delay_fails_immediately_without_sleeping():
    timeline = FakeTimeline()
    models = FakeModels(error=API_ERROR_429_DAILY_19H)
    embedder = make_embedder(FakeClient(models), timeline=timeline, max_retries=5)

    with pytest.raises(EmbeddingError) as info:
        embedder.embed_documents(["text"])

    message = str(info.value)
    assert len(models.calls) == 1
    assert timeline.sleeps == []
    assert timeline.now == 0.0
    assert "19.6 hours" in message
    assert "quota" in message.lower()
    assert "rate limit or service is busy" not in message


def test_daily_quota_query_embedding_fails_immediately_without_sleeping():
    timeline = FakeTimeline()
    models = FakeModels(error=API_ERROR_429_DAILY_19H)
    embedder = make_embedder(FakeClient(models), timeline=timeline, max_retries=5)

    with pytest.raises(EmbeddingError) as info:
        embedder.embed_query("What is the refund policy?")

    assert len(models.calls) == 1
    assert timeline.sleeps == []
    assert "19.6 hours" in str(info.value)


def test_daily_quota_without_retry_delay_fails_without_retry():
    timeline = FakeTimeline()
    models = FakeModels(error=API_ERROR_429_DAILY_NO_DELAY)
    embedder = make_embedder(FakeClient(models), timeline=timeline, max_retries=3)

    with pytest.raises(EmbeddingError, match="daily quota is exhausted"):
        embedder.embed_documents(["text"])

    assert len(models.calls) == 1
    assert timeline.sleeps == []


def test_retry_wait_over_the_limit_fails_immediately():
    timeline = FakeTimeline()
    models = FakeModels(error=API_ERROR_429_RETRY_37S)
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        max_retries=2,
        max_retry_wait_seconds=10,
    )

    with pytest.raises(EmbeddingError, match="37"):
        embedder.embed_documents(["text"])

    assert len(models.calls) == 1
    assert timeline.sleeps == []


def test_uses_exponential_backoff_when_no_retry_delay_is_given():
    timeline = FakeTimeline()
    models = FakeModels(errors=[API_ERROR_429, None])
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        max_retries=2,
        base_delay=1.5,
        texts_per_minute=600,
    )

    embedder.embed_documents(["text"])

    assert timeline.sleeps == [pytest.approx(1.5)]


def test_retry_delay_not_shortened_by_rate_limit_interval():
    timeline = FakeTimeline()
    models = FakeModels(errors=[API_ERROR_429_RETRY_37S, None])
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        max_retries=2,
        retry_delay_margin=0,
    )

    embedder.embed_documents(["text"])

    # Only the 37s wait happened; the 1s rate-limit slot had already passed.
    assert timeline.sleeps == [37.0]
    assert timeline.now == pytest.approx(37.0)


# ----- Rate limiting -------------------------------------------------------


def test_rate_limiter_counts_texts_in_sliding_window():
    timeline = FakeTimeline()
    limiter = RateLimiter(4, clock=timeline.clock, sleep=timeline.sleep)

    # The first two batches fit in the same minute.
    assert limiter.acquire(3) == 0.0
    assert limiter.acquire(1) == 0.0
    # The next text must wait for the first batch to leave the 60s window.
    assert limiter.acquire(1) == pytest.approx(60.0)
    assert timeline.now == pytest.approx(60.0)


def test_rate_limiter_accepts_batch_sized_to_quota_and_rejects_larger():
    timeline = FakeTimeline()
    limiter = RateLimiter(100, clock=timeline.clock, sleep=timeline.sleep)

    assert limiter.acquire(100) == 0.0
    assert limiter.acquire(100) == pytest.approx(60.0)
    with pytest.raises(ValueError, match="Cannot send 101 texts"):
        limiter.acquire(101)
    with pytest.raises(ValueError, match="greater than 0"):
        limiter.acquire(0)


def test_default_batch_size_adapts_to_low_texts_per_minute():
    timeline = FakeTimeline()
    models = FakeModels()
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        texts_per_minute=7,
    )

    assert embedder.batch_size == 7
    embedder.embed_documents([f"text {i}" for i in range(10)])

    assert [len(call["contents"]) for call in models.calls] == [7, 3]
    assert all(len(call["contents"]) <= 7 for call in models.calls)


def test_five_batches_of_50_texts_never_exceed_text_quota():
    timeline = FakeTimeline()
    models = FakeModels()
    original = models.embed_content
    sent_at: list[tuple[float, int]] = []

    def recording(**kwargs):
        sent_at.append((timeline.now, len(kwargs["contents"])))
        return original(**kwargs)

    models.embed_content = recording
    embedder = make_embedder(
        FakeClient(models),
        timeline=timeline,
        batch_size=50,
        texts_per_minute=100,
    )

    vectors = embedder.embed_documents([f"text {i}" for i in range(250)])

    assert len(vectors) == 250
    assert len(sent_at) == 5
    # No 60-second window holds more than the quota of 100 texts.
    for start, _ in sent_at:
        in_window = sum(
            count for when, count in sent_at if start <= when < start + 60.0
        )
        assert in_window <= 100
    # Two batches go at t=0, two at t=60s, and the last at t=120s.
    assert [when for when, _ in sent_at] == [0.0, 0.0, 60.0, 60.0, 120.0]


def test_rate_limiter_is_safe_for_concurrent_callers():
    lock = threading.Lock()
    state = {"now": 0.0}
    sleeps: list[float] = []

    def clock() -> float:
        with lock:
            return state["now"]

    def sleep(seconds: float) -> None:
        target = clock() + seconds
        with lock:
            sleeps.append(seconds)
            if target > state["now"]:
                state["now"] = target

    limiter = RateLimiter(2, clock=clock, sleep=sleep)
    barrier = threading.Barrier(8)

    def worker(_: int) -> float:
        barrier.wait(timeout=5)
        limiter.acquire(1)
        return clock()

    with ThreadPoolExecutor(max_workers=8) as pool:
        admitted_at = list(pool.map(worker, range(8)))

    # At most two texts are admitted in any 60-second window.
    assert len(admitted_at) == 8
    for start in admitted_at:
        in_window = sum(1 for when in admitted_at if start <= when < start + 60.0)
        assert in_window <= 2
    assert admitted_at.count(0.0) == 2
    assert max(admitted_at) >= 60.0
    assert sleeps
    assert all(value > 0.0 for value in sleeps)


def test_rate_limiter_rejects_non_positive_rate():
    with pytest.raises(ValueError, match="greater than 0"):
        RateLimiter(0)


def test_embedder_rejects_invalid_rate_and_retry_settings():
    client = FakeClient(FakeModels())
    with pytest.raises(ValueError, match="texts_per_minute"):
        GeminiEmbedder(api_key="k", dimension=3, client=client, texts_per_minute=0)
    with pytest.raises(ValueError, match="batch_size"):
        GeminiEmbedder(
            api_key="k", dimension=3, client=client, batch_size=50, texts_per_minute=10
        )
    with pytest.raises(ValueError, match="retry_delay_margin"):
        GeminiEmbedder(api_key="k", dimension=3, client=client, retry_delay_margin=-1)
    with pytest.raises(ValueError, match="max_retry_wait_seconds"):
        GeminiEmbedder(
            api_key="k", dimension=3, client=client, max_retry_wait_seconds=-1
        )
    with pytest.raises(ValueError, match="max_retries"):
        GeminiEmbedder(api_key="k", dimension=3, client=client, max_retries=-1)
