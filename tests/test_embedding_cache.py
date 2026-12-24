"""Tests for the persistent SQLite query embedding cache (mocked Gemini)."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

import app.services.rag_pipeline as rag_pipeline
from app.config import load_settings
from app.embeddings.embedder import EmbeddingError
from app.embeddings.embedding_cache import (
    CachedQueryEmbedder,
    QueryEmbeddingCache,
    normalize_question,
)
from app.models import Answer
from app.services.rag_pipeline import RagPipeline

MODEL = "gemini-embedding-001"
DIMENSION = 3


class CountingEmbedder:
    """Fake Gemini embedder that counts API calls."""

    def __init__(self, dimension=DIMENSION, error=None, vector=None):
        self.dimension = dimension
        self.error = error
        self.vector = vector
        self.calls: list[str] = []
        self.lock = threading.Lock()

    def embed_query(self, text):
        with self.lock:
            self.calls.append(text)
        if self.error is not None:
            raise self.error
        if self.vector is not None:
            return self.vector
        return [0.1, 0.2, 0.3, 0.4][: self.dimension]


def make_cached(
    tmp_path,
    embedder=None,
    model=MODEL,
    dimension=DIMENSION,
    name="cache.sqlite3",
    timeout_seconds=5.0,
):
    cache = QueryEmbeddingCache(
        str(tmp_path / name), timeout_seconds=timeout_seconds
    )
    embedder = embedder or CountingEmbedder(dimension=dimension)
    wrapper = CachedQueryEmbedder(
        embedder, cache, model=model, dimension=dimension
    )
    return wrapper, embedder, cache


def row_count(path) -> int:
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute("SELECT COUNT(*) FROM query_embeddings").fetchone()[0]
    finally:
        conn.close()


# ----- Behavior: hits, misses, persistence, isolation ---------------------


def test_first_query_calls_gemini_once_and_second_query_uses_cache(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)

    first = wrapper.embed_query("What is the refund policy?")
    second = wrapper.embed_query("What is the refund policy?")

    assert embedder.calls == ["What is the refund policy?"]
    assert first == second == [0.1, 0.2, 0.3]
    assert row_count(tmp_path / "cache.sqlite3") == 1


def test_cache_survives_reopening_the_database(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)
    vector = wrapper.embed_query("What is the refund policy?")

    reopened_cache = QueryEmbeddingCache(str(tmp_path / "cache.sqlite3"))
    reopened_embedder = CountingEmbedder()
    reopened = CachedQueryEmbedder(
        reopened_embedder, reopened_cache, model=MODEL, dimension=DIMENSION
    )

    assert reopened.embed_query("What is the refund policy?") == vector
    assert reopened_embedder.calls == []
    assert embedder.calls == ["What is the refund policy?"]


def test_different_questions_create_separate_cache_entries(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)

    wrapper.embed_query("What is the refund policy?")
    wrapper.embed_query("What is the shipping time?")

    assert len(embedder.calls) == 2
    assert row_count(tmp_path / "cache.sqlite3") == 2

    wrapper.embed_query("What is the refund policy?")
    wrapper.embed_query("What is the shipping time?")
    assert len(embedder.calls) == 2


def test_model_change_does_not_reuse_cached_embedding(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path, model="model-a")
    wrapper.embed_query("What is the refund policy?")

    other_embedder = CountingEmbedder()
    other, _, _ = make_cached(tmp_path, embedder=other_embedder, model="model-b")
    other.embed_query("What is the refund policy?")

    assert len(embedder.calls) == 1
    assert other_embedder.calls == ["What is the refund policy?"]
    assert row_count(tmp_path / "cache.sqlite3") == 2


def test_dimension_change_does_not_reuse_cached_embedding(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path, dimension=3)
    wrapper.embed_query("What is the refund policy?")

    other_embedder = CountingEmbedder(dimension=4)
    other, _, _ = make_cached(tmp_path, embedder=other_embedder, dimension=4)
    vector = other.embed_query("What is the refund policy?")

    assert len(embedder.calls) == 1
    assert other_embedder.calls == ["What is the refund policy?"]
    assert len(vector) == 4
    assert row_count(tmp_path / "cache.sqlite3") == 2


def test_cache_key_includes_model_dimension_task_and_preserves_case():
    base = QueryEmbeddingCache.build_key("What?", model=MODEL, dimension=3)
    assert base == QueryEmbeddingCache.build_key("What?", model=MODEL, dimension=3)
    assert base != QueryEmbeddingCache.build_key("What?", model="other", dimension=3)
    assert base != QueryEmbeddingCache.build_key("What?", model=MODEL, dimension=4)
    assert base != QueryEmbeddingCache.build_key(
        "What?", model=MODEL, dimension=3, task_type="RETRIEVAL_DOCUMENT"
    )
    assert base != QueryEmbeddingCache.build_key("what?", model=MODEL, dimension=3)


# ----- Normalization (no casefold) ----------------------------------------


def test_normalization_uses_nfkc_and_whitespace_but_keeps_case():
    assert normalize_question("  What\u00a0 is\n the   Policy? ") == "What is the Policy?"
    fullwidth = "\uff37\uff48\uff41\uff54\uff1f"
    assert unicodedata.normalize("NFKC", fullwidth) == "What?"
    assert normalize_question(fullwidth) == "What?"
    assert normalize_question("what?") == "what?"
    assert normalize_question("What?") != normalize_question("what?")


def test_normalized_whitespace_hits_cache_but_case_change_does_not(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)

    wrapper.embed_query("  What is\u00a0the policy?  ")
    wrapper.embed_query("What is the policy?")

    # The cache key is normalized. The embedder gets the same trimmed text
    # that GeminiEmbedder.embed_query would normally receive.
    assert embedder.calls == ["What is\u00a0the policy?"]

    wrapper.embed_query("what is the policy?")
    assert embedder.calls == ["What is\u00a0the policy?", "what is the policy?"]
    assert row_count(tmp_path / "cache.sqlite3") == 2


def test_normalization_rejects_empty_questions(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)
    for value in ("", "   ", "\u00a0"):
        with pytest.raises(ValueError, match="empty question"):
            wrapper.embed_query(value)
    assert embedder.calls == []


# ----- Cached vector validation -------------------------------------------


def test_stored_dimension_mismatch_is_rejected_and_replaced(tmp_path):
    wrapper, embedder, cache = make_cached(tmp_path)
    key = cache.build_key("What is the refund policy?", model=MODEL, dimension=DIMENSION)
    conn = sqlite3.connect(str(tmp_path / "cache.sqlite3"))
    conn.execute(
        "INSERT INTO query_embeddings (cache_key, model, dimension, vector_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (key, MODEL, 2, "[0.1, 0.2]", "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    assert cache.get(key, model=MODEL, dimension=DIMENSION) is None

    vector = wrapper.embed_query("What is the refund policy?")
    assert embedder.calls == ["What is the refund policy?"]
    assert vector == [0.1, 0.2, 0.3]
    stored = cache.get(key, model=MODEL, dimension=DIMENSION)
    assert stored == [0.1, 0.2, 0.3]


def test_stored_model_mismatch_is_rejected(tmp_path):
    _, _, cache = make_cached(tmp_path)
    key = cache.build_key("What is the refund policy?", model=MODEL, dimension=DIMENSION)
    assert cache.put(key, [0.1, 0.2, 0.3], model="other-model", dimension=DIMENSION) is True

    assert cache.get(key, model=MODEL, dimension=DIMENSION) is None


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        "[]",
        "[0.1, 0.2]",
        "[0.1, 0.2, 0.3, 0.4]",
        "[0.1, 0.2, 0.3, 0.4]",
        '[0.1, "bad", 0.3]',
        "[0.1, true, 0.3]",
        "[0.1, NaN, 0.3]",
        "[0.1, Infinity, 0.3]",
    ],
)
def test_invalid_stored_vectors_are_rejected_and_rebuilt(tmp_path, raw):
    wrapper, embedder, cache = make_cached(tmp_path)
    key = cache.build_key("What is the refund policy?", model=MODEL, dimension=DIMENSION)
    conn = sqlite3.connect(str(tmp_path / "cache.sqlite3"))
    conn.execute(
        "INSERT INTO query_embeddings (cache_key, model, dimension, vector_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (key, MODEL, DIMENSION, raw, "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    assert cache.get(key, model=MODEL, dimension=DIMENSION) is None
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 1
    assert cache.get(key, model=MODEL, dimension=DIMENSION) == [0.1, 0.2, 0.3]


def test_invalid_gemini_vector_is_not_cached(tmp_path):
    bad_vectors = [
        [0.1, 0.2],
        [0.1, float("nan"), 0.3],
        [0.1, "bad", 0.3],
        "not a vector",
    ]
    for bad in bad_vectors:
        wrapper, embedder, cache = make_cached(
            tmp_path, embedder=CountingEmbedder(vector=bad)
        )
        with pytest.raises(EmbeddingError, match="invalid size or value"):
            wrapper.embed_query("What is the refund policy?")
        assert len(embedder.calls) == 1
        key = cache.build_key(
            "What is the refund policy?", model=MODEL, dimension=DIMENSION
        )
        assert cache.get(key, model=MODEL, dimension=DIMENSION) is None


# ----- Failed API calls ----------------------------------------------------


def test_failed_gemini_call_is_not_cached_and_can_succeed_later(tmp_path):
    embedder = CountingEmbedder(error=EmbeddingError("Gemini down"))
    wrapper, embedder, cache = make_cached(tmp_path, embedder=embedder)

    with pytest.raises(EmbeddingError, match="Gemini down"):
        wrapper.embed_query("What is the refund policy?")

    assert len(embedder.calls) == 1
    assert row_count(tmp_path / "cache.sqlite3") == 0
    key = cache.build_key("What is the refund policy?", model=MODEL, dimension=DIMENSION)
    assert cache.get(key, model=MODEL, dimension=DIMENSION) is None

    embedder.error = None
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 2
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 2


# ----- Corrupted or inaccessible databases ---------------------------------


def test_corrupted_database_is_preserved_and_cache_falls_back_safely(tmp_path):
    path = tmp_path / "cache.sqlite3"
    original = f"not a sqlite database {UNIQUE_MARKER}".encode("utf-8")
    path.write_bytes(original)

    cache = QueryEmbeddingCache(str(path))
    assert cache.disabled is True

    embedder = CountingEmbedder()
    wrapper = CachedQueryEmbedder(embedder, cache, model=MODEL, dimension=DIMENSION)

    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    # Uncached fallback works, and the original file was not modified.
    assert len(embedder.calls) == 2
    assert path.read_bytes() == original
    assert sorted(item.name for item in tmp_path.iterdir()) == ["cache.sqlite3"]


UNIQUE_MARKER = "keep-this-byte-pattern-12345"


def test_unreadable_cache_path_falls_back_without_changes(tmp_path):
    directory = tmp_path / "cache.sqlite3"
    directory.mkdir()

    cache = QueryEmbeddingCache(str(directory))
    embedder = CountingEmbedder()
    wrapper = CachedQueryEmbedder(embedder, cache, model=MODEL, dimension=DIMENSION)

    assert cache.disabled is True
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 1
    assert directory.is_dir()
    assert list(directory.iterdir()) == []


def test_corrupted_row_does_not_break_uncached_queries(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)
    key = wrapper.cache.build_key(
        "What is the refund policy?", model=MODEL, dimension=DIMENSION
    )
    conn = sqlite3.connect(str(tmp_path / "cache.sqlite3"))
    conn.execute(
        "INSERT INTO query_embeddings (cache_key, model, dimension, vector_json, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (key, MODEL, DIMENSION, "corrupted", "2026-01-01T00:00:00+00:00"),
    )
    conn.commit()
    conn.close()

    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 1
    assert wrapper.embed_query("What is the refund policy?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 1


# ----- Temporary database locks -------------------------------------------


def test_temporary_database_lock_does_not_disable_cache(tmp_path):
    wrapper, embedder, cache = make_cached(tmp_path, timeout_seconds=0.05)
    first = wrapper.embed_query("What is the refund policy?")
    assert first == [0.1, 0.2, 0.3]

    locker = sqlite3.connect(str(tmp_path / "cache.sqlite3"))
    locker.execute("BEGIN EXCLUSIVE")
    try:
        # The locked read and write fall back to Gemini without disabling.
        during_lock = wrapper.embed_query("What is the shipping time?")
    finally:
        locker.rollback()
        locker.close()

    assert during_lock == [0.1, 0.2, 0.3]
    assert cache.disabled is False
    assert len(embedder.calls) == 2

    # Once the lock is gone, the next query is cached and reused.
    after_lock = wrapper.embed_query("What is the shipping time?")
    assert after_lock == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 3
    assert wrapper.embed_query("What is the shipping time?") == [0.1, 0.2, 0.3]
    assert len(embedder.calls) == 3


def test_temporary_lock_during_setup_recovers_later(tmp_path):
    path = tmp_path / "cache.sqlite3"
    setup_cache = QueryEmbeddingCache(str(path), timeout_seconds=0.05)
    key = setup_cache.build_key(
        "What is the refund policy?", model=MODEL, dimension=DIMENSION
    )
    setup_cache.put(key, [0.1, 0.2, 0.3], model=MODEL, dimension=DIMENSION)

    locker = sqlite3.connect(str(path))
    locker.execute("BEGIN EXCLUSIVE")
    try:
        locked_cache = QueryEmbeddingCache(str(path), timeout_seconds=0.05)
        assert locked_cache.disabled is False
        assert locked_cache.get(key, model=MODEL, dimension=DIMENSION) is None
    finally:
        locker.rollback()
        locker.close()

    assert locked_cache.disabled is False
    assert locked_cache.get(key, model=MODEL, dimension=DIMENSION) == [0.1, 0.2, 0.3]
    new_key = locked_cache.build_key(
        "New question?", model=MODEL, dimension=DIMENSION
    )
    assert locked_cache.put(
        new_key, [0.4, 0.5, 0.6], model=MODEL, dimension=DIMENSION
    ) is True


# ----- Concurrency ---------------------------------------------------------


def test_concurrent_identical_queries_call_gemini_once_per_process(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)
    original = embedder.embed_query
    start_gate = threading.Barrier(6)

    def slow_embed(text):
        time.sleep(0.1)
        return original(text)

    embedder.embed_query = slow_embed

    def ask_at_start(_):
        start_gate.wait(timeout=5)
        return wrapper.embed_query("What is the refund policy?")

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(ask_at_start, range(6)))

    assert results == [[0.1, 0.2, 0.3]] * 6
    assert len(embedder.calls) == 1
    assert row_count(tmp_path / "cache.sqlite3") == 1


def test_different_question_keys_do_not_block_each_other(tmp_path):
    wrapper, embedder, _ = make_cached(tmp_path)
    original = embedder.embed_query
    both_inside_api = threading.Barrier(2)

    def embed_with_barrier(text):
        # A single global lock would stop the second call here and time out.
        both_inside_api.wait(timeout=3)
        return original(text)

    embedder.embed_query = embed_with_barrier

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(wrapper.embed_query, "First question?")
        second = pool.submit(wrapper.embed_query, "Second question?")
        assert first.result(timeout=5) == [0.1, 0.2, 0.3]
        assert second.result(timeout=5) == [0.1, 0.2, 0.3]

    assert sorted(embedder.calls) == ["First question?", "Second question?"]
    assert row_count(tmp_path / "cache.sqlite3") == 2


# ----- Logging and config --------------------------------------------------


def test_question_text_is_not_logged(tmp_path, caplog):
    wrapper, _, _ = make_cached(tmp_path)
    question = "Secret project question with unique wording 98765?"

    with caplog.at_level(logging.INFO, logger="app.embeddings.embedding_cache"):
        wrapper.embed_query(question)
        wrapper.embed_query(question)

    messages = [record.getMessage() for record in caplog.records]
    assert any("cache miss" in message for message in messages)
    assert any("cache hit" in message for message in messages)
    assert all(question not in message for message in messages)


def test_config_reads_cache_path_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv("EMBEDDING_CACHE_PATH", raising=False)
    assert load_settings(env_file=None).embedding_cache_path == "data/embedding_cache.sqlite3"

    custom = str(tmp_path / "custom cache.sqlite3")
    monkeypatch.setenv("EMBEDDING_CACHE_PATH", custom)
    assert load_settings(env_file=None).embedding_cache_path == custom


# ----- Pipeline wiring -----------------------------------------------------


class FakePipelineStore:
    def __init__(self, **kwargs):
        self.queries = []

    def query(self, vector, top_k, min_score=None):
        self.queries.append(vector)
        return []


class FakePipelineGenerator:
    def __init__(self, **kwargs):
        pass

    def generate(self, question, chunks, history=()):
        return Answer(text="Answer.", sources=[], used_context=False)


class FakePipelineEmbedder:
    instances: list["FakePipelineEmbedder"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.query_calls = []
        self.document_calls = []
        FakePipelineEmbedder.instances.append(self)

    def embed_query(self, text):
        self.query_calls.append(text)
        return [0.1, 0.2, 0.3]

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]


def test_pipeline_caches_questions_and_leaves_document_embeddings_uncached(
    monkeypatch, tmp_path
):
    FakePipelineEmbedder.instances.clear()
    monkeypatch.setattr(rag_pipeline, "GeminiEmbedder", FakePipelineEmbedder)
    monkeypatch.setattr(rag_pipeline, "PineconeStore", FakePipelineStore)
    monkeypatch.setattr(rag_pipeline, "AnswerGenerator", FakePipelineGenerator)
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="dummy-key",
        pinecone_api_key="dummy-key",
        embedding_model=MODEL,
        embedding_dimension=DIMENSION,
        embedding_cache_path=str(tmp_path / "cache.sqlite3"),
    )

    pipeline = RagPipeline.from_settings(settings)

    assert isinstance(pipeline.embedder, FakePipelineEmbedder)
    assert isinstance(pipeline.retriever.embedder, CachedQueryEmbedder)
    pipeline.ask("What is the refund policy?")
    pipeline.ask("What is the refund policy?")
    assert pipeline.embedder.query_calls == ["What is the refund policy?"]
    assert pipeline.embedder.document_calls == []
    assert row_count(tmp_path / "cache.sqlite3") == 1
