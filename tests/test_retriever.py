"""Tests for the retriever."""

from __future__ import annotations

import logging

import pytest

from app.models import RetrievedChunk
from app.retrieval.retriever import Retriever


class FakeEmbedder:
    def __init__(self, vector=None, error=None):
        self.vector = vector or [0.1, 0.2, 0.3]
        self.error = error
        self.questions = []

    def embed_query(self, text):
        self.questions.append(text)
        if self.error:
            raise self.error
        return self.vector


class FakeStore:
    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.calls = []

    def query(self, vector, top_k, min_score=None, doc_id=None):
        self.calls.append(
            {"vector": vector, "top_k": top_k, "min_score": min_score, "doc_id": doc_id}
        )
        if self.error:
            raise self.error
        return self.results


def make_chunk(chunk_id: str, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="a" * 64,
        filename="handbook.pdf",
        page=2,
        chunk_index=1,
        text="Refunds are available within 30 days.",
        score=score,
    )


def test_retrieves_with_query_embedding_and_settings():
    chunk = make_chunk("c1")
    embedder = FakeEmbedder(vector=[0.5, 0.6, 0.7])
    store = FakeStore(results=[chunk])
    retriever = Retriever(embedder, store, top_k=4, min_score=0.4)

    results = retriever.retrieve("  What is the refund policy?  ")

    assert results == [chunk]
    assert embedder.questions == ["What is the refund policy?"]
    assert store.calls == [
        {"vector": [0.5, 0.6, 0.7], "top_k": 4, "min_score": None, "doc_id": None}
    ]


def test_retrieve_passes_document_scope_to_store():
    chunk = make_chunk("c1")
    store = FakeStore(results=[chunk])
    retriever = Retriever(FakeEmbedder(), store, top_k=4, min_score=0.4)

    results = retriever.retrieve("What is the refund policy?", doc_id="b" * 64)

    assert results == [chunk]
    assert store.calls[0]["doc_id"] == "b" * 64
    with pytest.raises(ValueError, match="doc_id must not be empty"):
        retriever.retrieve("question", doc_id="  ")


def test_empty_results_are_returned_as_empty_list():
    retriever = Retriever(FakeEmbedder(), FakeStore(results=[]), top_k=5, min_score=0.35)

    assert retriever.retrieve("Unknown topic") == []


def test_empty_question_raises_and_does_not_call_services():
    embedder = FakeEmbedder()
    store = FakeStore()
    retriever = Retriever(embedder, store)

    with pytest.raises(ValueError, match="must not be empty"):
        retriever.retrieve("   ")
    assert embedder.questions == []
    assert store.calls == []


def test_store_query_is_not_filtered_twice_in_retriever():
    chunks = [make_chunk("c1", 0.9), make_chunk("c2", 0.7)]
    retriever = Retriever(FakeEmbedder(), FakeStore(results=chunks))

    assert [c.chunk_id for c in retriever.retrieve("question")] == ["c1", "c2"]


def test_threshold_filtering_keeps_only_chunks_at_or_above_min_score():
    chunks = [
        make_chunk("high", 0.82),
        make_chunk("edge", 0.35),
        make_chunk("low", 0.34),
    ]
    retriever = Retriever(FakeEmbedder(), FakeStore(results=chunks), min_score=0.35)

    results = retriever.retrieve("question")

    assert [c.chunk_id for c in results] == ["high", "edge"]


def test_all_chunks_below_threshold_returns_empty_list():
    chunks = [make_chunk("c1", 0.2), make_chunk("c2", 0.1)]
    retriever = Retriever(FakeEmbedder(), FakeStore(results=chunks), min_score=0.35)

    assert retriever.retrieve("question") == []


def test_mixed_results_drop_irrelevant_chunks_and_log_decisions(caplog):
    chunks = [
        make_chunk("relevant", 0.8),
        make_chunk("irrelevant", 0.1),
        make_chunk("borderline", 0.4),
    ]
    retriever = Retriever(FakeEmbedder(), FakeStore(results=chunks), min_score=0.35)

    with caplog.at_level(logging.INFO, logger="app.retrieval.retriever"):
        results = retriever.retrieve("question")

    assert [c.chunk_id for c in results] == ["relevant", "borderline"]
    messages = [record.getMessage() for record in caplog.records]
    assert any("chunk_id=relevant" in m and "filename=handbook.pdf" in m and "page=2" in m and "score=0.8000" in m and "PASS" in m for m in messages)
    assert any("chunk_id=irrelevant" in m and "score=0.1000" in m and "FAIL" in m for m in messages)
    assert any("Retained 2 of 3 chunk(s) after threshold filtering (dropped=1)" in m for m in messages)
    # Document text must never be logged.
    assert all("Refunds are available within 30 days." not in m for m in messages)


def test_empty_retrieval_logs_zero_retained(caplog):
    retriever = Retriever(FakeEmbedder(), FakeStore(results=[]), min_score=0.35)

    with caplog.at_level(logging.INFO, logger="app.retrieval.retriever"):
        results = retriever.retrieve("question")

    assert results == []
    messages = [record.getMessage() for record in caplog.records]
    assert any("Retrieved 0 candidate chunk(s)" in m for m in messages)
    assert any("Retained 0 of 0 chunk(s) after threshold filtering (dropped=0)" in m for m in messages)


def test_embedding_errors_propagate():
    retriever = Retriever(FakeEmbedder(error=RuntimeError("embedding down")), FakeStore())

    with pytest.raises(RuntimeError, match="embedding down"):
        retriever.retrieve("question")


@pytest.mark.parametrize("top_k,min_score", [(0, 0.3), (-1, 0.3), (5, 1.5), (5, -0.1)])
def test_invalid_settings_raise(top_k, min_score):
    with pytest.raises(ValueError):
        Retriever(FakeEmbedder(), FakeStore(), top_k=top_k, min_score=min_score)
