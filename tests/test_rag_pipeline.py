"""Tests for the full RAG pipeline with fake external services."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.config import load_settings
from app.embeddings.embedder import EmbeddingError
from app.generation.answer_generator import AnswerGenerationError, NO_ANSWER_TEXT
from app.models import Answer, ChatTurn, RetrievedChunk, SourceReference
from app.retrieval.retriever import Retriever
from app.services.rag_pipeline import IngestError, RagPipeline
from app.vector_store.pinecone_store import VectorStoreError
from tests.helpers import make_pdf_bytes


class FakeEmbedder:
    def __init__(self, error=None, batch_size=50, fail_on_call=None):
        self.error = error
        self.batch_size = batch_size
        self.fail_on_call = fail_on_call
        self.document_calls = []
        self.query_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(list(texts))
        if self.fail_on_call is not None and len(self.document_calls) == self.fail_on_call:
            raise self.error or EmbeddingError("rate limit")
        if self.error:
            raise self.error
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        self.query_calls.append(text)
        if self.error:
            raise self.error
        return [0.4, 0.5, 0.6]


class FakeStore:
    def __init__(self, error_on_upsert=None):
        self.stored: dict[str, dict] = {}
        self.upsert_error = error_on_upsert
        self.upsert_errors: dict[int, object] = {}
        self.upsert_calls = 0
        self.deleted = []
        self.deleted_ids = []
        self.queries = []
        self.created = []

    def describe_index(self):
        return {"name": "test-index"}

    def ensure_ready(self, create=False):
        if create:
            self.created.append(True)
        return bool(create)

    def list_chunk_ids(self, doc_id):
        return {key for key, meta in self.stored.items() if meta["doc_id"] == doc_id}

    def document_chunk_count(self, doc_id):
        return len(self.list_chunk_ids(doc_id))

    def delete_chunk_ids(self, chunk_ids):
        removed = 0
        for chunk_id in chunk_ids:
            if chunk_id in self.stored:
                del self.stored[chunk_id]
                removed += 1
        self.deleted_ids.append(list(chunk_ids))
        return removed

    def delete_document(self, doc_id):
        keys = [k for k, v in self.stored.items() if v["doc_id"] == doc_id]
        for key in keys:
            del self.stored[key]
        self.deleted.append(doc_id)
        return len(keys)

    def upsert_chunks(self, chunks, embeddings):
        self.upsert_calls += 1
        if self.upsert_error:
            raise self.upsert_error
        special = self.upsert_errors.pop(self.upsert_calls, None)
        if isinstance(special, Exception):
            raise special
        chunks = list(chunks)
        embeddings = list(embeddings)
        if isinstance(special, int):
            chunks = chunks[:special]
            embeddings = embeddings[:special]
        for chunk, _ in zip(chunks, embeddings):
            self.stored[chunk.chunk_id] = {
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
        return len(chunks)

    def query(self, vector, top_k, min_score=None):
        self.queries.append({"vector": vector, "top_k": top_k, "min_score": min_score})
        results = [
            RetrievedChunk(
                chunk_id=key,
                doc_id=meta["doc_id"],
                filename=meta["filename"],
                page=meta["page"],
                chunk_index=meta["chunk_index"],
                text=meta["text"],
                score=0.8,
            )
            for key, meta in self.stored.items()
        ]
        return results[:top_k]

    def list_documents(self):
        return []


class FakeGenerator:
    def __init__(self):
        self.calls = []

    def generate(self, question, chunks, history=()):
        self.calls.append({"question": question, "chunks": list(chunks), "history": list(history)})
        sources = [SourceReference(filename=c.filename, page=c.page) for c in chunks]
        return Answer(text="Answer from documents.", sources=sources, used_context=bool(chunks))


class FakeStreamingGenerator(FakeGenerator):
    def __init__(self, pieces=("Part one. ", "Part two."), error=None):
        super().__init__()
        self.pieces = list(pieces)
        self.error = error
        self.stream_calls = 0

    def stream(self, question, chunks, history=()):
        self.calls.append({"question": question, "chunks": list(chunks), "history": list(history)})
        self.stream_calls += 1

        def iterator():
            if self.error is not None:
                raise self.error
            for piece in self.pieces:
                yield piece
            text = "".join(self.pieces) or (NO_ANSWER_TEXT if not chunks else "")
            return Answer(
                text=text,
                sources=[SourceReference(filename="model-must-not-set.pdf", page=99)],
                used_context=bool(chunks),
            )

        return iterator()


def make_pipeline(store=None, embedder=None, generator=None):
    settings = replace(
        load_settings(env_file=None),
        chunk_size=200,
        chunk_overlap=40,
        top_k=3,
        min_similarity_score=0.4,
        history_max_turns=4,
        max_file_size_mb=1,
    )
    store = store or FakeStore()
    embedder = embedder or FakeEmbedder()
    generator = generator or FakeGenerator()
    retriever = Retriever(embedder, store, top_k=settings.top_k, min_score=settings.min_similarity_score)
    pipeline = RagPipeline(settings, embedder, store, retriever, generator)
    return pipeline, store, embedder, generator


def test_ingest_pdf_stores_chunks_with_metadata():
    pipeline, store, embedder, _ = make_pipeline()
    data = make_pdf_bytes(["Refunds are available within 30 days.", "Shipping takes three days."])

    result = pipeline.ingest_pdf(data, "handbook.pdf")

    assert result.filename == "handbook.pdf"
    assert result.page_count == 2
    assert result.chunk_count == 2
    assert result.replaced_existing is False
    assert result.reused_chunks == 0
    assert len(store.stored) == 2
    metas = sorted(store.stored.values(), key=lambda m: m["chunk_index"])
    assert [m["page"] for m in metas] == [1, 2]
    assert all(m["filename"] == "handbook.pdf" and m["doc_id"] == result.doc_id for m in metas)
    assert "Refunds are available" in metas[0]["text"]
    # Embedding input matches the chunk text exactly.
    assert embedder.document_calls == [[m["text"] for m in metas]]
    assert store.deleted == []


def test_reuploading_same_file_reuses_chunks_without_duplicate_work():
    pipeline, store, embedder, _ = make_pipeline()
    data = make_pdf_bytes(["Refunds are available within 30 days."])

    first = pipeline.ingest_pdf(data, "handbook.pdf")
    second = pipeline.ingest_pdf(data, "handbook.pdf")

    assert first.doc_id == second.doc_id
    assert second.replaced_existing is True
    assert second.reused_chunks == second.chunk_count
    assert store.deleted == []
    assert len(store.stored) == second.chunk_count
    # No second embedding call and no second upsert call.
    assert len(embedder.document_calls) == 1
    assert store.upsert_calls == 1


def test_oversized_file_is_rejected_before_parsing():
    pipeline, store, _, _ = make_pipeline()
    big = b"%PDF-1.7\n" + b"x" * (1024 * 1024 + 10)

    with pytest.raises(IngestError, match="limit is 1 MB"):
        pipeline.ingest_pdf(big, "big.pdf")
    assert store.stored == {}


def test_invalid_pdf_raises_ingest_error_and_stores_nothing():
    pipeline, store, _, _ = make_pipeline()

    with pytest.raises(IngestError, match="not a valid PDF"):
        pipeline.ingest_pdf(b"not a pdf", "bad.pdf")
    assert store.stored == {}


def test_scanned_pdf_raises_ingest_error():
    pipeline, store, _, _ = make_pipeline()

    with pytest.raises(IngestError, match="no extractable text"):
        pipeline.ingest_pdf(make_pdf_bytes(["", ""]), "scan.pdf")
    assert store.stored == {}


def test_embedding_failure_keeps_stored_chunks_and_reports_progress():
    pipeline, store, embedder, _ = make_pipeline()
    data = make_pdf_bytes(["Some indexable text.", "More indexable text."])
    pipeline.ingest_pdf(data, "doc.pdf")
    # Simulate one missing chunk from an earlier partial run.
    removed_key = sorted(store.stored)[0]
    stored_before = dict(store.stored)
    del store.stored[removed_key]
    embedder.error = EmbeddingError("rate limit")

    with pytest.raises(IngestError, match=r"Could not create embeddings.*1 of 2 chunks are stored"):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert store.deleted == []
    assert store.stored == {k: v for k, v in stored_before.items() if k != removed_key}


def test_vector_store_failure_is_not_hidden_and_reports_progress():
    embedder = FakeEmbedder(batch_size=1)
    pipeline, store, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text."])
    store.upsert_errors = {2: VectorStoreError("pinecone down")}

    with pytest.raises(
        IngestError,
        match=r"Indexing failed.*pinecone down.*1 of 2 chunks are stored.*Upload the same file again",
    ):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert len(store.stored) == 1


def test_partial_embedding_failure_resumes_without_reembedding_stored_batches():
    embedder = FakeEmbedder(batch_size=1)
    pipeline, store, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text.", "Third page text."])
    embedder.fail_on_call = 2

    with pytest.raises(
        IngestError,
        match=r"Could not create embeddings.*1 of 3 chunks are stored.*Upload the same file again",
    ):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert len(store.stored) == 1
    first_text = next(iter(store.stored.values()))["text"]
    assert len(embedder.document_calls) == 2

    embedder.fail_on_call = None
    result = pipeline.ingest_pdf(data, "doc.pdf")

    assert result.chunk_count == 3
    assert result.reused_chunks == 1
    assert result.replaced_existing is True
    assert len(store.stored) == 3
    # The already-stored chunk was not embedded again. The failed call was
    # for the second chunk only, so it is the only text sent twice.
    embedded_texts = [text for call in embedder.document_calls for text in call]
    assert embedded_texts.count(first_text) == 1
    assert embedded_texts.count("Second page text.") == 2
    assert embedded_texts.count("Third page text.") == 1
    assert store.deleted == []


def test_partial_upsert_failure_resumes_without_reembedding_or_reupserting():
    embedder = FakeEmbedder(batch_size=1)
    pipeline, store, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text.", "Third page text."])
    store.upsert_errors = {2: VectorStoreError("pinecone timeout")}

    with pytest.raises(
        IngestError,
        match=r"Indexing failed.*pinecone timeout.*1 of 3 chunks are stored",
    ):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert len(store.stored) == 1
    assert len(embedder.document_calls) == 2
    upserts_after_failure = store.upsert_calls

    result = pipeline.ingest_pdf(data, "doc.pdf")

    assert result.reused_chunks == 1
    assert len(store.stored) == 3
    # Stored chunk 1 was not embedded again. The failed-upsert chunk 2 was
    # embedded again because it was never stored, plus new chunk 3.
    embedded_texts = [text for call in embedder.document_calls for text in call]
    assert embedded_texts.count("First page text.") == 1
    assert embedded_texts.count("Second page text.") == 2
    assert embedded_texts.count("Third page text.") == 1
    assert store.upsert_calls == upserts_after_failure + 2


def test_short_upsert_count_is_reported_and_retry_completes():
    embedder = FakeEmbedder(batch_size=2)
    pipeline, store, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text."])
    store.upsert_errors = {1: 1}  # Pinecone reports only 1 of 2 stored.

    with pytest.raises(IngestError, match=r"stored 1 of 2 chunks in a batch.*1 of 2 chunks are stored"):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert len(store.stored) == 1

    result = pipeline.ingest_pdf(data, "doc.pdf")

    assert result.chunk_count == 2
    assert result.reused_chunks == 1
    assert len(store.stored) == 2


def test_final_verification_fails_when_a_chunk_is_missing():
    class LossyStore(FakeStore):
        def list_chunk_ids(self, doc_id):
            ids = super().list_chunk_ids(doc_id)
            if self.upsert_calls:
                return {i for i in ids if not i.endswith("c0001")}
            return ids

    store = LossyStore()
    pipeline, _, _, _ = make_pipeline(store=store)
    data = make_pdf_bytes(["First page text.", "Second page text."])

    with pytest.raises(IngestError, match=r"missing 1 of 2 chunks.*1 of 2 chunks are stored"):
        pipeline.ingest_pdf(data, "doc.pdf")


def test_stale_chunks_are_removed_after_new_chunks_are_stored():
    pipeline, store, _, _ = make_pipeline()
    data = make_pdf_bytes(["First page text."])
    result = pipeline.ingest_pdf(data, "doc.pdf")
    prefix = result.doc_id[:16]
    stale_id = f"{prefix}-p0001-c0099"
    store.stored[stale_id] = {
        "doc_id": result.doc_id,
        "filename": "doc.pdf",
        "page": 1,
        "chunk_index": 99,
        "text": "old chunk",
    }

    second = pipeline.ingest_pdf(data, "doc.pdf")

    assert second.reused_chunks == second.chunk_count
    assert store.deleted_ids == [[stale_id]]
    assert stale_id not in store.stored
    assert len(store.stored) == second.chunk_count


def test_dashboard_operations_make_no_embedding_or_generation_calls():
    pipeline, store, embedder, generator = make_pipeline()
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")
    document_calls_after_ingest = len(embedder.document_calls)

    pipeline.index_status()
    pipeline.ensure_index(create=False)
    pipeline.list_documents()
    pipeline.list_documents()

    assert document_calls_after_ingest == 1
    assert len(embedder.document_calls) == document_calls_after_ingest
    assert embedder.query_calls == []
    assert generator.calls == []


def test_each_streamed_question_triggers_one_query_embedding_only():
    generator = FakeStreamingGenerator()
    pipeline, store, embedder, _ = make_pipeline(generator=generator)
    data = make_pdf_bytes(["Refunds are available within 30 days."])
    pipeline.ingest_pdf(data, "handbook.pdf")
    assert embedder.query_calls == []
    assert len(embedder.document_calls) == 1

    list(pipeline.stream_answer("First question?"))
    list(pipeline.stream_answer("Second question?"))

    assert embedder.query_calls == ["First question?", "Second question?"]
    assert len(embedder.document_calls) == 1
    assert store.upsert_calls == 1


def test_ask_retrieves_with_settings_and_passes_history_to_generator():
    pipeline, store, _, generator = make_pipeline()
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")
    history = [ChatTurn(question="Earlier question?", answer="Earlier answer.")]

    answer = pipeline.ask("What is the refund policy?", history)

    assert answer.text == "Answer from documents."
    assert answer.sources == [SourceReference(filename="handbook.pdf", page=1)]
    assert store.queries[0]["top_k"] == 3
    # The retriever filters by min_score itself so it can log each decision.
    assert store.queries[0]["min_score"] is None
    assert generator.calls[0]["question"] == "What is the refund policy?"
    assert generator.calls[0]["history"] == history


def test_ask_with_no_documents_uses_generator_not_found_path():
    pipeline, store, _, generator = make_pipeline()
    generator.generate = lambda question, chunks, history=(): Answer(
        text="I could not find this in the uploaded documents.", sources=[], used_context=False
    )

    answer = pipeline.ask("Anything?")

    assert answer.used_context is False
    assert answer.sources == []
    assert store.queries[0]["vector"] == [0.4, 0.5, 0.6]


def test_ask_ignores_model_generated_sources_and_uses_retrieved_chunks():
    class CitingGenerator(FakeGenerator):
        def generate(self, question, chunks, history=()):
            self.calls.append({"question": question, "chunks": list(chunks), "history": list(history)})
            return Answer(
                text="Answer [sample.pdf, page 3].",
                sources=[
                    SourceReference(filename="sample.pdf", page=3),
                    SourceReference(filename="handbook.pdf", page=1),
                ],
                used_context=True,
            )

    pipeline, _, _, generator = make_pipeline(generator=CitingGenerator())
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")

    answer = pipeline.ask("What is the refund policy?")

    assert answer.sources == [SourceReference(filename="handbook.pdf", page=1)]
    assert all(src.filename != "sample.pdf" for src in answer.sources)


def test_ask_passes_only_chunks_above_threshold_to_generator():
    pipeline, store, _, generator = make_pipeline()
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")
    key = next(iter(store.stored))
    store.stored[key]["text"] = "Low relevance text."

    original_query = store.query

    def low_score_query(vector, top_k, min_score=None):
        results = original_query(vector, top_k, min_score)
        return [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                filename=c.filename,
                page=c.page,
                chunk_index=c.chunk_index,
                text=c.text,
                score=0.1,
            )
            for c in results
        ]

    store.query = low_score_query

    answer = pipeline.ask("What is the refund policy?")

    assert generator.calls[0]["chunks"] == []
    assert answer.sources == []
    assert answer.used_context is False


def test_ask_rejects_empty_question():
    pipeline, store, _, _ = make_pipeline()

    with pytest.raises(ValueError, match="Please enter a question"):
        pipeline.ask("   ")
    assert store.queries == []


def test_stream_answer_uses_retrieval_settings_and_rebuilds_sources_from_chunks():
    generator = FakeStreamingGenerator()
    pipeline, store, _, _ = make_pipeline(generator=generator)
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")
    history = [ChatTurn(question="Earlier question?", answer="Earlier answer.")]

    stream = pipeline.stream_answer("What is the refund policy?", history)
    assert stream.answer is None
    pieces = list(stream)

    assert pieces == ["Part one. ", "Part two."]
    assert stream.answer.text == "Part one. Part two."
    assert stream.answer.used_context is True
    assert stream.answer.sources == [SourceReference(filename="handbook.pdf", page=1)]
    assert store.queries[0]["top_k"] == 3
    assert store.queries[0]["min_score"] is None
    assert generator.calls[0]["question"] == "What is the refund policy?"
    assert generator.calls[0]["history"] == history
    assert len(generator.calls[0]["chunks"]) == 1


def test_stream_answer_with_no_chunks_passes_empty_context_and_no_sources():
    generator = FakeStreamingGenerator(pieces=[NO_ANSWER_TEXT])
    pipeline, store, _, _ = make_pipeline(generator=generator)

    stream = pipeline.stream_answer("Anything?")
    pieces = list(stream)

    assert pieces == [NO_ANSWER_TEXT]
    assert generator.calls[0]["chunks"] == []
    assert stream.answer.text == NO_ANSWER_TEXT
    assert stream.answer.sources == []
    assert stream.answer.used_context is False
    assert len(store.queries) == 1


def test_stream_answer_propagates_error_and_keeps_answer_none():
    generator = FakeStreamingGenerator(error=AnswerGenerationError("Gemini rate limit"))
    pipeline, _, _, _ = make_pipeline(generator=generator)
    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")

    stream = pipeline.stream_answer("What is the refund policy?")

    with pytest.raises(AnswerGenerationError, match="Gemini rate limit"):
        list(stream)
    assert stream.answer is None
    assert generator.stream_calls == 1


def test_stream_answer_rejects_empty_question_and_second_iteration():
    generator = FakeStreamingGenerator()
    pipeline, store, _, _ = make_pipeline(generator=generator)

    with pytest.raises(ValueError, match="Please enter a question"):
        pipeline.stream_answer("   ")
    assert store.queries == []

    pipeline.ingest_pdf(make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf")
    stream = pipeline.stream_answer("What is the refund policy?")
    list(stream)
    with pytest.raises(RuntimeError, match="already been read"):
        list(stream)


def test_ensure_index_passes_create_flag():
    pipeline, store, _, _ = make_pipeline()

    assert pipeline.ensure_index(create=True) is True
    assert pipeline.ensure_index(create=False) is False
    assert store.created == [True]


def test_from_settings_requires_keys():
    from app.config import ConfigError

    settings = load_settings(env_file=None)
    settings = replace(settings, gemini_api_key="", pinecone_api_key="")

    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        RagPipeline.from_settings(settings)
