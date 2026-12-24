"""Tests for the full RAG pipeline with fake external services."""

from __future__ import annotations

from dataclasses import replace

import pytest

from app.config import load_settings
from app.embeddings.embedder import EmbeddingError
from app.generation.answer_generator import AnswerGenerationError, NO_ANSWER_TEXT
from app.models import (
    Answer,
    ChatTurn,
    IndexedDocument,
    RetrievedChunk,
    SourceReference,
)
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

    def document_filename(self, doc_id, chunk_ids=None):
        ids = (
            [chunk_id for chunk_id in chunk_ids if chunk_id in self.stored]
            if chunk_ids is not None
            else [key for key, meta in self.stored.items() if meta["doc_id"] == doc_id]
        )
        if not ids:
            return None
        return self.stored[sorted(ids)[0]].get("filename")

    def document_filenames(self, doc_id, chunk_ids=None):
        ids = (
            [chunk_id for chunk_id in chunk_ids if chunk_id in self.stored]
            if chunk_ids is not None
            else [key for key, meta in self.stored.items() if meta["doc_id"] == doc_id]
        )
        return {
            self.stored[chunk_id]["filename"]
            for chunk_id in ids
            if self.stored[chunk_id].get("filename")
        }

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

    def query(self, vector, top_k, min_score=None, doc_id=None):
        self.queries.append(
            {
                "vector": vector,
                "top_k": top_k,
                "min_score": min_score,
                "doc_id": doc_id,
            }
        )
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
            if doc_id is None or meta["doc_id"] == doc_id
        ]
        return results[:top_k]

    def list_documents(self):
        groups = {}
        for key, meta in self.stored.items():
            groups.setdefault(meta["doc_id"], []).append(meta)
        return [
            IndexedDocument(
                doc_id=doc_id,
                filename=metas[0]["filename"],
                chunk_count=len(metas),
                pages=sorted({meta["page"] for meta in metas}),
            )
            for doc_id, metas in sorted(groups.items())
        ]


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


def make_pipeline(
    store=None,
    embedder=None,
    generator=None,
    *,
    verify_attempts=6,
    verify_base_delay=1.0,
    verify_max_delay=8.0,
    sleep_fn=None,
    **settings_overrides,
):
    settings_values = {
        "chunk_size": 200,
        "chunk_overlap": 40,
        "top_k": 3,
        "min_similarity_score": 0.4,
        "history_max_turns": 4,
        "max_file_size_mb": 1,
    }
    settings_values.update(settings_overrides)
    settings = replace(load_settings(env_file=None), **settings_values)
    store = store or FakeStore()
    embedder = embedder or FakeEmbedder()
    generator = generator or FakeGenerator()
    retriever = Retriever(embedder, store, top_k=settings.top_k, min_score=settings.min_similarity_score)
    pipeline = RagPipeline(
        settings,
        embedder,
        store,
        retriever,
        generator,
        verify_attempts=verify_attempts,
        verify_base_delay=verify_base_delay,
        verify_max_delay=verify_max_delay,
        sleep_fn=sleep_fn or (lambda seconds: None),
    )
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
        match=(
            r"Indexing failed.*pinecone down.*1 of 2 chunks are stored; 1 chunks failed.*"
            r"Index this file again"
        ),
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
        match=(
            r"Could not create embeddings.*1 of 3 chunks are stored; 2 chunks failed.*"
            r"Index this file again"
        ),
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
        match=r"Indexing failed.*pinecone timeout.*1 of 3 chunks are stored; 2 chunks failed",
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
    sleeps = []
    pipeline, _, _, _ = make_pipeline(store=store, sleep_fn=sleeps.append)
    data = make_pdf_bytes(["First page text.", "Second page text."])

    with pytest.raises(
        IngestError,
        match=(
            r"missing 1 of 2 chunks.*after 6 verification attempts.*"
            r"1 of 2 chunks are stored and verified; 1 chunks failed verification"
        ),
    ) as info:
        pipeline.ingest_pdf(data, "doc.pdf")
    assert "Upload the same file again" not in str(info.value)
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_delayed_pinecone_visibility_succeeds_after_bounded_retries():
    class DelayedVisibilityStore(FakeStore):
        def __init__(self, hidden_checks=2):
            super().__init__()
            self.hidden_checks = hidden_checks
            self.verification_checks = 0

        def list_chunk_ids(self, doc_id):
            ids = super().list_chunk_ids(doc_id)
            if self.upsert_calls:
                self.verification_checks += 1
                if self.verification_checks <= self.hidden_checks:
                    return set()
            return ids

    store = DelayedVisibilityStore(hidden_checks=2)
    sleeps = []
    pipeline, _, embedder, _ = make_pipeline(store=store, sleep_fn=sleeps.append)
    data = make_pdf_bytes(["First page text.", "Second page text."])

    result = pipeline.ingest_pdf(data, "doc.pdf")

    assert result.chunk_count == 2
    assert result.reused_chunks == 0
    assert len(store.stored) == 2
    # One upsert only: retries check visibility and never duplicate vectors.
    assert store.upsert_calls == 1
    assert store.verification_checks == 3
    assert sleeps == [1.0, 2.0]
    assert len(embedder.document_calls) == 1


def test_verification_stays_failed_after_bounded_retries_without_retrying_upload():
    class PermanentMissingStore(FakeStore):
        def list_chunk_ids(self, doc_id):
            ids = super().list_chunk_ids(doc_id)
            if self.upsert_calls:
                return {i for i in ids if not i.endswith("c0001")}
            return ids

    sleeps = []
    events = []
    pipeline, store, _, _ = make_pipeline(
        store=PermanentMissingStore(),
        verify_attempts=3,
        sleep_fn=sleeps.append,
    )
    data = make_pdf_bytes(["First page text.", "Second page text."])

    with pytest.raises(
        IngestError,
        match=r"missing 1 of 2 chunks.*after 3 verification attempts.*1 chunks failed verification",
    ):
        pipeline.ingest_pdf(
            data,
            "doc.pdf",
            on_progress=lambda stage, fraction, detail="": events.append(
                (stage, fraction, detail)
            ),
        )

    assert store.upsert_calls == 1
    assert sleeps == [1.0, 2.0]
    assert all(fraction < 1.0 for _, fraction, _ in events)


def test_verification_listing_errors_are_retried_then_reported():
    class BrokenVerificationStore(FakeStore):
        def list_chunk_ids(self, doc_id):
            if self.upsert_calls:
                raise VectorStoreError("list unavailable")
            return super().list_chunk_ids(doc_id)

    sleeps = []
    pipeline, _, _, _ = make_pipeline(
        store=BrokenVerificationStore(),
        verify_attempts=2,
        sleep_fn=sleeps.append,
    )
    data = make_pdf_bytes(["First page text.", "Second page text."])

    with pytest.raises(
        IngestError,
        match=(
            r"Could not verify stored chunks.*after 2 verification attempts.*list unavailable.*"
            r"0 of 2 chunks are stored and verified; 2 chunks failed verification"
        ),
    ):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert sleeps == [1.0]


def test_partial_upsert_response_reports_counts_and_resume_reuses_stored():
    embedder = FakeEmbedder(batch_size=2)
    pipeline, store, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text."])
    original_upsert = store.upsert_chunks

    def partial_upsert(chunks, embeddings):
        store.upsert_calls += 1
        chunk_list = list(chunks)
        for chunk in chunk_list[:1]:
            store.stored[chunk.chunk_id] = {
                "doc_id": chunk.doc_id,
                "filename": chunk.filename,
                "page": chunk.page,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
            }
        raise VectorStoreError(
            "Pinecone stored 1 of 2 chunks (1 failed). First error: timeout",
            stored_count=1,
            failed_count=1,
        )

    store.upsert_chunks = partial_upsert
    with pytest.raises(
        IngestError,
        match=r"Indexing failed.*stored 1 of 2 chunks.*1 of 2 chunks are stored; 1 chunks failed",
    ):
        pipeline.ingest_pdf(data, "doc.pdf")
    assert len(store.stored) == 1

    store.upsert_chunks = original_upsert
    result = pipeline.ingest_pdf(data, "doc.pdf")

    assert result.chunk_count == 2
    assert result.reused_chunks == 1
    assert len(store.stored) == 2
    assert store.upsert_calls == 2


def test_ingest_reports_all_progress_stages_with_monotonic_fractions():
    embedder = FakeEmbedder(batch_size=1)
    pipeline, _, _, _ = make_pipeline(embedder=embedder)
    data = make_pdf_bytes(["First page text.", "Second page text."])
    events = []

    pipeline.ingest_pdf(
        data,
        "doc.pdf",
        on_progress=lambda stage, fraction, detail="": events.append((stage, fraction)),
    )

    stages = [stage for stage, _ in events]
    fractions = [fraction for _, fraction in events]
    assert stages[:2] == ["Extracting", "Chunking"]
    assert "Embedding" in stages
    assert "Storing in Pinecone" in stages
    assert stages[-1] == "Verifying"
    assert all(0.0 <= fraction <= 1.0 for fraction in fractions)
    assert all(a <= b for a, b in zip(fractions, fractions[1:]))
    assert fractions[-1] < 1.0


def test_updated_content_with_same_filename_removes_old_version():
    pipeline, store, _, _ = make_pipeline()
    old_data = make_pdf_bytes(["Refunds are available within 10 days."])
    new_data = make_pdf_bytes(["Refunds are available within 30 days."])
    old = pipeline.ingest_pdf(old_data, "handbook.pdf")
    unrelated = pipeline.ingest_pdf(make_pdf_bytes(["Shipping takes 3 days."]), "notes.pdf")

    new = pipeline.ingest_pdf(new_data, "handbook.pdf")

    assert new.doc_id != old.doc_id
    assert new.replaced_existing is True
    assert store.deleted == [old.doc_id]
    assert pipeline.store.document_chunk_count(old.doc_id) == 0
    docs = pipeline.list_documents()
    assert sorted((d.filename, d.doc_id) for d in docs) == [
        ("handbook.pdf", new.doc_id),
        ("notes.pdf", unrelated.doc_id),
    ]


def test_failed_update_keeps_old_version_and_does_not_delete_it():
    pipeline, store, embedder, _ = make_pipeline()
    old_data = make_pdf_bytes(["Refunds are available within 10 days."])
    new_data = make_pdf_bytes(["Refunds are available within 30 days."])
    old = pipeline.ingest_pdf(old_data, "handbook.pdf")
    embedder.error = EmbeddingError("rate limit")

    with pytest.raises(IngestError, match="Could not create embeddings"):
        pipeline.ingest_pdf(new_data, "handbook.pdf")

    assert store.deleted == []
    assert pipeline.store.document_chunk_count(old.doc_id) == old.chunk_count


def test_renamed_identical_pdf_updates_filename_without_duplicates():
    pipeline, store, embedder, _ = make_pipeline()
    data = make_pdf_bytes(["Refunds are available within 30 days."])
    first = pipeline.ingest_pdf(data, "handbook.pdf")

    second = pipeline.ingest_pdf(data, "renamed.pdf")

    assert second.doc_id == first.doc_id
    assert second.replaced_existing is True
    assert second.reused_chunks == 0
    assert len(store.stored) == second.chunk_count
    assert all(meta["filename"] == "renamed.pdf" for meta in store.stored.values())
    assert store.deleted == []
    assert len(embedder.document_calls) == 2
    docs = pipeline.list_documents()
    assert [(d.filename, d.doc_id) for d in docs] == [("renamed.pdf", second.doc_id)]


def test_interrupted_rename_retry_updates_all_remaining_chunk_filenames():
    # Two chunks on two pages so a partial upsert can leave one chunk with the
    # old filename and one with the new filename.
    pipeline, store, embedder, _ = make_pipeline()
    data = make_pdf_bytes(["First page text.", "Second page text."])
    first = pipeline.ingest_pdf(data, "handbook.pdf")
    store.upsert_errors = {store.upsert_calls + 1: 1}

    with pytest.raises(IngestError, match="stored 1 of 2 chunks"):
        pipeline.ingest_pdf(data, "renamed.pdf")
    stored_names = {meta["filename"] for meta in store.stored.values()}
    assert stored_names == {"renamed.pdf", "handbook.pdf"}

    second = pipeline.ingest_pdf(data, "renamed.pdf")

    assert second.doc_id == first.doc_id
    assert second.replaced_existing is True
    assert second.reused_chunks == 0
    assert {meta["filename"] for meta in store.stored.values()} == {"renamed.pdf"}
    docs = pipeline.list_documents()
    assert [(d.filename, d.doc_id) for d in docs] == [("renamed.pdf", second.doc_id)]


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


def test_ask_with_doc_id_uses_only_selected_document_chunks_and_sources():
    pipeline, store, _, generator = make_pipeline(top_k=5)
    alpha = pipeline.ingest_pdf(
        make_pdf_bytes(["Alpha policy: refunds take 30 days."]), "alpha.pdf"
    )
    beta = pipeline.ingest_pdf(
        make_pdf_bytes(["Beta policy: refunds take 2 days."]), "beta.pdf"
    )

    answer = pipeline.ask("What is the refund policy?", doc_id=alpha.doc_id)

    assert store.queries[-1]["doc_id"] == alpha.doc_id
    assert {chunk.doc_id for chunk in generator.calls[-1]["chunks"]} == {alpha.doc_id}
    assert [chunk.filename for chunk in generator.calls[-1]["chunks"]] == ["alpha.pdf"]
    assert answer.sources == [SourceReference(filename="alpha.pdf", page=1)]
    assert beta.doc_id not in {chunk.doc_id for chunk in generator.calls[-1]["chunks"]}

    unscoped = pipeline.ask("What is the refund policy?")
    assert store.queries[-1]["doc_id"] is None
    assert {chunk.doc_id for chunk in generator.calls[-1]["chunks"]} == {
        alpha.doc_id,
        beta.doc_id,
    }
    assert unscoped.sources


def test_stream_answer_yields_before_generation_finishes():
    events = []

    class StepGenerator(FakeGenerator):
        def stream(self, question, chunks, history=()):
            def iterator():
                events.append("first")
                yield "Part one. "
                events.append("second")
                yield "Part two."
                events.append("done")
                return Answer(
                    text="Part one. Part two.",
                    sources=[SourceReference(filename="handbook.pdf", page=1)],
                    used_context=True,
                )

            return iterator()

    pipeline, _, _, _ = make_pipeline(generator=StepGenerator())
    pipeline.ingest_pdf(
        make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf"
    )

    stream = pipeline.stream_answer("What is the refund policy?")
    iterator = iter(stream)
    assert stream.answer is None
    assert next(iterator) == "Part one. "
    assert events == ["first"]
    assert stream.answer is None
    assert next(iterator) == "Part two."
    assert events == ["first", "second"]
    with pytest.raises(StopIteration):
        next(iterator)
    assert events == ["first", "second", "done"]
    assert stream.answer.text == "Part one. Part two."


def test_stream_answer_with_doc_id_uses_only_selected_document():
    generator = FakeStreamingGenerator()
    pipeline, store, _, _ = make_pipeline(generator=generator, top_k=5)
    alpha = pipeline.ingest_pdf(
        make_pdf_bytes(["Alpha policy: refunds take 30 days."]), "alpha.pdf"
    )
    pipeline.ingest_pdf(
        make_pdf_bytes(["Beta policy: refunds take 2 days."]), "beta.pdf"
    )

    stream = pipeline.stream_answer("What is the refund policy?", doc_id=alpha.doc_id)
    list(stream)

    assert store.queries[-1]["doc_id"] == alpha.doc_id
    assert [chunk.filename for chunk in generator.calls[-1]["chunks"]] == ["alpha.pdf"]
    assert stream.answer.sources == [SourceReference(filename="alpha.pdf", page=1)]


def test_refusal_answers_do_not_show_sources_in_ask_or_stream():
    refusal = "I could not find this in the uploaded documents. The excerpts cover another topic."

    class RefusingGenerator(FakeGenerator):
        def generate(self, question, chunks, history=()):
            self.calls.append(
                {"question": question, "chunks": list(chunks), "history": list(history)}
            )
            return Answer(
                text=refusal,
                sources=[SourceReference(filename="handbook.pdf", page=1)],
                used_context=False,
            )

        def stream(self, question, chunks, history=()):
            self.calls.append(
                {"question": question, "chunks": list(chunks), "history": list(history)}
            )

            def iterator():
                yield refusal
                return Answer(
                    text=refusal,
                    sources=[SourceReference(filename="handbook.pdf", page=1)],
                    used_context=False,
                )

            return iterator()

    pipeline, _, _, _ = make_pipeline(generator=RefusingGenerator())
    pipeline.ingest_pdf(
        make_pdf_bytes(["Refunds are available within 30 days."]), "handbook.pdf"
    )

    answer = pipeline.ask("What is the refund policy?")
    assert answer.text == refusal
    assert answer.sources == []
    assert answer.used_context is False

    stream = pipeline.stream_answer("What is the refund policy?")
    pieces = list(stream)
    assert pieces == [refusal]
    assert stream.answer.text == refusal
    assert stream.answer.sources == []
    assert stream.answer.used_context is False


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


def test_from_settings_uses_batch_size_within_configured_rate(monkeypatch, tmp_path):
    from app.services import rag_pipeline

    captured = {}

    class CapturingEmbedder:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            self.batch_size = kwargs["batch_size"]
            self.model = kwargs["model"]
            self.dimension = kwargs["dimension"]

        def embed_query(self, text):
            return [0.1, 0.2, 0.3]

        def embed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

    class FakePineconeStore:
        def __init__(self, **kwargs):
            pass

    class FakeAnswerGenerator:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(rag_pipeline, "GeminiEmbedder", CapturingEmbedder)
    monkeypatch.setattr(rag_pipeline, "PineconeStore", FakePineconeStore)
    monkeypatch.setattr(rag_pipeline, "AnswerGenerator", FakeAnswerGenerator)
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="dummy-key",
        pinecone_api_key="dummy-key",
        gemini_embed_texts_per_minute=12,
        embedding_cache_path=str(tmp_path / "cache.sqlite3"),
    )

    pipeline = RagPipeline.from_settings(settings)

    assert captured["texts_per_minute"] == 12
    assert captured["batch_size"] == 12
    assert pipeline.embedder.batch_size <= 12


def test_ingest_batches_never_exceed_configured_text_rate():
    embedder = FakeEmbedder(batch_size=50)
    pipeline, store, embedder, _ = make_pipeline(
        embedder=embedder,
        gemini_embed_texts_per_minute=2,
        chunk_size=20,
        chunk_overlap=0,
    )
    data = make_pdf_bytes(
        [
            "Refunds are available within 30 days for every order. Shipping takes three days after dispatch.",
            "Returns need a receipt within fourteen days of delivery. Contact support for help.",
        ]
    )

    result = pipeline.ingest_pdf(data, "handbook.pdf")

    assert result.chunk_count > 2
    assert len(embedder.document_calls) > 1
    assert all(len(call) <= 2 for call in embedder.document_calls)
    assert sum(len(call) for call in embedder.document_calls) == result.chunk_count
