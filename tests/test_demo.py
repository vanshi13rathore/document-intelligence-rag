"""Tests for the authored public demo document and safe demo seeding."""

from __future__ import annotations

from dataclasses import replace

from app.config import (
    DEMO_DOCUMENT_FILENAME,
    DEMO_NAMESPACE,
    load_settings,
)
from app.demo import DEMO_PAGES, build_demo_pdf
from app.demo_seed import seed_demo
from app.ingestion.pdf_loader import load_pdf
from app.models import IndexedDocument, IngestResult
from app.services.rag_pipeline import RagPipeline


def demo_settings():
    return replace(
        load_settings(env_file=None),
        app_mode="demo",
        pinecone_namespace=DEMO_NAMESPACE,
    )


class FakeSeedPipeline:
    def __init__(self, documents=()):
        self.documents = list(documents)
        self.ingest_calls = []
        self.ensure_calls = []

    def ensure_index(self, create=False):
        self.ensure_calls.append(create)
        return False

    def list_documents(self):
        return list(self.documents)

    def ingest_pdf(self, data, filename):
        self.ingest_calls.append((filename, len(data)))
        self.documents = [
            IndexedDocument(
                doc_id="d" * 64,
                filename=filename,
                chunk_count=3,
                pages=[1, 2, 3],
            )
        ]
        return IngestResult(
            doc_id="d" * 64,
            filename=filename,
            page_count=3,
            chunk_count=3,
            replaced_existing=False,
        )


def test_demo_pdf_is_authored_three_page_handbook():
    data = build_demo_pdf()
    loaded = load_pdf(data, DEMO_DOCUMENT_FILENAME)

    assert loaded.page_count == len(DEMO_PAGES) == 3
    text = "\n".join(page.text for page in loaded.pages)
    assert "fictional sample document" in text
    assert "42 Harbor Street" in text
    assert "0.25 dollars" in text
    assert "NorthstarGuest" in text
    assert all(len(page.text) > 500 for page in loaded.pages)


def test_demo_seeder_refuses_local_mode_and_unexpected_documents():
    local = load_settings(env_file=None)
    local_pipeline = FakeSeedPipeline()
    assert seed_demo(local, pipeline=local_pipeline) == 2
    assert local_pipeline.ingest_calls == []

    foreign = IndexedDocument(
        doc_id="x" * 64,
        filename="resume.pdf",
        chunk_count=1,
        pages=[1],
    )
    pipeline = FakeSeedPipeline([foreign])
    assert seed_demo(demo_settings(), pipeline=pipeline) == 1
    assert pipeline.ingest_calls == []
    assert pipeline.documents == [foreign]


def test_demo_seeder_adds_only_the_handbook_and_is_idempotent(capsys):
    pipeline = FakeSeedPipeline()
    assert seed_demo(demo_settings(), pipeline=pipeline) == 0

    assert len(pipeline.ingest_calls) == 1
    assert pipeline.ingest_calls[0][0] == DEMO_DOCUMENT_FILENAME
    assert pipeline.ingest_calls[0][1] == len(build_demo_pdf())
    assert [doc.filename for doc in pipeline.documents] == [DEMO_DOCUMENT_FILENAME]
    assert "Prepared demo namespace 'public-demo'" in capsys.readouterr().out

    assert seed_demo(demo_settings(), pipeline=pipeline) == 0
    assert len(pipeline.ingest_calls) == 1
    assert "already ready" in capsys.readouterr().out

    assert seed_demo(demo_settings(), replace=True, pipeline=pipeline) == 0
    assert len(pipeline.ingest_calls) == 2


def test_demo_seeder_keeps_approved_copied_documents_without_reembedding(capsys):
    approved = [
        IndexedDocument("o" * 64, "os.pdf", 1000, [3, 331]),
        IndexedDocument("s" * 64, "sample.pdf", 226, [1, 112]),
        IndexedDocument("d" * 64, DEMO_DOCUMENT_FILENAME, 3, [1, 2, 3]),
    ]
    pipeline = FakeSeedPipeline(approved)
    assert seed_demo(demo_settings(), pipeline=pipeline) == 0
    assert pipeline.ingest_calls == []
    assert [doc.filename for doc in pipeline.documents] == [
        "os.pdf",
        "sample.pdf",
        DEMO_DOCUMENT_FILENAME,
    ]
    assert "already ready" in capsys.readouterr().out


def test_demo_pipeline_blocks_writes_without_seed_permission():
    settings = demo_settings()

    class FakeStore:
        def ensure_ready(self, create=False):
            self.ensure_create = create
            return False

        def delete_document(self, doc_id):
            raise AssertionError("demo pipeline must block deletion")

    store = FakeStore()
    pipeline = RagPipeline(settings, None, store, None, None)

    pipeline.ensure_index(create=False)
    assert store.ensure_create is False
    for action in (
        lambda: pipeline.ensure_index(create=True),
        lambda: pipeline.ingest_pdf(b"%PDF-1.4", "demo.pdf"),
        lambda: pipeline.delete_document("d" * 64),
    ):
        try:
            action()
            raise AssertionError("demo write was not blocked")
        except PermissionError as exc:
            assert "public demo mode" in str(exc)


def test_demo_pipeline_allows_explicit_seed_writes():
    class FakeStore:
        def delete_document(self, doc_id):
            self.deleted = doc_id
            return 1

    store = FakeStore()
    pipeline = RagPipeline(
        demo_settings(), None, store, None, None, allow_demo_writes=True
    )

    assert pipeline.delete_document("d" * 64) == 1
    assert store.deleted == "d" * 64
