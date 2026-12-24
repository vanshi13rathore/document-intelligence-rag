"""Tests for copying existing vectors into the public demo namespace."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import DEMO_NAMESPACE
from app.demo_copy import (
    APPROVED_DEMO_COPY_DOCS,
    DemoCopyError,
    copy_approved_documents,
)


class FakeIndex:
    def __init__(self, data):
        self.data = data
        self.upserts = []
        self.fetch_calls = []

    def list(self, prefix, namespace):
        vectors = self.data.get(namespace, {})
        ids = sorted(
            vector_id
            for vector_id, record in vectors.items()
            if vector_id.startswith(prefix)
        )
        return [SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in ids])]

    def fetch(self, ids, namespace):
        self.fetch_calls.append((namespace, list(ids)))
        vectors = self.data.get(namespace, {})
        return SimpleNamespace(
            vectors={
                vector_id: vectors[vector_id]
                for vector_id in ids
                if vector_id in vectors
            }
        )

    def upsert(self, vectors, namespace, batch_size=100, show_progress=False):
        self.upserts.append((namespace, list(vectors)))
        target = self.data.setdefault(namespace, {})
        for vector in vectors:
            target[vector["id"]] = SimpleNamespace(
                values=list(vector["values"]),
                metadata=dict(vector["metadata"]),
            )
        return SimpleNamespace(upserted_count=len(vectors))


def source_data():
    os_doc_id, os_name = APPROVED_DEMO_COPY_DOCS[0]
    sample_doc_id, sample_name = APPROVED_DEMO_COPY_DOCS[1]
    return {
        "documents": {
            f"{os_doc_id[:16]}-p0003-c0000": SimpleNamespace(
                values=[0.1, 0.2],
                metadata={
                    "doc_id": os_doc_id,
                    "filename": os_name,
                    "page": 3,
                    "chunk_index": 0,
                    "text": "Operating systems text.",
                },
            ),
            f"{sample_doc_id[:16]}-p0001-c0000": SimpleNamespace(
                values=[0.3, 0.4],
                metadata={
                    "doc_id": sample_doc_id,
                    "filename": sample_name,
                    "page": 1,
                    "chunk_index": 0,
                    "text": "Data structures text.",
                },
            ),
            "resume0000000000-p0001-c0000": SimpleNamespace(
                values=[0.9, 0.9],
                metadata={
                    "doc_id": "resume0000000000",
                    "filename": "resume.pdf",
                    "page": 1,
                    "chunk_index": 0,
                    "text": "Private text.",
                },
            ),
        },
        DEMO_NAMESPACE: {},
    }


def test_copy_preserves_ids_values_metadata_and_skips_resume():
    index = FakeIndex(source_data())
    counts = copy_approved_documents(index)

    assert counts == {"os.pdf": 1, "sample.pdf": 1}
    assert len(index.upserts) == 2
    assert all(namespace == DEMO_NAMESPACE for namespace, _ in index.upserts)
    copied = index.data[DEMO_NAMESPACE]
    os_doc_id, _ = APPROVED_DEMO_COPY_DOCS[0]
    sample_doc_id, _ = APPROVED_DEMO_COPY_DOCS[1]
    assert copied[f"{os_doc_id[:16]}-p0003-c0000"].values == [0.1, 0.2]
    assert copied[f"{os_doc_id[:16]}-p0003-c0000"].metadata["page"] == 3
    assert copied[f"{sample_doc_id[:16]}-p0001-c0000"].values == [0.3, 0.4]
    assert copied[f"{sample_doc_id[:16]}-p0001-c0000"].metadata["doc_id"] == sample_doc_id
    assert all("resume" not in key for key in copied)


def test_copy_rejects_unapproved_document_and_wrong_target_namespace():
    index = FakeIndex(source_data())
    with pytest.raises(DemoCopyError, match="not in the public demo allowlist"):
        copy_approved_documents(
            index,
            [("resume0000000000", "resume.pdf")],
        )
    with pytest.raises(DemoCopyError, match="Copy target must be"):
        copy_approved_documents(index, target_namespace="documents")
    assert index.upserts == []


def test_copy_rejects_handbook_overwrite_and_missing_source_vectors():
    index = FakeIndex(source_data())
    with pytest.raises(DemoCopyError, match="Refusing to overwrite"):
        copy_approved_documents(
            index,
            [("d" * 64, "public-demo-handbook.pdf")],
        )
    with pytest.raises(DemoCopyError, match="No vectors found"):
        copy_approved_documents(
            index,
            [("f" * 64, "os.pdf")],
        )
    assert index.upserts == []
