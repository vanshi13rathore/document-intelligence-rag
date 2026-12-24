"""Tests for the Pinecone store using a fake Pinecone client."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pinecone import DenseVectorField, IndexModel, IndexSchema, IndexStatus
from pinecone.errors import ApiError, NotFoundError

from app.models import Chunk
from app.vector_store.pinecone_store import (
    IndexConfigError,
    IndexNotFoundError,
    PineconeStore,
    VectorStoreError,
)


class FakeIndex:
    def __init__(self, index_id_map=None):
        self.upserts = []
        self.deletes = []
        self.queries = []
        self.stored = dict(index_id_map or {})  # id -> metadata
        self.matches = []
        self.fail_with = None
        self.upsert_response = None

    def upsert(self, *, vectors, namespace, batch_size=None, show_progress=None):
        if self.fail_with:
            raise self.fail_with
        self.upserts.append({"vectors": vectors, "namespace": namespace, "batch_size": batch_size})
        if self.upsert_response is not None:
            return self.upsert_response
        for vector in vectors:
            self.stored[vector["id"]] = vector["metadata"]
        return SimpleNamespace(upserted_count=len(vectors))

    def query(self, *, vector, top_k, namespace, include_metadata, filter=None):
        self.queries.append(
            {
                "vector": vector,
                "top_k": top_k,
                "namespace": namespace,
                "include_metadata": include_metadata,
                "filter": filter,
            }
        )
        if self.fail_with:
            raise self.fail_with
        matches = self.matches
        if filter is not None:
            wanted_doc = filter["doc_id"]["$eq"]
            matches = [
                match
                for match in matches
                if (getattr(match, "metadata", {}) or {}).get("doc_id") == wanted_doc
            ]
        return SimpleNamespace(matches=matches[:top_k])

    def list(self, *, prefix=None, namespace=None):
        ids = [i for i in self.stored if prefix is None or i.startswith(prefix)]
        if ids:
            yield SimpleNamespace(vectors=[SimpleNamespace(id=i) for i in sorted(ids)])

    def fetch(self, *, ids, namespace):
        return SimpleNamespace(
            vectors={i: SimpleNamespace(id=i, metadata=self.stored[i]) for i in ids if i in self.stored}
        )

    def delete(self, *, filter=None, ids=None, namespace=None):
        if self.fail_with:
            raise self.fail_with
        self.deletes.append({"filter": filter, "ids": ids, "namespace": namespace})
        if ids is not None:
            for key in ids:
                self.stored.pop(key, None)
            return
        wanted = filter["doc_id"]["$eq"]
        for key in [k for k, v in self.stored.items() if v.get("doc_id") == wanted]:
            del self.stored[key]


class FakeIndexes:
    def __init__(self, existing=None):
        self.existing = existing  # name -> info dict
        self.created = []
        self.conflict = False

    def describe(self, name):
        if not self.existing or name not in self.existing:
            raise NotFoundError("not found", 404, None)
        info = self.existing[name]
        if isinstance(info, dict):
            return SimpleNamespace(**info)
        return info

    def create(self, *, name, schema, deployment):
        self.created.append({"name": name, "schema": schema, "deployment": deployment})
        field = schema["fields"]["embedding"]
        self.existing = {
            name: {
                "name": name,
                "dimension": field["dimension"],
                "metric": field["metric"],
                "schema": schema,
                "status": {"ready": True},
            }
        }


class FakePinecone:
    def __init__(self, index=None, indexes=None):
        self.indexes = indexes or FakeIndexes()
        self._index = index or FakeIndex()
        self.requested = []

    def index(self, name):
        self.requested.append(name)
        return self._index


def make_chunk(i: int, doc_id: str = "a" * 64, page: int = 1) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id[:16]}-p{page:04d}-c{i:04d}",
        doc_id=doc_id,
        filename="handbook.pdf",
        page=page,
        chunk_index=i,
        text=f"chunk text {i}",
    )


def make_store(client, **kwargs):
    params = {
        "api_key": "test-key",
        "index_name": "docs",
        "namespace": "documents",
        "dimension": 3,
        "client": client,
    }
    params.update(kwargs)
    return PineconeStore(**params)


def existing_info(dimension=3, metric="cosine"):
    return {"name": "docs", "dimension": dimension, "metric": metric, "status": {"ready": True}}


def test_requires_api_key_without_client():
    with pytest.raises(VectorStoreError, match="PINECONE_API_KEY"):
        PineconeStore(api_key="", index_name="docs", namespace="documents", dimension=3)


def test_ensure_ready_accepts_matching_index():
    client = FakePinecone(indexes=FakeIndexes({"docs": existing_info()}))

    created = make_store(client).ensure_ready(create=True)

    assert created is False
    assert client.indexes.created == []


def test_ensure_ready_raises_when_missing_and_create_is_false():
    client = FakePinecone(indexes=FakeIndexes({}))

    with pytest.raises(IndexNotFoundError, match="does not exist"):
        make_store(client).ensure_ready()


def test_ensure_ready_creates_index_with_matching_schema():
    client = FakePinecone(indexes=FakeIndexes({}))

    created = make_store(client).ensure_ready(create=True)

    assert created is True
    request = client.indexes.created[0]
    assert request["name"] == "docs"
    assert request["schema"]["fields"]["embedding"] == {
        "type": "dense_vector",
        "dimension": 3,
        "metric": "cosine",
    }
    assert request["deployment"] == {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"}


def test_ensure_ready_rejects_dimension_mismatch():
    client = FakePinecone(indexes=FakeIndexes({"docs": existing_info(dimension=768)}))

    with pytest.raises(IndexConfigError, match="dimension 768"):
        make_store(client).ensure_ready(create=True)


def test_ensure_ready_rejects_metric_mismatch():
    client = FakePinecone(indexes=FakeIndexes({"docs": existing_info(metric="euclidean")}))

    with pytest.raises(IndexConfigError, match="metric"):
        make_store(client).ensure_ready()


def real_index_model(*, dimension=3, metric="cosine", schema=None):
    if schema is None:
        schema = IndexSchema(
            fields={
                "embedding": DenseVectorField(
                    dimension=dimension,
                    metric=metric,
                )
            }
        )
    return IndexModel(
        name="docs",
        status=IndexStatus(ready=True, state="Ready"),
        schema=schema,
        deployment=None,
        deletion_protection="disabled",
    )


def test_ensure_ready_accepts_real_pinecone_index_model():
    client = FakePinecone(
        indexes=FakeIndexes({"docs": real_index_model(dimension=3, metric="cosine")})
    )

    assert make_store(client).ensure_ready() is False


def test_ensure_ready_reads_real_schema_without_top_level_dimension():
    schema = IndexSchema(
        fields={"embedding": DenseVectorField(dimension=768, metric="cosine")}
    )
    info = SimpleNamespace(
        name="docs",
        status=IndexStatus(ready=True, state="Ready"),
        schema=schema,
    )
    client = FakePinecone(indexes=FakeIndexes({"docs": info}))

    with pytest.raises(IndexConfigError, match="dimension 768"):
        make_store(client).ensure_ready(create=True)


def test_ensure_ready_rejects_real_schema_dimension_mismatch():
    client = FakePinecone(
        indexes=FakeIndexes({"docs": real_index_model(dimension=768, metric="cosine")})
    )

    with pytest.raises(IndexConfigError, match="dimension 768"):
        make_store(client).ensure_ready(create=True)


def test_ensure_ready_rejects_real_schema_metric_mismatch():
    client = FakePinecone(
        indexes=FakeIndexes({"docs": real_index_model(dimension=3, metric="euclidean")})
    )

    with pytest.raises(IndexConfigError, match="metric"):
        make_store(client).ensure_ready(create=True)


@pytest.mark.parametrize(
    "info",
    [
        real_index_model(schema=IndexSchema(fields={})),
        SimpleNamespace(name="docs", status={"ready": True}),
        SimpleNamespace(name="docs", status={"ready": True}, schema=None),
    ],
)
def test_ensure_ready_rejects_missing_index_schema_information(info):
    client = FakePinecone(indexes=FakeIndexes({"docs": info}))

    with pytest.raises(IndexConfigError, match="schema"):
        make_store(client).ensure_ready(create=True)


def test_upsert_stores_ids_metadata_and_namespace():
    fake_index = FakeIndex()
    store = make_store(FakePinecone(fake_index))
    chunks = [make_chunk(0), make_chunk(1, page=2)]

    count = store.upsert_chunks(chunks, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    assert count == 2
    call = fake_index.upserts[0]
    assert call["namespace"] == "documents"
    first = call["vectors"][0]
    assert first["id"] == "aaaaaaaaaaaaaaaa-p0001-c0000"
    assert first["values"] == [0.1, 0.2, 0.3]
    assert first["metadata"] == {
        "doc_id": "a" * 64,
        "filename": "handbook.pdf",
        "page": 1,
        "chunk_index": 0,
        "text": "chunk text 0",
    }


def test_upsert_validates_lengths_and_dimensions():
    fake_index = FakeIndex()
    store = make_store(FakePinecone(fake_index))

    with pytest.raises(ValueError, match="same length"):
        store.upsert_chunks([make_chunk(0)], [])
    with pytest.raises(ValueError, match="expected 3"):
        store.upsert_chunks([make_chunk(0)], [[0.1, 0.2]])


def test_upsert_empty_is_noop():
    fake_index = FakeIndex()
    store = make_store(FakePinecone(fake_index))

    assert store.upsert_chunks([], []) == 0
    assert fake_index.upserts == []


def test_upsert_reports_partial_batch_failure_from_response():
    fake_index = FakeIndex()
    fake_index.upsert_response = SimpleNamespace(
        upserted_count=1,
        has_errors=True,
        failed_item_count=1,
        errors=[SimpleNamespace(error_message="batch timed out")],
    )
    store = make_store(FakePinecone(fake_index))
    chunks = [make_chunk(0), make_chunk(1)]

    with pytest.raises(VectorStoreError, match=r"stored 1 of 2 chunks \(1 failed\)") as info:
        store.upsert_chunks(chunks, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    assert info.value.stored_count == 1
    assert info.value.failed_count == 1
    assert "batch timed out" in str(info.value)


def test_upsert_reports_short_upserted_count_even_without_error_flag():
    fake_index = FakeIndex()
    fake_index.upsert_response = SimpleNamespace(upserted_count=0, has_errors=False)
    store = make_store(FakePinecone(fake_index))

    with pytest.raises(VectorStoreError, match=r"stored 0 of 1 chunks \(1 failed\)") as info:
        store.upsert_chunks([make_chunk(0)], [[0.1, 0.2, 0.3]])

    assert info.value.stored_count == 0
    assert info.value.failed_count == 1


def test_upsert_returns_accepted_count_from_response():
    fake_index = FakeIndex()
    fake_index.upsert_response = SimpleNamespace(upserted_count=2, has_errors=False)
    store = make_store(FakePinecone(fake_index))

    count = store.upsert_chunks(
        [make_chunk(0), make_chunk(1)], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    )

    assert count == 2


def test_query_maps_matches_and_filters_by_score():
    fake_index = FakeIndex()
    fake_index.matches = [
        SimpleNamespace(
            id="aaaaaaaaaaaaaaaa-p0002-c0005",
            score=0.91,
            metadata={"doc_id": "a" * 64, "filename": "handbook.pdf", "page": 2, "chunk_index": 5, "text": "good match"},
        ),
        SimpleNamespace(
            id="aaaaaaaaaaaaaaaa-p0001-c0001",
            score=0.10,
            metadata={"doc_id": "a" * 64, "filename": "handbook.pdf", "page": 1, "chunk_index": 1, "text": "weak match"},
        ),
    ]
    store = make_store(FakePinecone(fake_index))

    results = store.query([0.1, 0.2, 0.3], top_k=5, min_score=0.35)

    assert len(results) == 1
    assert results[0].text == "good match"
    assert results[0].page == 2
    assert results[0].filename == "handbook.pdf"
    assert results[0].score == pytest.approx(0.91)
    call = fake_index.queries[0]
    assert call["namespace"] == "documents"
    assert call["top_k"] == 5
    assert call["include_metadata"] is True


def test_query_returns_empty_list_when_no_matches():
    fake_index = FakeIndex()
    store = make_store(FakePinecone(fake_index))

    assert store.query([0.1, 0.2, 0.3], top_k=3) == []


def test_query_skips_matches_without_text_and_validates_vector():
    fake_index = FakeIndex()
    fake_index.matches = [SimpleNamespace(id="x", score=0.9, metadata={"doc_id": "a" * 64})]
    store = make_store(FakePinecone(fake_index))

    assert store.query([0.1, 0.2, 0.3], top_k=3) == []
    with pytest.raises(ValueError, match="expected 3"):
        store.query([0.1], top_k=3)


def test_query_with_doc_id_filters_inside_pinecone_and_drops_other_documents():
    fake_index = FakeIndex()
    fake_index.matches = [
        SimpleNamespace(
            id="a1",
            score=0.9,
            metadata={
                "doc_id": "a" * 64,
                "filename": "alpha.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "alpha text",
            },
        ),
        SimpleNamespace(
            id="b1",
            score=0.95,
            metadata={
                "doc_id": "b" * 64,
                "filename": "beta.pdf",
                "page": 1,
                "chunk_index": 0,
                "text": "beta text",
            },
        ),
    ]
    store = make_store(FakePinecone(fake_index))

    results = store.query([0.1, 0.2, 0.3], top_k=5, doc_id="a" * 64)

    assert fake_index.queries[-1]["filter"] == {"doc_id": {"$eq": "a" * 64}}
    assert [chunk.filename for chunk in results] == ["alpha.pdf"]
    with pytest.raises(ValueError, match="doc_id must not be empty"):
        store.query([0.1, 0.2, 0.3], top_k=5, doc_id="  ")


def test_delete_document_deletes_only_that_document_in_namespace():
    fake_index = FakeIndex()
    fake_index.stored = {
        "aaaaaaaaaaaaaaaa-p0001-c0000": {"doc_id": "a" * 64, "filename": "a.pdf"},
        "aaaaaaaaaaaaaaaa-p0002-c0001": {"doc_id": "a" * 64, "filename": "a.pdf"},
        "bbbbbbbbbbbbbbbb-p0001-c0000": {"doc_id": "b" * 64, "filename": "b.pdf"},
    }
    store = make_store(FakePinecone(fake_index))

    removed = store.delete_document("a" * 64)

    assert removed == 2
    assert fake_index.deletes == [
        {"filter": {"doc_id": {"$eq": "a" * 64}}, "ids": None, "namespace": "documents"}
    ]
    assert "bbbbbbbbbbbbbbbb-p0001-c0000" in fake_index.stored
    assert store.delete_document("c" * 64) == 0
    assert len(fake_index.deletes) == 1


def test_list_chunk_ids_and_delete_chunk_ids_use_exact_ids_in_namespace():
    fake_index = FakeIndex()
    fake_index.stored = {
        "aaaaaaaaaaaaaaaa-p0001-c0000": {"doc_id": "a" * 64, "filename": "a.pdf"},
        "aaaaaaaaaaaaaaaa-p0002-c0001": {"doc_id": "a" * 64, "filename": "a.pdf"},
        "bbbbbbbbbbbbbbbb-p0001-c0000": {"doc_id": "b" * 64, "filename": "b.pdf"},
    }
    store = make_store(FakePinecone(fake_index))

    assert store.list_chunk_ids("a" * 64) == {
        "aaaaaaaaaaaaaaaa-p0001-c0000",
        "aaaaaaaaaaaaaaaa-p0002-c0001",
    }

    removed = store.delete_chunk_ids(["aaaaaaaaaaaaaaaa-p0002-c0001"])

    assert removed == 1
    assert "aaaaaaaaaaaaaaaa-p0002-c0001" not in fake_index.stored
    assert "aaaaaaaaaaaaaaaa-p0001-c0000" in fake_index.stored
    assert "bbbbbbbbbbbbbbbb-p0001-c0000" in fake_index.stored
    assert fake_index.deletes[-1] == {
        "filter": None,
        "ids": ["aaaaaaaaaaaaaaaa-p0002-c0001"],
        "namespace": "documents",
    }
    assert store.delete_chunk_ids([]) == 0
    assert len(fake_index.deletes) == 1


def test_delete_chunk_ids_wraps_pinecone_errors():
    fake_index = FakeIndex()
    fake_index.fail_with = ApiError("boom", 500, None)
    store = make_store(FakePinecone(fake_index))

    with pytest.raises(VectorStoreError, match="Cannot delete 1 chunks"):
        store.delete_chunk_ids(["aaaaaaaaaaaaaaaa-p0001-c0000"])


def test_document_filename_reads_metadata_and_handles_missing_documents():
    fake_index = FakeIndex()
    fake_index.stored = {
        "aaaaaaaaaaaaaaaa-p0001-c0000": {"doc_id": "a" * 64, "filename": "alpha.pdf"},
        "bbbbbbbbbbbbbbbb-p0001-c0000": {"doc_id": "b" * 64, "filename": "beta.pdf"},
    }
    store = make_store(FakePinecone(fake_index))

    assert store.document_filename("a" * 64) == "alpha.pdf"
    assert (
        store.document_filename("a" * 64, ["aaaaaaaaaaaaaaaa-p0001-c0000"])
        == "alpha.pdf"
    )
    assert store.document_filename("c" * 64) is None
    with pytest.raises(ValueError, match="doc_id must not be empty"):
        store.document_filename("")


def test_document_filenames_reads_all_chunk_metadata_in_batches():
    fake_index = FakeIndex()
    fake_index.stored = {
        "aaaaaaaaaaaaaaaa-p0001-c0000": {"doc_id": "a" * 64, "filename": "old.pdf"},
        "aaaaaaaaaaaaaaaa-p0001-c0001": {"doc_id": "a" * 64, "filename": "new.pdf"},
        "bbbbbbbbbbbbbbbb-p0001-c0000": {"doc_id": "b" * 64, "filename": "beta.pdf"},
    }
    store = make_store(FakePinecone(fake_index))

    assert store.document_filenames("a" * 64) == {"old.pdf", "new.pdf"}
    assert store.document_filenames("c" * 64) == set()
    with pytest.raises(ValueError, match="doc_id must not be empty"):
        store.document_filenames("")


def test_list_documents_groups_chunks_and_reads_filenames():
    fake_index = FakeIndex()
    fake_index.stored = {
        "aaaaaaaaaaaaaaaa-p0001-c0000": {"doc_id": "a" * 64, "filename": "alpha.pdf"},
        "aaaaaaaaaaaaaaaa-p0003-c0001": {"doc_id": "a" * 64, "filename": "alpha.pdf"},
        "bbbbbbbbbbbbbbbb-p0002-c0000": {"doc_id": "b" * 64, "filename": "beta.pdf"},
    }
    store = make_store(FakePinecone(fake_index))

    docs = store.list_documents()

    assert [(d.filename, d.chunk_count, d.pages) for d in docs] == [
        ("alpha.pdf", 2, [1, 3]),
        ("beta.pdf", 1, [2]),
    ]


def test_list_documents_returns_empty_when_index_empty():
    store = make_store(FakePinecone(FakeIndex()))

    assert store.list_documents() == []


def test_pinecone_errors_are_wrapped():
    fake_index = FakeIndex()
    fake_index.fail_with = ApiError("boom", 500, None)
    store = make_store(FakePinecone(fake_index))

    with pytest.raises(VectorStoreError, match="Failed to store chunks"):
        store.upsert_chunks([make_chunk(0)], [[0.1, 0.2, 0.3]])
    fake_index.matches = []
    with pytest.raises(VectorStoreError, match="Pinecone search failed"):
        store.query([0.1, 0.2, 0.3], top_k=1)
