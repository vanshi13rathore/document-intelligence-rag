"""Store, query, and delete document chunks in Pinecone.

Safety rules:
- Only the configured namespace is used.
- Indexes are created only when the caller explicitly asks for it.
- A document delete filters on the exact ``doc_id`` in the configured namespace.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

from pinecone import DenseVectorField, Pinecone
from pinecone.errors import ConflictError, NotFoundError, PineconeError

from app.models import Chunk, IndexedDocument, RetrievedChunk

logger = logging.getLogger(__name__)

VECTOR_FIELD = "embedding"
UPSERT_BATCH_SIZE = 100
READY_TIMEOUT_SECONDS = 60.0


class VectorStoreError(RuntimeError):
    """Raised when a Pinecone operation fails."""

    def __init__(
        self,
        message: str,
        *,
        stored_count: int | None = None,
        failed_count: int | None = None,
    ) -> None:
        super().__init__(message)
        self.stored_count = stored_count
        self.failed_count = failed_count


class IndexNotFoundError(VectorStoreError):
    """Raised when the configured Pinecone index does not exist."""


class IndexConfigError(VectorStoreError):
    """Raised when the existing index does not match the required configuration."""


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Read a field from a dict or an object."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _field_type(spec: Any) -> str | None:
    """Return the schema field type for SDK models and dict payloads."""
    if isinstance(spec, DenseVectorField):
        return "dense_vector"
    if isinstance(spec, dict):
        value = spec.get("type")
    else:
        value = getattr(spec, "type", None)
    return str(value).lower() if value is not None else None


def _dense_vector_fields(schema: Any) -> list[tuple[str, Any]]:
    """Return (name, field) for each dense vector field in an index schema."""
    fields = _get(schema, "fields", None)
    if not isinstance(fields, dict):
        return []
    return [
        (str(name), spec)
        for name, spec in fields.items()
        if _field_type(spec) == "dense_vector"
    ]


class PineconeStore:
    """Thin wrapper around one Pinecone index and namespace."""

    def __init__(
        self,
        api_key: str,
        index_name: str,
        namespace: str,
        dimension: int,
        *,
        cloud: str = "aws",
        region: str = "us-east-1",
        metric: str = "cosine",
        client: Any | None = None,
    ) -> None:
        if not api_key and client is None:
            raise VectorStoreError("PINECONE_API_KEY is not set. Add it to your .env file.")
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0.")
        self._api_key = api_key
        self.index_name = index_name
        self.namespace = namespace
        self.dimension = dimension
        self.cloud = cloud
        self.region = region
        self.metric = metric
        self._client = client
        self._index: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = Pinecone(api_key=self._api_key)
        return self._client

    def _get_index(self) -> Any:
        if self._index is None:
            try:
                self._index = self._get_client().index(self.index_name)
            except NotFoundError as exc:
                raise IndexNotFoundError(
                    f"Pinecone index '{self.index_name}' does not exist. Create it first."
                ) from exc
            except PineconeError as exc:
                raise VectorStoreError(f"Cannot connect to Pinecone index '{self.index_name}': {exc}") from exc
        return self._index

    # ----- index management -------------------------------------------------

    def describe_index(self) -> dict[str, Any] | None:
        """Return index information, or None when the index does not exist."""
        try:
            info = self._get_client().indexes.describe(self.index_name)
        except NotFoundError:
            return None
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot read Pinecone index '{self.index_name}': {exc}") from exc
        return {
            "name": _get(info, "name", self.index_name),
            "dimension": _get(info, "dimension"),
            "metric": _get(info, "metric"),
            "schema": _get(info, "schema"),
            "ready": bool(_get(_get(info, "status"), "ready", True)),
        }

    def _validate_existing_index(self, info: dict[str, Any]) -> None:
        schema = info.get("schema")
        schema_fields = _get(schema, "fields", None)
        dense_fields = _dense_vector_fields(schema)
        dimension = info.get("dimension")
        metric = info.get("metric")
        if isinstance(schema_fields, dict) and schema_fields and not dense_fields:
            raise IndexConfigError(
                f"Pinecone index '{self.index_name}' schema has no dense vector field. "
                "Cannot verify the embedding configuration."
            )
        if len(dense_fields) > 1:
            names = ", ".join(name for name, _ in dense_fields)
            raise IndexConfigError(
                f"Pinecone index '{self.index_name}' schema has multiple dense vector "
                f"fields ({names}). Expected one dense vector field for embeddings."
            )
        if dense_fields:
            spec = dense_fields[0][1]
            schema_dimension = _get(spec, "dimension")
            schema_metric = _get(spec, "metric")
            if schema_dimension is not None:
                dimension = schema_dimension
            if schema_metric is not None:
                metric = schema_metric
        if dimension is None:
            raise IndexConfigError(
                f"Cannot verify Pinecone index '{self.index_name}': index schema "
                "information is missing the dense vector dimension."
            )
        try:
            actual_dimension = int(dimension)
        except (TypeError, ValueError) as exc:
            raise IndexConfigError(
                f"Cannot verify Pinecone index '{self.index_name}': index schema "
                f"has an invalid dense vector dimension {dimension!r}."
            ) from exc
        if actual_dimension != self.dimension:
            raise IndexConfigError(
                f"Pinecone index '{self.index_name}' has dimension {actual_dimension}, "
                f"but EMBEDDING_DIMENSION is {self.dimension}. Use a matching index "
                "or change EMBEDDING_DIMENSION."
            )
        if metric is None:
            raise IndexConfigError(
                f"Cannot verify Pinecone index '{self.index_name}': index schema "
                "information is missing the dense vector metric."
            )
        if str(metric).lower() != self.metric.lower():
            raise IndexConfigError(
                f"Pinecone index '{self.index_name}' uses metric '{metric}', "
                f"expected '{self.metric}'."
            )

    def ensure_ready(self, create: bool = False) -> bool:
        """Check the index configuration.

        Returns True when this call created the index. When the index is missing
        and ``create`` is False, raises IndexNotFoundError. When the index exists
        with the wrong dimension or metric, raises IndexConfigError.
        """
        info = self.describe_index()
        if info is not None:
            self._validate_existing_index(info)
            return False
        if not create:
            raise IndexNotFoundError(
                f"Pinecone index '{self.index_name}' does not exist. "
                "Create it in the app or run the setup with create enabled."
            )

        logger.info(
            "Creating Pinecone index '%s' (dimension=%d, metric=%s, cloud=%s, region=%s)",
            self.index_name,
            self.dimension,
            self.metric,
            self.cloud,
            self.region,
        )
        try:
            self._get_client().indexes.create(
                name=self.index_name,
                schema={
                    "fields": {
                        VECTOR_FIELD: {
                            "type": "dense_vector",
                            "dimension": self.dimension,
                            "metric": self.metric,
                        }
                    }
                },
                deployment={
                    "deployment_type": "managed",
                    "cloud": self.cloud,
                    "region": self.region,
                },
            )
        except ConflictError:
            # Another process created it at the same time. Validate it below.
            pass
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot create Pinecone index '{self.index_name}': {exc}") from exc

        self._wait_until_ready()
        self._index = None  # force a fresh index handle
        return True

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + READY_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            info = self.describe_index()
            if info is None:
                time.sleep(0.5)
                continue
            if info["ready"]:
                return
            time.sleep(0.5)
        raise VectorStoreError(
            f"Pinecone index '{self.index_name}' is not ready after {int(READY_TIMEOUT_SECONDS)} seconds. "
            "Try again in a moment."
        )

    # ----- data operations --------------------------------------------------

    def upsert_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> int:
        """Store chunk text, metadata, and vectors. Returns the number of vectors sent."""
        chunks = list(chunks)
        embeddings = list(embeddings)
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return 0

        vectors: list[dict[str, Any]] = []
        for chunk, embedding in zip(chunks, embeddings):
            vector = list(embedding)
            if len(vector) != self.dimension:
                raise ValueError(
                    f"Embedding for chunk {chunk.chunk_id} has {len(vector)} values, "
                    f"expected {self.dimension}."
                )
            vectors.append(
                {
                    "id": chunk.chunk_id,
                    "values": vector,
                    "metadata": {
                        "doc_id": chunk.doc_id,
                        "filename": chunk.filename,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                    },
                }
            )

        index = self._get_index()
        try:
            response = index.upsert(
                vectors=vectors,
                namespace=self.namespace,
                batch_size=UPSERT_BATCH_SIZE,
                show_progress=False,
            )
        except PineconeError as exc:
            raise VectorStoreError(f"Failed to store chunks in Pinecone: {exc}") from exc

        # A batched upsert does not raise when some batches fail. The response
        # reports the accepted count and failed items, so inspect it before
        # reporting success.
        accepted = _get(response, "upserted_count", None)
        if accepted is None:
            accepted = len(vectors)
        try:
            accepted = int(accepted)
        except (TypeError, ValueError):
            accepted = len(vectors)
        has_errors = bool(_get(response, "has_errors", False))
        if has_errors or accepted != len(vectors):
            failed = len(vectors) - accepted
            errors = _get(response, "errors", None) or []
            detail = ""
            if errors:
                first = errors[0]
                message = _get(first, "error_message", None) or str(first)
                detail = f" First error: {message}"
            logger.warning(
                "Pinecone stored %d of %d vectors to %s/%s (%d failed).%s",
                accepted,
                len(vectors),
                self.index_name,
                self.namespace,
                failed,
                detail,
            )
            raise VectorStoreError(
                f"Pinecone stored {accepted} of {len(vectors)} chunks "
                f"({failed} failed).{detail}",
                stored_count=accepted,
                failed_count=failed,
            )

        logger.info("Upserted %d vectors to %s/%s", accepted, self.index_name, self.namespace)
        return accepted

    def query(
        self,
        vector: Sequence[float],
        top_k: int,
        min_score: float | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the most similar chunks, optionally filtered by score or document."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if doc_id is not None and not doc_id.strip():
            raise ValueError("doc_id must not be empty.")
        values = list(vector)
        if len(values) != self.dimension:
            raise ValueError(f"Query vector has {len(values)} values, expected {self.dimension}.")

        index = self._get_index()
        query_kwargs: dict[str, Any] = {
            "vector": values,
            "top_k": top_k,
            "namespace": self.namespace,
            "include_metadata": True,
        }
        # Apply the document scope inside Pinecone so other documents cannot
        # enter the candidate set at all.
        if doc_id is not None:
            query_kwargs["filter"] = {"doc_id": {"$eq": doc_id}}
        try:
            response = index.query(**query_kwargs)
        except PineconeError as exc:
            raise VectorStoreError(f"Pinecone search failed: {exc}") from exc

        chunks: list[RetrievedChunk] = []
        for match in _get(response, "matches", []) or []:
            score = float(_get(match, "score", 0.0) or 0.0)
            if min_score is not None and score < min_score:
                continue
            metadata = _get(match, "metadata", {}) or {}
            text = metadata.get("text")
            doc_id_value = metadata.get("doc_id")
            if not text or not doc_id_value:
                logger.warning("Skipping match %s without text or doc_id metadata", _get(match, "id"))
                continue
            if doc_id is not None and str(doc_id_value) != doc_id:
                logger.warning(
                    "Skipping match %s outside the selected document scope",
                    _get(match, "id"),
                )
                continue
            try:
                page = int(metadata.get("page", 0))
                chunk_index = int(metadata.get("chunk_index", 0))
            except (TypeError, ValueError):
                page, chunk_index = 0, 0
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(_get(match, "id", "")),
                    doc_id=str(doc_id_value),
                    filename=str(metadata.get("filename", "unknown")),
                    page=page,
                    chunk_index=chunk_index,
                    text=str(text),
                    score=score,
                )
            )
        return chunks

    def _list_ids(self, prefix: str | None = None) -> list[str]:
        index = self._get_index()
        ids: list[str] = []
        try:
            for page in index.list(prefix=prefix, namespace=self.namespace):
                for item in _get(page, "vectors", []) or []:
                    ids.append(str(_get(item, "id", "")))
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot list vectors in Pinecone: {exc}") from exc
        return [i for i in ids if i]

    def _fetch_metadata(self, ids: Sequence[str]) -> dict[str, Any]:
        if not ids:
            return {}
        index = self._get_index()
        try:
            response = index.fetch(ids=list(ids), namespace=self.namespace)
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot fetch vectors from Pinecone: {exc}") from exc
        return _get(response, "vectors", {}) or {}

    def list_chunk_ids(self, doc_id: str) -> set[str]:
        """Return the stored chunk IDs for one document."""
        if not doc_id:
            raise ValueError("doc_id must not be empty.")
        return set(self._list_ids(prefix=doc_id[:16]))

    def document_chunk_count(self, doc_id: str) -> int:
        """Return how many chunks are stored for one document."""
        return len(self.list_chunk_ids(doc_id))

    def document_filename(
        self, doc_id: str, chunk_ids: Sequence[str] | None = None
    ) -> str | None:
        """Return the stored filename for one document, or None when missing."""
        if not doc_id:
            raise ValueError("doc_id must not be empty.")
        ids = [str(chunk_id) for chunk_id in (chunk_ids if chunk_ids is not None else self.list_chunk_ids(doc_id))]
        if not ids:
            return None
        first = sorted(ids)[0]
        fetched = self._fetch_metadata([first])
        metadata = _get(fetched.get(first), "metadata", {}) or {}
        filename = metadata.get("filename")
        if not isinstance(filename, str) or not filename.strip():
            return None
        return filename.strip()

    def document_filenames(
        self, doc_id: str, chunk_ids: Sequence[str] | None = None
    ) -> set[str]:
        """Return every stored filename for one document's chunks."""
        if not doc_id:
            raise ValueError("doc_id must not be empty.")
        ids = [
            str(chunk_id)
            for chunk_id in (
                chunk_ids if chunk_ids is not None else self.list_chunk_ids(doc_id)
            )
            if chunk_id
        ]
        if not ids:
            return set()
        names: set[str] = set()
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            fetched = self._fetch_metadata(ids[start : start + batch_size])
            for chunk_id in ids[start : start + batch_size]:
                metadata = _get(fetched.get(chunk_id), "metadata", {}) or {}
                filename = metadata.get("filename")
                if isinstance(filename, str) and filename.strip():
                    names.add(filename.strip())
        return names

    def delete_chunk_ids(self, chunk_ids: Sequence[str]) -> int:
        """Delete vectors by exact chunk ID in the configured namespace."""
        ids = [str(chunk_id) for chunk_id in chunk_ids if chunk_id]
        if not ids:
            return 0
        index = self._get_index()
        try:
            index.delete(ids=ids, namespace=self.namespace)
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot delete {len(ids)} chunks from Pinecone: {exc}") from exc
        logger.info("Deleted %d chunks by ID in %s/%s", len(ids), self.index_name, self.namespace)
        return len(ids)

    def delete_document(self, doc_id: str) -> int:
        """Delete only the chunks of one document. Returns the number of chunks found."""
        if not doc_id:
            raise ValueError("doc_id must not be empty.")
        count = self.document_chunk_count(doc_id)
        if count == 0:
            return 0
        index = self._get_index()
        try:
            index.delete(filter={"doc_id": {"$eq": doc_id}}, namespace=self.namespace)
        except PineconeError as exc:
            raise VectorStoreError(f"Cannot delete document {doc_id} from Pinecone: {exc}") from exc
        logger.info("Deleted %d chunks for document %s in %s/%s", count, doc_id[:16], self.index_name, self.namespace)
        return count

    def list_documents(self) -> list[IndexedDocument]:
        """List indexed documents by grouping stored chunk IDs by document prefix."""
        ids = self._list_ids()
        groups: dict[str, list[str]] = {}
        for vector_id in ids:
            prefix = vector_id.split("-p", 1)[0]
            groups.setdefault(prefix, []).append(vector_id)

        documents: list[IndexedDocument] = []
        for prefix, group_ids in sorted(groups.items(), key=lambda item: item[0]):
            first = sorted(group_ids)[0]
            fetched = self._fetch_metadata([first])
            metadata = _get(fetched.get(first), "metadata", {}) or {}
            filename = str(metadata.get("filename") or "unknown")
            doc_id = str(metadata.get("doc_id") or "")
            pages: set[int] = set()
            for vector_id in group_ids:
                parts = vector_id.split("-p", 1)
                if len(parts) == 2 and "-c" in parts[1]:
                    page_part = parts[1].split("-c", 1)[0]
                    if page_part.isdigit():
                        pages.add(int(page_part))
            if not doc_id:
                doc_id = prefix
            documents.append(
                IndexedDocument(
                    doc_id=doc_id,
                    filename=filename,
                    chunk_count=len(group_ids),
                    pages=sorted(pages),
                )
            )
        return documents
