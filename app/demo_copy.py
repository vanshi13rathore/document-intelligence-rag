"""Copy approved existing vectors into the public demo namespace.

This module never calls Gemini. It fetches vectors from the private
``documents`` namespace and upserts the same IDs, values, and metadata into
``public-demo``. Only the approved study documents can be copied.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.config import (
    DEMO_ALLOWED_FILENAMES,
    DEMO_DOCUMENT_FILENAME,
    DEMO_NAMESPACE,
)

COPY_BATCH_SIZE = 100
REQUIRED_METADATA_KEYS = ("doc_id", "filename", "page", "chunk_index", "text")

APPROVED_DEMO_COPY_DOCS: tuple[tuple[str, str], ...] = (
    ("1349d0d31458ee9d5976d807cd614bb35ba775c29ecaef2e02e9d89f060bf054", "os.pdf"),
    ("7411267b7e20b7681c61cdc0360942b53a649d895d1e2edf6f4e5669fcb339f5", "sample.pdf"),
)


class DemoCopyError(RuntimeError):
    """Raised when approved demo vectors cannot be copied safely."""


def _items(response: Any, field: str = "vectors") -> Any:
    if isinstance(response, dict):
        return response.get(field, {}) or {}
    return getattr(response, field, {}) or {}


def _list_ids(index: Any, prefix: str, namespace: str) -> list[str]:
    ids: set[str] = set()
    for page in index.list(prefix=prefix, namespace=namespace):
        if isinstance(page, str):
            ids.add(page)
            continue
        items = getattr(page, "vectors", None)
        if items is None and isinstance(page, dict):
            items = page.get("vectors") or page.get("ids")
        if items is None:
            items = page
        for item in items:
            if isinstance(item, str):
                ids.add(item)
                continue
            if isinstance(item, dict):
                value = item.get("id")
            else:
                value = getattr(item, "id", None)
            if value:
                ids.add(str(value))
    return sorted(ids)


def _vector_values(record: Any) -> Sequence[float] | None:
    if isinstance(record, dict):
        return record.get("values")
    return getattr(record, "values", None)


def _vector_metadata(record: Any) -> Mapping[str, Any] | None:
    if isinstance(record, dict):
        return record.get("metadata")
    return getattr(record, "metadata", None)


def copy_approved_documents(
    index: Any,
    approved_docs: Sequence[tuple[str, str]] | None = None,
    *,
    source_namespace: str = "documents",
    target_namespace: str = DEMO_NAMESPACE,
    batch_size: int = COPY_BATCH_SIZE,
) -> dict[str, int]:
    """Copy approved documents without generating embeddings.

    Returns a mapping of filename to copied vector count.
    """
    if target_namespace != DEMO_NAMESPACE:
        raise DemoCopyError(
            f"Copy target must be the '{DEMO_NAMESPACE}' namespace."
        )
    if source_namespace == target_namespace:
        raise DemoCopyError("Source and target namespaces must be different.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than 0.")

    documents = list(approved_docs or APPROVED_DEMO_COPY_DOCS)
    if not documents:
        raise DemoCopyError("No approved documents were selected for copy.")
    for doc_id, filename in documents:
        if filename == DEMO_DOCUMENT_FILENAME:
            raise DemoCopyError(
                f"Refusing to overwrite the existing '{filename}' document."
            )
        if filename not in DEMO_ALLOWED_FILENAMES:
            raise DemoCopyError(
                f"'{filename}' is not in the public demo allowlist."
            )
        if not doc_id:
            raise DemoCopyError(f"Missing doc ID for '{filename}'.")

    copied_counts: dict[str, int] = {}
    for doc_id, filename in documents:
        prefix = doc_id[:16]
        ids = _list_ids(index, prefix, source_namespace)
        if not ids:
            raise DemoCopyError(
                f"No vectors found in '{source_namespace}' for '{filename}' (doc_id {doc_id[:12]})."
            )

        payload: list[dict[str, Any]] = []
        for start in range(0, len(ids), batch_size):
            batch_ids = ids[start : start + batch_size]
            fetched = index.fetch(ids=batch_ids, namespace=source_namespace)
            vectors = _items(fetched, "vectors")
            for vector_id in batch_ids:
                if isinstance(vectors, dict):
                    record = vectors.get(vector_id)
                else:
                    record = next(
                        (item for item in vectors if getattr(item, "id", None) == vector_id),
                        None,
                    )
                if record is None:
                    raise DemoCopyError(
                        f"Could not fetch vector {vector_id} from '{source_namespace}'."
                    )
                values = _vector_values(record)
                metadata = _vector_metadata(record)
                if values is None or not len(values):
                    raise DemoCopyError(f"Vector {vector_id} has no values.")
                if metadata is None or any(
                    key not in metadata for key in REQUIRED_METADATA_KEYS
                ):
                    raise DemoCopyError(
                        f"Vector {vector_id} is missing required metadata."
                    )
                if str(metadata.get("doc_id")) != doc_id:
                    raise DemoCopyError(
                        f"Vector {vector_id} has an unexpected doc_id."
                    )
                if str(metadata.get("filename")) != filename:
                    raise DemoCopyError(
                        f"Vector {vector_id} has an unexpected filename."
                    )
                payload.append(
                    {
                        "id": vector_id,
                        "values": [float(value) for value in values],
                        "metadata": dict(metadata),
                    }
                )

        copied = 0
        for start in range(0, len(payload), batch_size):
            batch = payload[start : start + batch_size]
            response = index.upsert(
                vectors=batch,
                namespace=target_namespace,
                batch_size=batch_size,
                show_progress=False,
            )
            if isinstance(response, dict):
                accepted = response.get("upserted_count")
            else:
                accepted = getattr(response, "upserted_count", None)
            if accepted is not None and int(accepted) != len(batch):
                raise DemoCopyError(
                    f"Pinecone accepted {accepted} of {len(batch)} vectors for '{filename}'."
                )
            copied += len(batch)

        if copied != len(ids):
            raise DemoCopyError(
                f"Copied {copied} of {len(ids)} vectors for '{filename}'."
            )
        copied_counts[filename] = copied

    return copied_counts
