"""Retrieve relevant document chunks for a question."""

from __future__ import annotations

import logging
from typing import Protocol

from app.models import RetrievedChunk

logger = logging.getLogger(__name__)


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class VectorSearcher(Protocol):
    def query(
        self,
        vector: list[float],
        top_k: int,
        min_score: float | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]: ...


class Retriever:
    """Turn a question into an embedding and fetch similar chunks."""

    def __init__(
        self,
        embedder: QueryEmbedder,
        store: VectorSearcher,
        top_k: int = 5,
        min_score: float | None = 0.35,
    ) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if min_score is not None and not 0.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between 0 and 1.")
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self, question: str, doc_id: str | None = None
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks with score >= ``min_score``.

        When ``doc_id`` is set, only chunks from that document are fetched
        from the vector store. Returns an empty list when nothing relevant
        is found.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must not be empty.")
        if doc_id is not None and not doc_id.strip():
            raise ValueError("doc_id must not be empty.")

        vector = self.embedder.embed_query(question.strip())
        # Ask the store for all top_k matches without score filtering so the
        # threshold decision and its diagnostic logs happen in one place.
        # The document scope is filtered inside the vector store.
        if doc_id is not None:
            candidates = list(
                self.store.query(
                    vector,
                    top_k=self.top_k,
                    min_score=None,
                    doc_id=doc_id,
                )
            )
        else:
            candidates = list(
                self.store.query(vector, top_k=self.top_k, min_score=None)
            )
        logger.info(
            "Retrieved %d candidate chunk(s) from Pinecone "
            "(top_k=%d, min_score=%s, doc_id=%s)",
            len(candidates),
            self.top_k,
            self.min_score,
            doc_id,
        )

        kept: list[RetrievedChunk] = []
        for rank, chunk in enumerate(candidates, start=1):
            passed = self.min_score is None or chunk.score >= self.min_score
            logger.info(
                "Candidate %d: chunk_id=%s filename=%s page=%d score=%.4f %s "
                "MIN_SIMILARITY_SCORE=%s",
                rank,
                chunk.chunk_id,
                chunk.filename,
                chunk.page,
                chunk.score,
                "PASS" if passed else "FAIL",
                self.min_score,
            )
            if passed:
                kept.append(chunk)

        dropped = len(candidates) - len(kept)
        logger.info(
            "Retained %d of %d chunk(s) after threshold filtering (dropped=%d)",
            len(kept),
            len(candidates),
            dropped,
        )
        return kept
