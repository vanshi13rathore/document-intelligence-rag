"""RAG pipeline: connect ingestion, embedding, storage, retrieval, and generation."""

from __future__ import annotations

import logging
from collections.abc import Generator, Iterator, Sequence
from typing import Any

from app.config import Settings
from app.embeddings.embedder import EmbeddingError, GeminiEmbedder
from app.embeddings.embedding_cache import CachedQueryEmbedder, QueryEmbeddingCache
from app.generation.answer_generator import (
    AnswerGenerationError,
    AnswerGenerator,
    collect_sources,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.pdf_loader import PDFLoadError, load_pdf
from app.models import Answer, ChatTurn, IndexedDocument, IngestResult, RetrievedChunk
from app.retrieval.retriever import Retriever
from app.vector_store.pinecone_store import PineconeStore, VectorStoreError

logger = logging.getLogger(__name__)


class IngestError(RuntimeError):
    """Raised when a PDF cannot be indexed."""


class AnswerStream:
    """Iterable of answer text chunks with the final Answer after iteration.

    ``answer`` stays ``None`` until the stream finishes without an error. The
    final source list always comes from the retrieved chunks, not from text
    written by the model.
    """

    def __init__(
        self,
        generator: Generator[str, None, Answer],
        chunks: Sequence[RetrievedChunk],
    ) -> None:
        self._generator = generator
        self._chunks = list(chunks)
        self._started = False
        self.answer: Answer | None = None

    def __iter__(self) -> Iterator[str]:
        if self._started:
            raise RuntimeError("This answer stream has already been read.")
        self._started = True
        final = yield from self._generator
        if not isinstance(final, Answer):
            raise AnswerGenerationError("The answer generator did not return an answer.")
        self.answer = Answer(
            text=final.text,
            sources=collect_sources(self._chunks),
            used_context=final.used_context,
        )
        return final


class RagPipeline:
    """High-level operations used by the Streamlit UI and the CLI."""

    def __init__(
        self,
        settings: Settings,
        embedder: Any,
        store: Any,
        retriever: Retriever,
        generator: Any,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def from_settings(cls, settings: Settings) -> "RagPipeline":
        """Build the pipeline with real Gemini and Pinecone clients."""
        gemini_key = settings.require_gemini()
        pinecone_key = settings.require_pinecone()

        embedder = GeminiEmbedder(
            api_key=gemini_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            texts_per_minute=settings.gemini_embed_texts_per_minute,
            max_retries=settings.gemini_embed_max_retries,
        )
        store = PineconeStore(
            api_key=pinecone_key,
            index_name=settings.pinecone_index_name,
            namespace=settings.pinecone_namespace,
            dimension=settings.embedding_dimension,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        )
        query_embedder = CachedQueryEmbedder(
            embedder,
            QueryEmbeddingCache(settings.embedding_cache_path),
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
        )
        retriever = Retriever(
            embedder=query_embedder,
            store=store,
            top_k=settings.top_k,
            min_score=settings.min_similarity_score,
        )
        generator = AnswerGenerator(api_key=gemini_key, model=settings.chat_model)
        return cls(settings, embedder, store, retriever, generator)

    # ----- index management -------------------------------------------------

    def ensure_index(self, create: bool = False) -> bool:
        """Check the Pinecone index. Create it only when ``create`` is True."""
        return bool(self.store.ensure_ready(create=create))

    def index_status(self) -> dict[str, Any] | None:
        """Return index information, or None when the index does not exist yet."""
        return self.store.describe_index()

    # ----- ingestion --------------------------------------------------------

    def ingest_pdf(self, data: bytes, filename: str) -> IngestResult:
        """Extract, chunk, embed, and store one PDF.

        Ingestion is resumable. Chunks that are already stored in Pinecone are
        not embedded or stored again. Missing chunks are embedded and stored in
        batches. Success is reported only after all chunks are confirmed in
        Pinecone.

        Raises IngestError with a clear message on any failure, including how
        many chunks are already stored so the user can upload the same file
        again to continue.
        """
        filename = (filename or "upload.pdf").strip()
        if not data:
            raise IngestError(f"'{filename}' is empty.")
        if len(data) > self.settings.max_file_size_bytes:
            size_mb = len(data) / (1024 * 1024)
            raise IngestError(
                f"'{filename}' is {size_mb:.1f} MB. The limit is {self.settings.max_file_size_mb} MB."
            )

        try:
            document = load_pdf(data, filename)
        except PDFLoadError as exc:
            raise IngestError(str(exc)) from exc

        try:
            chunks = chunk_document(
                document,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
            )
        except ValueError as exc:
            raise IngestError(f"Chunking failed: {exc}") from exc
        if not chunks:
            raise IngestError(f"'{document.filename}' has no text to index.")

        try:
            existing_ids = set(self.store.list_chunk_ids(document.doc_id))
        except VectorStoreError as exc:
            raise IngestError(
                f"Could not check stored chunks for '{document.filename}': {exc}"
            ) from exc

        current_ids = {chunk.chunk_id for chunk in chunks}
        pending = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
        already_stored = len(chunks) - len(pending)
        stale_ids = sorted(existing_ids - current_ids)
        replaced = bool(existing_ids)

        batch_size = getattr(self.embedder, "batch_size", 50)
        if not isinstance(batch_size, int) or batch_size <= 0:
            batch_size = 50

        stored_now = 0
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            progress = already_stored + stored_now
            resume_hint = (
                f" {progress} of {len(chunks)} chunks are stored. "
                "Upload the same file again to continue from there."
                if progress
                else ""
            )

            try:
                embeddings = self.embedder.embed_documents([chunk.text for chunk in batch])
            except (EmbeddingError, ValueError) as exc:
                raise IngestError(
                    f"Could not create embeddings for '{document.filename}': {exc}{resume_hint}"
                ) from exc
            if len(embeddings) != len(batch):
                raise IngestError(
                    f"Embedding count mismatch for '{document.filename}': "
                    f"{len(embeddings)} vectors for {len(batch)} chunks.{resume_hint}"
                )

            try:
                stored = self.store.upsert_chunks(batch, embeddings)
            except VectorStoreError as exc:
                raise IngestError(
                    f"Indexing failed for '{document.filename}': {exc}{resume_hint}"
                ) from exc
            if stored != len(batch):
                progress = already_stored + stored_now + stored
                raise IngestError(
                    f"Pinecone stored {stored} of {len(batch)} chunks in a batch for "
                    f"'{document.filename}'. {progress} of {len(chunks)} chunks are stored. "
                    "Upload the same file again to continue."
                )
            stored_now += stored

        # Verify the new chunks before removing old ones, so a failed resume
        # keeps the old chunks and can continue on the next upload.
        try:
            final_ids = set(self.store.list_chunk_ids(document.doc_id))
        except VectorStoreError as exc:
            raise IngestError(
                f"Could not verify stored chunks for '{document.filename}': {exc}"
            ) from exc
        missing = current_ids - final_ids
        if missing:
            raise IngestError(
                f"Pinecone is missing {len(missing)} of {len(chunks)} chunks for "
                f"'{document.filename}'. {len(chunks) - len(missing)} of {len(chunks)} "
                "chunks are stored. Upload the same file again to continue."
            )

        if stale_ids:
            try:
                self.store.delete_chunk_ids(stale_ids)
            except VectorStoreError as exc:
                raise IngestError(
                    f"New chunks for '{document.filename}' were stored, but old chunks "
                    f"could not be removed: {exc}"
                ) from exc

        logger.info(
            "Indexed %s (%s): %d chunks from %d pages, reused=%d, embedded=%d, removed_stale=%d",
            document.filename,
            document.doc_id[:12],
            len(chunks),
            document.page_count,
            already_stored,
            stored_now,
            len(stale_ids),
        )
        return IngestResult(
            doc_id=document.doc_id,
            filename=document.filename,
            page_count=document.page_count,
            chunk_count=len(chunks),
            replaced_existing=replaced,
            reused_chunks=already_stored,
        )

    # ----- querying ---------------------------------------------------------

    def ask(self, question: str, history: Sequence[ChatTurn] = ()) -> Answer:
        """Answer a question from indexed documents.

        Embedding, vector store, and generation errors propagate with clear
        messages so the caller can show them.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")

        chunks = list(self.retriever.retrieve(question))
        if not chunks:
            logger.info("No chunks passed the similarity threshold")
        answer = self.generator.generate(question.strip(), chunks, history)
        # The source list must come from the chunks passed to the model, never
        # from citations written in the model text.
        if not isinstance(answer, Answer):
            return answer
        return Answer(
            text=answer.text,
            sources=collect_sources(chunks),
            used_context=answer.used_context,
        )

    def stream_answer(
        self,
        question: str,
        history: Sequence[ChatTurn] = (),
    ) -> AnswerStream:
        """Retrieve chunks and return a stream of answer text chunks.

        Retrieval uses the same settings as ``ask``. Callers iterate the result
        to show text as it arrives, then read ``stream.answer`` after the
        iteration completes. Errors during generation propagate as
        ``AnswerGenerationError`` and leave ``stream.answer`` as ``None``.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")

        chunks = list(self.retriever.retrieve(question))
        if not chunks:
            logger.info("No chunks passed the similarity threshold")
        source_stream = self.generator.stream(question.strip(), chunks, history)
        return AnswerStream(source_stream, chunks)

    # ----- document management ----------------------------------------------

    def list_documents(self) -> list[IndexedDocument]:
        """List documents that have chunks in the configured namespace."""
        return self.store.list_documents()

    def delete_document(self, doc_id: str) -> int:
        """Delete one document's chunks. Returns the number of chunks removed."""
        return self.store.delete_document(doc_id)
