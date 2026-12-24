"""RAG pipeline: connect ingestion, embedding, storage, retrieval, and generation."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Generator, Iterator, Sequence
from typing import Any

from app.config import Settings
from app.embeddings.embedder import (
    EmbeddingError,
    GeminiEmbedder,
    batch_size_for_rate,
)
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

# Stage names reported to progress callbacks during ingestion.
STAGE_EXTRACTING = "Extracting"
STAGE_CHUNKING = "Chunking"
STAGE_EMBEDDING = "Embedding"
STAGE_STORING = "Storing in Pinecone"
STAGE_VERIFYING = "Verifying"

# Bounded verification retries for Pinecone visibility delay.
DEFAULT_VERIFY_ATTEMPTS = 6
DEFAULT_VERIFY_BASE_DELAY = 1.0
DEFAULT_VERIFY_MAX_DELAY = 8.0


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
            sources=collect_sources(self._chunks) if final.used_context else [],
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
        *,
        verify_attempts: int = DEFAULT_VERIFY_ATTEMPTS,
        verify_base_delay: float = DEFAULT_VERIFY_BASE_DELAY,
        verify_max_delay: float = DEFAULT_VERIFY_MAX_DELAY,
        sleep_fn: Callable[[float], None] | None = None,
        allow_demo_writes: bool = False,
    ) -> None:
        if verify_attempts <= 0:
            raise ValueError("verify_attempts must be greater than 0.")
        self.settings = settings
        self.allow_demo_writes = allow_demo_writes
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.generator = generator
        self.verify_attempts = verify_attempts
        self.verify_base_delay = max(0.0, verify_base_delay)
        self.verify_max_delay = max(0.0, verify_max_delay)
        self._sleep = sleep_fn or time.sleep

    @classmethod
    def from_settings(
        cls, settings: Settings, *, allow_demo_writes: bool = False
    ) -> "RagPipeline":
        """Build the pipeline with real Gemini and Pinecone clients.

        Public demo pipelines are read-only unless the dedicated seed command
        explicitly enables writes for the demo namespace.
        """
        gemini_key = settings.require_gemini()
        pinecone_key = settings.require_pinecone()

        embedder = GeminiEmbedder(
            api_key=gemini_key,
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=batch_size_for_rate(settings.gemini_embed_texts_per_minute),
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
        return cls(
            settings,
            embedder,
            store,
            retriever,
            generator,
            allow_demo_writes=allow_demo_writes,
        )

    def _require_writes_allowed(self, action: str) -> None:
        if self.settings.is_demo and not self.allow_demo_writes:
            raise PermissionError(f"{action} is disabled in public demo mode.")

    # ----- index management -------------------------------------------------

    def ensure_index(self, create: bool = False) -> bool:
        """Check the Pinecone index. Create it only when ``create`` is True."""
        if create:
            self._require_writes_allowed("Creating a Pinecone index")
        return bool(self.store.ensure_ready(create=create))

    def index_status(self) -> dict[str, Any] | None:
        """Return index information, or None when the index does not exist yet."""
        return self.store.describe_index()

    # ----- ingestion --------------------------------------------------------

    def ingest_pdf(
        self,
        data: bytes,
        filename: str,
        on_progress: Callable[[str, float, str], None] | None = None,
    ) -> IngestResult:
        """Extract, chunk, embed, and store one PDF.

        Ingestion is resumable. Chunks that are already stored in Pinecone are
        not embedded or stored again. Missing chunks are embedded and stored in
        batches. Success is reported only after all chunks are confirmed in
        Pinecone. Verification retries with bounded backoff handle temporary
        Pinecone visibility delay.

        ``on_progress`` is called as ``on_progress(stage, fraction, detail)``
        with fractions from 0 to 1. Raises IngestError with the stored and
        failed chunk counts on any failure.
        """

        self._require_writes_allowed("PDF ingestion")

        def report(stage: str, fraction: float, detail: str = "") -> None:
            if on_progress is not None:
                on_progress(stage, max(0.0, min(1.0, float(fraction))), detail)

        filename = (filename or "upload.pdf").strip()
        if not data:
            raise IngestError(f"'{filename}' is empty.")
        if len(data) > self.settings.max_file_size_bytes:
            size_mb = len(data) / (1024 * 1024)
            raise IngestError(
                f"'{filename}' is {size_mb:.1f} MB. The limit is {self.settings.max_file_size_mb} MB."
            )

        report(STAGE_EXTRACTING, 0.05, filename)
        try:
            document = load_pdf(data, filename)
        except PDFLoadError as exc:
            raise IngestError(str(exc)) from exc

        report(STAGE_CHUNKING, 0.15, document.filename)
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
            existing_filenames = (
                self.store.document_filenames(document.doc_id, existing_ids)
                if existing_ids
                else set()
            )
        except VectorStoreError as exc:
            raise IngestError(
                f"Could not check stored chunks for '{document.filename}': {exc}"
            ) from exc

        current_ids = {chunk.chunk_id for chunk in chunks}
        if existing_ids and existing_filenames != {document.filename}:
            # Same bytes under a new file name, or a previous filename update
            # stopped partway. Store every chunk again under the same IDs so
            # every stored chunk has the current filename.
            pending = list(chunks)
            already_stored = 0
        else:
            pending = [chunk for chunk in chunks if chunk.chunk_id not in existing_ids]
            already_stored = len(chunks) - len(pending)
        stale_ids = sorted(existing_ids - current_ids)
        replaced = bool(existing_ids)

        configured_batch_size = batch_size_for_rate(
            self.settings.gemini_embed_texts_per_minute
        )
        batch_size = getattr(self.embedder, "batch_size", configured_batch_size)
        if not isinstance(batch_size, int) or batch_size <= 0:
            batch_size = configured_batch_size
        batch_size = min(batch_size, configured_batch_size)

        total_pending = len(pending)
        batch_count = (
            (total_pending + batch_size - 1) // batch_size if total_pending else 0
        )
        stored_now = 0
        for batch_index, start in enumerate(range(0, total_pending, batch_size), start=1):
            batch = pending[start : start + batch_size]
            completed_fraction = stored_now / total_pending if total_pending else 1.0
            phase_fraction = 0.25 + completed_fraction * 0.55
            report(
                STAGE_EMBEDDING,
                phase_fraction,
                f"batch {batch_index} of {batch_count}",
            )
            progress = already_stored + stored_now
            resume_hint = (
                f" {progress} of {len(chunks)} chunks are stored; "
                f"{len(chunks) - progress} chunks failed. "
                "Index this file again to resume. Already stored chunks are reused."
                if progress
                else f" {len(chunks)} chunks failed. "
                "Index this file again to retry."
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

            report(
                STAGE_STORING,
                phase_fraction,
                f"batch {batch_index} of {batch_count}",
            )
            try:
                stored = self.store.upsert_chunks(batch, embeddings)
            except VectorStoreError as exc:
                accepted = exc.stored_count
                if not isinstance(accepted, int):
                    accepted = 0
                progress = already_stored + stored_now + accepted
                failed = len(chunks) - progress
                raise IngestError(
                    f"Indexing failed for '{document.filename}': {exc} "
                    f"{progress} of {len(chunks)} chunks are stored; {failed} chunks failed. "
                    "Index this file again to resume. Already stored chunks are reused."
                ) from exc
            if stored != len(batch):
                progress = already_stored + stored_now + stored
                failed = len(chunks) - progress
                raise IngestError(
                    f"Pinecone stored {stored} of {len(batch)} chunks in a batch for "
                    f"'{document.filename}'. {progress} of {len(chunks)} chunks are stored; "
                    f"{failed} chunks failed. Index this file again to resume. "
                    "Already stored chunks are reused."
                )
            stored_now += stored
            report(
                STAGE_STORING,
                0.25 + ((stored_now / total_pending) * 0.55),
                f"{already_stored + stored_now} of {len(chunks)} chunks stored",
            )

        if total_pending == 0:
            report(
                STAGE_STORING,
                0.80,
                f"{already_stored} of {len(chunks)} chunks already stored",
            )

        # Verify the new chunks before removing old ones, so a failed resume
        # keeps the old chunks and can continue on the next attempt. A listing
        # can lag behind a successful upsert, so retry with bounded backoff.
        final_ids: set[str] = set()
        verify_error: Exception | None = None
        verified = False
        for attempt in range(1, self.verify_attempts + 1):
            report(
                STAGE_VERIFYING,
                0.80 + (((attempt - 1) / self.verify_attempts) * 0.15),
                f"attempt {attempt} of {self.verify_attempts}",
            )
            try:
                listed_ids = set(self.store.list_chunk_ids(document.doc_id))
            except VectorStoreError as exc:
                verify_error = exc
                logger.warning(
                    "Verification attempt %d/%d for '%s' failed: %s",
                    attempt,
                    self.verify_attempts,
                    document.filename,
                    exc,
                )
            else:
                verify_error = None
                final_ids = listed_ids
                if not (current_ids - final_ids):
                    verified = True
                    break
                missing_now = len(current_ids - final_ids)
                logger.info(
                    "Verification attempt %d/%d for '%s': %d of %d chunks visible "
                    "(%d waiting for Pinecone visibility)",
                    attempt,
                    self.verify_attempts,
                    document.filename,
                    len(current_ids & final_ids),
                    len(chunks),
                    missing_now,
                )
            if attempt < self.verify_attempts:
                delay = min(
                    self.verify_max_delay,
                    self.verify_base_delay * (2 ** (attempt - 1)),
                )
                if delay > 0:
                    logger.info(
                        "Retrying Pinecone verification for '%s' in %.1fs",
                        document.filename,
                        delay,
                    )
                    self._sleep(delay)

        if not verified:
            missing = current_ids - final_ids
            verified_count = len(current_ids & final_ids)
            failed_count = len(missing)
            if verify_error is not None and not final_ids:
                raise IngestError(
                    f"Could not verify stored chunks for '{document.filename}' after "
                    f"{self.verify_attempts} verification attempts: {verify_error} "
                    f"{verified_count} of {len(chunks)} chunks are stored and verified; "
                    f"{failed_count} chunks failed verification."
                )
            raise IngestError(
                f"Pinecone is missing {failed_count} of {len(chunks)} chunks for "
                f"'{document.filename}' after {self.verify_attempts} verification attempts. "
                f"{verified_count} of {len(chunks)} chunks are stored and verified; "
                f"{failed_count} chunks failed verification. Already stored chunks are "
                "reused if you index this file again."
            )

        if stale_ids:
            try:
                self.store.delete_chunk_ids(stale_ids)
            except VectorStoreError as exc:
                raise IngestError(
                    f"New chunks for '{document.filename}' were stored, but old chunks "
                    f"could not be removed: {exc}"
                ) from exc

        # Remove older versions with the same file name only after the new
        # chunks are verified, so a failed update keeps the old version.
        try:
            older_versions = [
                doc
                for doc in self.store.list_documents()
                if doc.doc_id != document.doc_id and doc.filename == document.filename
            ]
        except VectorStoreError as exc:
            raise IngestError(
                f"New chunks for '{document.filename}' were stored, but older versions "
                f"could not be checked for removal: {exc}"
            ) from exc
        for old_document in older_versions:
            try:
                self.store.delete_document(old_document.doc_id)
            except VectorStoreError as exc:
                raise IngestError(
                    f"New chunks for '{document.filename}' were stored, but an older "
                    f"version ({old_document.doc_id[:12]}) could not be removed: {exc}"
                ) from exc
            replaced = True

        report(
            STAGE_VERIFYING,
            0.95,
            f"{len(chunks)} of {len(chunks)} chunks verified",
        )
        logger.info(
            "Indexed %s (%s): %d chunks from %d pages, reused=%d, embedded=%d, "
            "removed_stale=%d, removed_old_versions=%d",
            document.filename,
            document.doc_id[:12],
            len(chunks),
            document.page_count,
            already_stored,
            stored_now,
            len(stale_ids),
            len(older_versions),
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

    def ask(
        self,
        question: str,
        history: Sequence[ChatTurn] = (),
        doc_id: str | None = None,
    ) -> Answer:
        """Answer a question from indexed documents.

        When ``doc_id`` is set, retrieval is restricted to that document.
        Embedding, vector store, and generation errors propagate with clear
        messages so the caller can show them.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")

        chunks = list(self.retriever.retrieve(question, doc_id=doc_id))
        if not chunks:
            logger.info("No chunks passed the similarity threshold")
        answer = self.generator.generate(question.strip(), chunks, history)
        # The source list must come from the chunks passed to the model, never
        # from citations written in the model text.
        if not isinstance(answer, Answer):
            return answer
        return Answer(
            text=answer.text,
            sources=collect_sources(chunks) if answer.used_context else [],
            used_context=answer.used_context,
        )

    def stream_answer(
        self,
        question: str,
        history: Sequence[ChatTurn] = (),
        doc_id: str | None = None,
    ) -> AnswerStream:
        """Retrieve chunks and return a stream of answer text chunks.

        Retrieval uses the same settings as ``ask``. When ``doc_id`` is set,
        retrieval is restricted to that document. Callers iterate the result
        to show text as it arrives, then read ``stream.answer`` after the
        iteration completes. Errors during generation propagate as
        ``AnswerGenerationError`` and leave ``stream.answer`` as ``None``.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Please enter a question.")

        chunks = list(self.retriever.retrieve(question, doc_id=doc_id))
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
        self._require_writes_allowed("Document deletion")
        return self.store.delete_document(doc_id)
