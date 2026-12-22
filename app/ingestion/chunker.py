"""Split loaded document text into overlapping chunks."""

from __future__ import annotations

import logging

from app.models import Chunk, LoadedDocument

logger = logging.getLogger(__name__)

# Prefer to break chunks at these boundaries, in this order.
_BREAK_SEPARATORS = ("\n\n", "\n", ". ", " ")


def validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    """Raise ValueError when chunk settings are not usable."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be 0 or greater.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split one page of text into chunks of at most ``chunk_size`` characters.

    Consecutive chunks overlap by roughly ``chunk_overlap`` characters.
    The next chunk always starts inside the previous chunk, so no text is lost.
    """
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    length = len(text)
    start = 0
    min_break = int(chunk_size * 0.6)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            window = text[start:end]
            for separator in _BREAK_SEPARATORS:
                position = window.rfind(separator)
                if position >= min_break:
                    end = start + position + len(separator)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Create chunks for all pages of a document.

    Each chunk keeps the document ID, file name, page number (1-based), and a
    document-wide ``chunk_index``. Chunk IDs are stable for the same file.
    """
    validate_chunk_settings(chunk_size, chunk_overlap)

    chunks: list[Chunk] = []
    doc_prefix = document.doc_id[:16]
    chunk_index = 0

    for page in document.pages:
        for text in _split_text(page.text, chunk_size, chunk_overlap):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_prefix}-p{page.page_number:04d}-c{chunk_index:04d}",
                    doc_id=document.doc_id,
                    filename=document.filename,
                    page=page.page_number,
                    chunk_index=chunk_index,
                    text=text,
                )
            )
            chunk_index += 1

    logger.info("Chunked %s into %d chunks", document.filename, len(chunks))
    return chunks
