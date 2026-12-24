"""Extract text page by page from PDF files with PyMuPDF."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pymupdf

from app.models import LoadedDocument, PageText

logger = logging.getLogger(__name__)


class PDFLoadError(ValueError):
    """Raised when a PDF cannot be read or has no usable text."""


def compute_doc_id(data: bytes) -> str:
    """Return a stable document ID from the file bytes.

    The same file always gets the same ID, so a new upload replaces the old one.
    """
    return hashlib.sha256(data).hexdigest()


def _clean_metadata(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def load_pdf(data: bytes, filename: str) -> LoadedDocument:
    """Parse PDF bytes and return text for each page.

    Raises:
        PDFLoadError: the file is empty, not a PDF, corrupted, encrypted,
            or has no extractable text (for example a scanned document).
    """
    if not filename.lower().endswith(".pdf"):
        raise PDFLoadError(f"'{filename}' is not a PDF file. Only .pdf files are accepted.")
    if not data:
        raise PDFLoadError(f"'{filename}' is empty.")
    if not data.lstrip()[:5] == b"%PDF-":
        raise PDFLoadError(f"'{filename}' is not a valid PDF file.")

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several low-level error types
        logger.warning("Could not open PDF %s: %s", filename, exc)
        raise PDFLoadError(f"'{filename}' is corrupted or cannot be read as a PDF.") from exc

    try:
        if doc.needs_pass:
            raise PDFLoadError(f"'{filename}' is password protected. Remove the password and upload it again.")
        if doc.page_count == 0:
            raise PDFLoadError(f"'{filename}' has no pages.")

        pages: list[PageText] = []
        empty_pages: list[int] = []
        for index in range(doc.page_count):
            page = doc[index]
            try:
                text = page.get_text("text") or ""
            except Exception as exc:
                logger.warning("Could not read page %d of %s: %s", index + 1, filename, exc)
                empty_pages.append(index + 1)
                continue
            text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if text:
                pages.append(PageText(page_number=index + 1, text=text))
            else:
                empty_pages.append(index + 1)

        if not pages:
            raise PDFLoadError(
                f"'{filename}' has no extractable text. It may be a scanned PDF. "
                "OCR is not supported; upload a PDF with a text layer."
            )

        warnings: list[str] = []
        if empty_pages:
            shown = ", ".join(str(p) for p in empty_pages[:10])
            more = " ..." if len(empty_pages) > 10 else ""
            label = "page" if len(empty_pages) == 1 else "pages"
            warnings.append(
                f"{len(empty_pages)} page(s) had no extractable text ({label} {shown}{more}). "
                "They may contain scanned images."
            )

        metadata = doc.metadata or {}
        loaded = LoadedDocument(
            doc_id=compute_doc_id(data),
            filename=Path(filename).name,
            page_count=doc.page_count,
            pages=pages,
            title=_clean_metadata(metadata.get("title")),
            author=_clean_metadata(metadata.get("author")),
            warnings=warnings,
        )
        logger.info("Loaded %s: %d pages, %d with text", loaded.filename, loaded.page_count, len(pages))
        return loaded
    finally:
        doc.close()


def _size_limit_message(path: Path, max_bytes: int) -> str:
    limit_mb = max_bytes / (1024 * 1024)
    return (
        f"'{path.name}' is larger than the file size limit of "
        f"{limit_mb:g} MB."
    )


def load_pdf_file(path: str | Path, *, max_bytes: int | None = None) -> LoadedDocument:
    """Load a PDF from a file path, checking its size before reading it."""
    path = Path(path)
    if max_bytes is not None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be greater than 0.")
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise PDFLoadError(f"Cannot read file '{path}': {exc}") from exc
        if size > max_bytes:
            raise PDFLoadError(_size_limit_message(path, max_bytes))
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise PDFLoadError(f"Cannot read file '{path}': {exc}") from exc
    if max_bytes is not None and len(data) > max_bytes:
        raise PDFLoadError(_size_limit_message(path, max_bytes))
    return load_pdf(data, path.name)
