"""Helpers for tests: build small PDFs in memory with PyMuPDF."""

from __future__ import annotations

import pymupdf


def make_pdf_bytes(
    pages: list[str],
    title: str | None = None,
    author: str | None = None,
) -> bytes:
    """Create a PDF with one text page per entry in ``pages``."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if title:
        doc.set_metadata({"title": title})
    if author:
        doc.set_metadata({"author": author})
    data = doc.tobytes()
    doc.close()
    return data
