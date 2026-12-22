"""Tests for text chunking."""

from __future__ import annotations

import pytest

from app.ingestion.chunker import chunk_document
from app.models import LoadedDocument, PageText


def make_document(pages: list[str], filename: str = "doc.pdf") -> LoadedDocument:
    return LoadedDocument(
        doc_id="a" * 64,
        filename=filename,
        page_count=len(pages),
        pages=[PageText(page_number=i + 1, text=t) for i, t in enumerate(pages)],
    )


def test_short_text_gives_one_chunk_per_page():
    doc = make_document(["Short page one.", "Short page two."])

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)

    assert len(chunks) == 2
    assert chunks[0].page == 1
    assert chunks[1].page == 2


def test_long_text_respects_chunk_size_and_keeps_all_words():
    words = [f"word{i}" for i in range(400)]
    text = " ".join(words)
    doc = make_document([text])

    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=60)

    assert len(chunks) > 3
    assert all(len(c.text) <= 300 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    for word in words:
        assert word in joined


def test_consecutive_chunks_overlap():
    words = [f"word{i}" for i in range(300)]
    doc = make_document([" ".join(words)])

    chunks = chunk_document(doc, chunk_size=250, chunk_overlap=50)

    assert len(chunks) > 2
    for previous, current in zip(chunks, chunks[1:]):
        # The current chunk starts inside the previous chunk.
        assert current.text[:20] in previous.text
        assert previous.text[-20:] in current.text


def test_metadata_is_preserved():
    doc = make_document(["Page one text", "Page two text"], filename="handbook.pdf")

    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=10)

    for chunk in chunks:
        assert chunk.doc_id == doc.doc_id
        assert chunk.filename == "handbook.pdf"
    assert [c.page for c in chunks] == [1, 2]
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_chunk_ids_are_unique_and_stable():
    doc = make_document(["Alpha " * 200, "Beta " * 200])

    first = chunk_document(doc, chunk_size=200, chunk_overlap=40)
    second = chunk_document(doc, chunk_size=200, chunk_overlap=40)

    ids = [c.chunk_id for c in first]
    assert len(ids) == len(set(ids))
    assert ids == [c.chunk_id for c in second]
    assert all(c.chunk_id.startswith("a" * 16) for c in first)


def test_empty_document_gives_no_chunks():
    doc = LoadedDocument(doc_id="b" * 64, filename="empty.pdf", page_count=1, pages=[])

    assert chunk_document(doc, chunk_size=100, chunk_overlap=10) == []


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-5, 0), (100, -1), (100, 100), (100, 150)],
)
def test_invalid_settings_raise(chunk_size, chunk_overlap):
    doc = make_document(["Some text"])

    with pytest.raises(ValueError):
        chunk_document(doc, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
