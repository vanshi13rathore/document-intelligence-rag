"""Tests for PDF text extraction."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from app.ingestion.pdf_loader import (
    PDFLoadError,
    compute_doc_id,
    load_pdf,
    load_pdf_file,
)
from tests.helpers import make_pdf_bytes


def test_extracts_text_page_by_page():
    data = make_pdf_bytes(["First page text", "Second page text"], title="My Report", author="Ada Lovelace")

    doc = load_pdf(data, "report.pdf")

    assert doc.page_count == 2
    assert doc.filename == "report.pdf"
    assert doc.title == "My Report"
    assert doc.author == "Ada Lovelace"
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "First page text" in doc.pages[0].text
    assert "Second page text" in doc.pages[1].text
    assert doc.warnings == []


def test_doc_id_is_stable_and_depends_on_bytes():
    data = make_pdf_bytes(["Same content"])
    other = make_pdf_bytes(["Other content"])

    assert load_pdf(data, "a.pdf").doc_id == compute_doc_id(data)
    assert compute_doc_id(data) != compute_doc_id(other)


def test_skips_blank_pages_and_warns():
    data = make_pdf_bytes(["Only text on page one", "", "Text on page three"])

    doc = load_pdf(data, "mixed.pdf")

    assert doc.page_count == 3
    assert [p.page_number for p in doc.pages] == [1, 3]
    assert len(doc.warnings) == 1
    assert "page 2" in doc.warnings[0]


def test_scanned_pdf_without_text_is_rejected():
    data = make_pdf_bytes(["", ""])

    with pytest.raises(PDFLoadError, match="no extractable text"):
        load_pdf(data, "scan.pdf")


def test_empty_file_is_rejected():
    with pytest.raises(PDFLoadError, match="empty"):
        load_pdf(b"", "empty.pdf")


def test_non_pdf_bytes_are_rejected():
    with pytest.raises(PDFLoadError, match="not a valid PDF"):
        load_pdf(b"hello world, not a pdf", "fake.pdf")


def test_corrupted_pdf_is_rejected():
    with pytest.raises(PDFLoadError, match="corrupted|cannot be read"):
        load_pdf(b"%PDF-1.7\n this is broken", "broken.pdf")


def test_wrong_extension_is_rejected():
    data = make_pdf_bytes(["Text"])

    with pytest.raises(PDFLoadError, match="not a PDF"):
        load_pdf(data, "notes.txt")


def test_load_pdf_file_checks_size_before_reading(tmp_path, monkeypatch):
    path = tmp_path / "big.pdf"
    path.write_bytes(b"%PDF-1.7\n" + b"x" * 100)

    def fail_read(_self):
        raise AssertionError("read_bytes must not be called for an oversized file")

    monkeypatch.setattr(Path, "read_bytes", fail_read)
    with pytest.raises(PDFLoadError, match="file size limit"):
        load_pdf_file(path, max_bytes=10)
    with pytest.raises(ValueError, match="max_bytes"):
        load_pdf_file(path, max_bytes=0)


def test_load_pdf_file_reads_valid_pdf(tmp_path):
    path = tmp_path / "report.pdf"
    path.write_bytes(make_pdf_bytes(["File path text"]))

    document = load_pdf_file(path, max_bytes=1024 * 1024)

    assert document.filename == "report.pdf"
    assert "File path text" in document.pages[0].text


def test_encrypted_pdf_is_rejected():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Secret text")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="user", owner_pw="owner")
    doc.close()

    with pytest.raises(PDFLoadError, match="password protected"):
        load_pdf(data, "locked.pdf")
