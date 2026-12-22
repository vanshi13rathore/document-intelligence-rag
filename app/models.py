"""Shared data models used across ingestion, retrieval, and generation."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PageText:
    """Text extracted from one PDF page. Page numbers are 1-based."""

    page_number: int
    text: str


@dataclass(frozen=True)
class LoadedDocument:
    """A parsed PDF with page text and document metadata."""

    doc_id: str
    filename: str
    page_count: int
    pages: list[PageText]
    title: str | None = None
    author: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Chunk:
    """A piece of document text with the metadata stored in the vector index."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by similarity search, with its similarity score."""

    chunk_id: str
    doc_id: str
    filename: str
    page: int
    chunk_index: int
    text: str
    score: float


@dataclass(frozen=True)
class IngestResult:
    """Summary of indexing one document."""

    doc_id: str
    filename: str
    page_count: int
    chunk_count: int
    replaced_existing: bool
    reused_chunks: int = 0


@dataclass(frozen=True)
class IndexedDocument:
    """An indexed document shown in the UI document list."""

    doc_id: str
    filename: str
    chunk_count: int
    pages: list[int]


@dataclass(frozen=True)
class ChatTurn:
    """One earlier question and answer pair, used for follow-up questions."""

    question: str
    answer: str


@dataclass(frozen=True)
class SourceReference:
    """A document name and page number shown as a source."""

    filename: str
    page: int


@dataclass(frozen=True)
class Answer:
    """Final answer with its source references."""

    text: str
    sources: list[SourceReference]
    used_context: bool
