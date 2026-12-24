"""Command-line interface for the Document Intelligence RAG system.

Usage:
    python -m app.main status
    python -m app.main create-index
    python -m app.main ingest path/to/file.pdf [more.pdf ...]
    python -m app.main ask "What is the refund policy?"
    python -m app.main delete DOC_ID
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from app.config import (
    DEMO_ALLOWED_FILENAMES,
    ConfigError,
    Settings,
    load_settings,
)
from app.services.rag_pipeline import IngestError, RagPipeline

logger = logging.getLogger("app.main")


def _blocked_in_demo(settings: Settings, action: str) -> bool:
    if not settings.is_demo:
        return False
    print(
        f"ERROR: '{action}' is disabled in public demo mode. Use local mode for "
        "admin operations. To prepare the read-only demo, run "
        "'APP_MODE=demo python -m app.demo_seed'.",
        file=sys.stderr,
    )
    return True


def _print_index_status(settings: Settings, pipeline: RagPipeline) -> None:
    created = pipeline.ensure_index(create=False)
    logger.info(
        "Index '%s' is ready (created now: %s). Embedding: %s, dimension: %d, namespace: %s.",
        settings.pinecone_index_name,
        created,
        settings.embedding_model,
        settings.embedding_dimension,
        settings.pinecone_namespace,
    )


def cmd_status(settings: Settings, args: argparse.Namespace) -> int:
    pipeline = RagPipeline.from_settings(settings)
    _print_index_status(settings, pipeline)
    documents = pipeline.list_documents()
    if not documents:
        print("No indexed documents.")
        return 0
    print(f"Indexed documents ({len(documents)}):")
    for document in documents:
        pages = ", ".join(str(p) for p in document.pages) or "-"
        print(f"  - {document.filename} | id={document.doc_id[:12]} | chunks={document.chunk_count} | pages={pages}")
    return 0


def cmd_create_index(settings: Settings, args: argparse.Namespace) -> int:
    if _blocked_in_demo(settings, "create-index"):
        return 2
    pipeline = RagPipeline.from_settings(settings)
    created = pipeline.ensure_index(create=True)
    if created:
        print(f"Created Pinecone index '{settings.pinecone_index_name}' with dimension {settings.embedding_dimension}.")
    else:
        print(f"Pinecone index '{settings.pinecone_index_name}' already exists and matches the settings.")
    return 0


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    if _blocked_in_demo(settings, "ingest"):
        return 2
    pipeline = RagPipeline.from_settings(settings)
    pipeline.ensure_index(create=False)
    failed = False
    for file_path in args.files:
        path = Path(file_path)
        try:
            size = path.stat().st_size
        except OSError as exc:
            print(f"ERROR: cannot read '{path}': {exc}", file=sys.stderr)
            failed = True
            continue
        if size > settings.max_file_size_bytes:
            print(
                f"ERROR: '{path.name}' is larger than the limit of "
                f"{settings.max_file_size_mb} MB.",
                file=sys.stderr,
            )
            failed = True
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            print(f"ERROR: cannot read '{path}': {exc}", file=sys.stderr)
            failed = True
            continue
        try:
            result = pipeline.ingest_pdf(data, path.name)
        except IngestError as exc:
            print(f"ERROR: {path.name}: {exc}", file=sys.stderr)
            failed = True
            continue
        replaced = " (replaced previous version)" if result.replaced_existing else ""
        reused = (
            f", reused {result.reused_chunks} already-stored chunks"
            if result.reused_chunks
            else ""
        )
        print(
            f"Indexed '{result.filename}': {result.chunk_count} chunks from "
            f"{result.page_count} pages, id={result.doc_id[:12]}{replaced}{reused}"
        )
    return 1 if failed else 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    pipeline = RagPipeline.from_settings(settings)
    pipeline.ensure_index(create=False)
    if settings.is_demo:
        # Defense in depth: only allowlisted demo documents can enter answers.
        all_documents = pipeline.list_documents()
        demo_documents = [
            document
            for document in all_documents
            if document.filename in DEMO_ALLOWED_FILENAMES
        ]
        unexpected = [
            document
            for document in all_documents
            if document.filename not in DEMO_ALLOWED_FILENAMES
        ]
        if not demo_documents:
            print(
                "ERROR: No approved demo documents are loaded in the demo namespace.",
                file=sys.stderr,
            )
            return 1
        if unexpected and len(demo_documents) > 1:
            names = ", ".join(sorted({document.filename for document in unexpected}))
            print(
                f"ERROR: The demo namespace contains unexpected documents ({names}). "
                "Refusing to answer until they are removed.",
                file=sys.stderr,
            )
            return 1
        if len(demo_documents) == 1:
            answer = pipeline.ask(args.question, doc_id=demo_documents[0].doc_id)
        else:
            answer = pipeline.ask(args.question)
    else:
        answer = pipeline.ask(args.question)
    print(answer.text)
    if answer.sources:
        print("\nSources:")
        for source in answer.sources:
            print(f"  - {source.filename}, page {source.page}")
    return 0


def cmd_delete(settings: Settings, args: argparse.Namespace) -> int:
    if _blocked_in_demo(settings, "delete"):
        return 2
    pipeline = RagPipeline.from_settings(settings)
    pipeline.ensure_index(create=False)
    documents = pipeline.list_documents()
    matches = [d for d in documents if d.doc_id == args.doc_id or d.doc_id.startswith(args.doc_id)]
    if len(matches) != 1:
        if not matches:
            print(f"ERROR: no indexed document matches id '{args.doc_id}'.", file=sys.stderr)
        else:
            print(f"ERROR: id '{args.doc_id}' matches {len(matches)} documents. Give a longer id.", file=sys.stderr)
        return 1
    removed = pipeline.delete_document(matches[0].doc_id)
    print(f"Deleted '{matches[0].filename}' ({matches[0].doc_id[:12]}): {removed} chunks removed.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Document Intelligence RAG command-line tool.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="Check the Pinecone index and list indexed documents.")
    subparsers.add_parser("create-index", help="Create the Pinecone index if it does not exist.")

    ingest_parser = subparsers.add_parser("ingest", help="Upload one or more PDF files.")
    ingest_parser.add_argument("files", nargs="+", help="Paths to PDF files.")

    ask_parser = subparsers.add_parser("ask", help="Ask a question about the indexed documents.")
    ask_parser.add_argument("question", help="The question text.")

    delete_parser = subparsers.add_parser("delete", help="Delete one document by its ID (or ID prefix).")
    delete_parser.add_argument("doc_id", help="Document ID or a unique prefix of it.")
    return parser


COMMANDS = {
    "status": cmd_status,
    "create-index": cmd_create_index,
    "ingest": cmd_ingest,
    "ask": cmd_ask,
    "delete": cmd_delete,
}


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        return COMMANDS[args.command](settings, args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # show a clear message instead of a traceback
        logger.debug("Command failed", exc_info=True)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
