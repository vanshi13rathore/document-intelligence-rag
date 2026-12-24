"""Prepare the dedicated public-demo Pinecone namespace with one sample PDF.

Usage:
    APP_MODE=demo python -m app.demo_seed
    APP_MODE=demo python -m app.demo_seed --replace

This command is an explicit admin step. It refuses to run in local mode and
never touches the private ``documents`` namespace.
"""

from __future__ import annotations

import argparse
import sys

from app.config import (
    DEMO_ALLOWED_FILENAMES,
    DEMO_DOCUMENT_FILENAME,
    DEMO_NAMESPACE,
    ConfigError,
    Settings,
    load_settings,
)
from app.demo import build_demo_pdf
from app.services.rag_pipeline import IngestError, RagPipeline


def seed_demo(
    settings: Settings,
    *,
    replace: bool = False,
    pipeline: RagPipeline | None = None,
) -> int:
    """Ensure the demo namespace contains only the authored sample document."""
    if not settings.is_demo:
        print(
            "ERROR: Set APP_MODE=demo before running the demo seeder. "
            "The private documents namespace is never seeded.",
            file=sys.stderr,
        )
        return 2
    if settings.pinecone_namespace != DEMO_NAMESPACE:
        print(
            f"ERROR: The demo seeder only writes to the '{DEMO_NAMESPACE}' namespace.",
            file=sys.stderr,
        )
        return 2

    active_pipeline = pipeline or RagPipeline.from_settings(
        settings, allow_demo_writes=True
    )
    try:
        active_pipeline.ensure_index(create=False)
        documents = active_pipeline.list_documents()
    except Exception as exc:
        print(f"ERROR: Cannot read the demo namespace: {exc}", file=sys.stderr)
        return 1

    unexpected = [
        document
        for document in documents
        if document.filename not in DEMO_ALLOWED_FILENAMES
    ]
    if unexpected:
        names = ", ".join(sorted({document.filename for document in unexpected}))
        print(
            f"ERROR: The '{DEMO_NAMESPACE}' namespace contains unexpected documents "
            f"({names}). Refusing to continue. Remove them with a deliberate admin "
            "step before seeding the public demo.",
            file=sys.stderr,
        )
        return 1

    handbook = next(
        (
            document
            for document in documents
            if document.filename == DEMO_DOCUMENT_FILENAME
        ),
        None,
    )
    if not replace and handbook is not None:
        summary = ", ".join(
            f"{document.filename} ({document.chunk_count} chunks)"
            for document in documents
        )
        print(f"Demo namespace '{DEMO_NAMESPACE}' is already ready: {summary}.")
        return 0

    try:
        result = active_pipeline.ingest_pdf(build_demo_pdf(), DEMO_DOCUMENT_FILENAME)
    except (IngestError, ValueError, PermissionError) as exc:
        print(f"ERROR: Could not seed the demo document: {exc}", file=sys.stderr)
        return 1

    try:
        documents = active_pipeline.list_documents()
    except Exception as exc:
        print(f"ERROR: Could not verify the demo namespace: {exc}", file=sys.stderr)
        return 1
    filenames = {document.filename for document in documents}
    if DEMO_DOCUMENT_FILENAME not in filenames or any(
        filename not in DEMO_ALLOWED_FILENAMES for filename in filenames
    ):
        print(
            f"ERROR: Verification failed. The '{DEMO_NAMESPACE}' namespace does not "
            "contain exactly the approved demo documents.",
            file=sys.stderr,
        )
        return 1
    print(
        f"Prepared demo namespace '{DEMO_NAMESPACE}': {result.filename} "
        f"({result.chunk_count} chunks from {result.page_count} pages, "
        f"id={result.doc_id[:12]})."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the read-only public demo namespace with one sample PDF."
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace the existing demo document with a fresh copy.",
    )
    args = parser.parse_args(argv)
    try:
        settings = load_settings()
        return seed_demo(settings, replace=args.replace)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
