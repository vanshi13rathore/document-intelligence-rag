"""Streamlit interface for the Document Intelligence RAG system.

Run with:  streamlit run streamlit_app.py
"""

from __future__ import annotations

import logging

import streamlit as st

from app.config import Settings, load_settings
from app.models import ChatTurn
from app.services.rag_pipeline import RagPipeline

logger = logging.getLogger(__name__)

st.set_page_config(page_title="Document Intelligence RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Connecting to Gemini and Pinecone...")
def get_resources() -> tuple[Settings, RagPipeline]:
    """Load settings and build the pipeline once per server process."""
    settings = load_settings()
    return settings, RagPipeline.from_settings(settings)


def render_sources(sources: list[tuple[str, int]]) -> None:
    with st.expander(f"Sources ({len(sources)})"):
        for filename, page in sources:
            st.markdown(f"- **{filename}**, page {page}")


def render_sidebar(settings: Settings, pipeline: RagPipeline, index_ready: bool) -> None:
    with st.sidebar:
        st.header("Documents")

        if not index_ready:
            st.error(
                "The Pinecone index is not ready. Create it to start indexing documents."
            )
            if st.button("Create Pinecone index", type="primary", use_container_width=True):
                try:
                    pipeline.ensure_index(create=True)
                except Exception as exc:
                    st.error(f"Could not create the index: {exc}")
                else:
                    st.success("Index created.")
                    st.rerun()
        else:
            st.success(f"Index '{settings.pinecone_index_name}' is ready.")

        st.subheader("Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help=f"Text-based PDFs only. Maximum size: {settings.max_file_size_mb} MB per file. No OCR.",
        )
        if uploaded_files and st.button("Index uploaded files", type="primary", use_container_width=True):
            if not index_ready:
                st.error("Create the Pinecone index first.")
            else:
                for uploaded in uploaded_files:
                    data = uploaded.getvalue()
                    if len(data) > settings.max_file_size_bytes:
                        st.error(
                            f"'{uploaded.name}' is too large. The limit is {settings.max_file_size_mb} MB."
                        )
                        continue
                    with st.spinner(f"Indexing '{uploaded.name}'..."):
                        try:
                            result = pipeline.ingest_pdf(data, uploaded.name)
                        except Exception as exc:
                            st.error(f"'{uploaded.name}': {exc}")
                        else:
                            action = "Replaced" if result.replaced_existing else "Indexed"
                            reused = (
                                f" Reused {result.reused_chunks} already-stored chunks."
                                if result.reused_chunks
                                else ""
                            )
                            st.success(
                                f"{action} '{result.filename}': {result.chunk_count} chunks "
                                f"from {result.page_count} pages.{reused}"
                            )

        st.divider()
        st.subheader("Indexed documents")
        try:
            documents = pipeline.list_documents() if index_ready else []
        except Exception as exc:
            documents = []
            st.error(f"Could not list documents: {exc}")

        if not documents:
            st.caption("No documents indexed yet.")
        for document in documents:
            st.markdown(f"**{document.filename}**")
            pages = ", ".join(str(p) for p in document.pages) or "-"
            st.caption(f"{document.chunk_count} chunks · pages {pages} · id {document.doc_id[:12]}")
            if st.session_state.get("confirm_delete") == document.doc_id:
                st.warning(f"Delete '{document.filename}' and its {document.chunk_count} chunks?")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button("Confirm delete", key=f"confirm_{document.doc_id}"):
                    try:
                        removed = pipeline.delete_document(document.doc_id)
                    except Exception as exc:
                        st.error(f"Could not delete '{document.filename}': {exc}")
                    else:
                        st.session_state.pop("confirm_delete", None)
                        st.toast(f"Deleted '{document.filename}' ({removed} chunks).")
                        st.rerun()
                if cancel_col.button("Cancel", key=f"cancel_{document.doc_id}"):
                    st.session_state.pop("confirm_delete", None)
                    st.rerun()
            elif st.button("Delete", key=f"delete_{document.doc_id}"):
                st.session_state.confirm_delete = document.doc_id
                st.rerun()

        st.divider()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.history = []
            st.rerun()
        st.caption(f"Answer model: {settings.chat_model} · Embeddings: {settings.embedding_model}")


def main() -> None:
    st.title("📄 Document Intelligence RAG")
    st.caption("Upload PDF files, then ask questions. Answers come only from your documents and show their sources.")

    try:
        settings, pipeline = get_resources()
    except Exception as exc:
        st.error(f"Cannot start: {exc}")
        st.info(
            "Copy `.env.example` to `.env`, set `GEMINI_API_KEY` and `PINECONE_API_KEY`, "
            "then reload this page."
        )
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "history" not in st.session_state:
        st.session_state.history = []

    index_ready = False
    index_problem = None
    try:
        info = pipeline.index_status()
        if info is None:
            index_problem = "The Pinecone index does not exist yet."
        else:
            pipeline.ensure_index(create=False)
            index_ready = True
    except Exception as exc:
        index_problem = str(exc)

    render_sidebar(settings, pipeline, index_ready)

    if index_problem and info is not None:
        st.warning(index_problem)

    if not st.session_state.messages:
        if index_ready:
            st.info("Ask a question about your documents in the chat box below.")
        else:
            st.info("Create the Pinecone index and upload a PDF in the sidebar to get started.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input(
        "Ask a question about your documents",
        disabled=not index_ready,
    )
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    try:
        with st.spinner("Searching your documents..."):
            stream = pipeline.stream_answer(question, list(st.session_state.history))
    except Exception as exc:
        st.error(f"Could not answer the question: {exc}")
        return

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        try:
            with answer_placeholder.container():
                streamed_text = st.write_stream(stream) or ""
        except Exception as exc:
            # Keep partial text if any, but do not save an incomplete answer.
            st.error(f"Could not answer the question: {exc}")
            return

        answer = stream.answer
        if answer is None:
            st.error("Could not answer the question: Gemini returned an empty answer. Try again.")
            return

        # Citation sanitization can remove or change text after streaming.
        if streamed_text.strip() != answer.text:
            answer_placeholder.markdown(answer.text)

        sources = [(source.filename, source.page) for source in answer.sources]
        if sources:
            render_sources(sources)

    # Append exactly once, after the stream completes, then rerun to render
    # the saved message. Reruns read session_state and do not call Gemini again.
    st.session_state.messages.append(
        {"role": "assistant", "content": answer.text, "sources": sources}
    )

    max_turns = settings.history_max_turns
    if max_turns > 0:
        st.session_state.history.append(ChatTurn(question=question, answer=answer.text))
        st.session_state.history = st.session_state.history[-max_turns:]
    else:
        st.session_state.history = []
    st.rerun()


main()
