"""Streamlit integration tests with fake pipelines and fake API clients."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import pytest
import streamlit as st
from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

import app.config as config
from app.embeddings.embedder import GeminiEmbedder, RateLimiter
from app.models import Answer, ChatTurn, IndexedDocument, IngestResult, SourceReference
from app.retrieval.retriever import Retriever
from app.services.rag_pipeline import RagPipeline
from tests.helpers import make_pdf_bytes

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"

API_ERROR_429_DAILY_19H = genai_errors.APIError(
    429,
    {
        "error": {
            "code": 429,
            "message": (
                "Resource exhausted. Quota exceeded for metric: embedding requests per day. "
                "Please retry in 19h21m."
            ),
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "70649s",
                }
            ],
        }
    },
)


@pytest.fixture(autouse=True)
def clear_resource_cache():
    """Each test gets a fresh cached pipeline in the Streamlit app process."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


class FakeStream:
    def __init__(self):
        self.answer = None
        self.iterations = 0

    def __iter__(self):
        self.iterations += 1
        yield "Hello "
        yield "world [wrong.pdf, page 9]."
        # The UI must replace the raw streamed text with this sanitized answer.
        self.answer = Answer(
            text="Hello world [handbook.pdf, page 1].",
            sources=[SourceReference(filename="handbook.pdf", page=1)],
            used_context=True,
        )


class FakePipeline:
    def __init__(
        self,
        documents=None,
        ingest_error=None,
        delete_error=None,
        ingest_errors=None,
    ):
        self.calls = []
        self.streams = []
        self.ingest_calls = []
        self.delete_calls = []
        self.ingest_error = ingest_error
        self.ingest_errors = dict(ingest_errors or {})
        self.delete_error = delete_error
        self.reported_stages = []
        self.list_calls = 0
        self.index_checks = 0
        self.documents = list(documents or [])

    def index_status(self):
        self.index_checks += 1
        return {"name": "test-index"}

    def ensure_index(self, create=False):
        return False

    def list_documents(self):
        self.list_calls += 1
        return list(self.documents)

    def ingest_pdf(self, data, filename, on_progress=None):
        self.ingest_calls.append((filename, len(data)))
        if on_progress is not None:
            for stage, fraction in (
                ("Extracting", 0.1),
                ("Chunking", 0.2),
                ("Embedding", 0.5),
                ("Storing in Pinecone", 0.7),
                ("Verifying", 0.9),
            ):
                on_progress(stage, fraction, "step")
                self.reported_stages.append(stage)
        error = self.ingest_errors.get(filename) or self.ingest_error
        if error is not None:
            raise error
        return IngestResult(
            doc_id="a" * 64,
            filename=filename,
            page_count=1,
            chunk_count=1,
            replaced_existing=False,
        )

    def delete_document(self, doc_id):
        self.delete_calls.append(doc_id)
        if self.delete_error is not None:
            raise self.delete_error
        before = len(self.documents)
        self.documents = [doc for doc in self.documents if doc.doc_id != doc_id]
        return before - len(self.documents)

    def stream_answer(self, question, history=(), doc_id=None):
        self.calls.append(
            {"question": question, "history": list(history), "doc_id": doc_id}
        )
        stream = FakeStream()
        self.streams.append(stream)
        return stream


def make_settings(**overrides):
    settings = replace(
        config.load_settings(env_file=None),
        pinecone_index_name="test-index",
        gemini_api_key="dummy-key",
        pinecone_api_key="dummy-key",
        history_max_turns=3,
    )
    return replace(settings, **overrides) if overrides else settings


def install_pipeline(monkeypatch, pipeline, settings=None):
    settings = settings or make_settings()
    monkeypatch.setattr(config, "load_settings", lambda *args, **kwargs: settings)
    monkeypatch.setattr(
        RagPipeline,
        "from_settings",
        classmethod(lambda cls, loaded_settings, **kwargs: pipeline),
    )
    return settings


def make_demo_settings():
    return make_settings(
        app_mode="demo",
        pinecone_namespace=config.DEMO_NAMESPACE,
    )


def send_question(app, question: str) -> None:
    box = next(
        box
        for box in app.text_input
        if box.label == "Ask a question about your documents"
    )
    box.set_value(question)
    next(button for button in app.button if button.label == "Send").click().run()


def test_streamlit_streams_answer_once_with_sources_and_history(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []
    assert fake_pipeline.calls == []
    assert fake_pipeline.ingest_calls == []

    send_question(app, "What is the refund policy?")
    assert list(app.exception) == []

    assert len(app.chat_message) == 2
    assert app.chat_message[0].markdown[0].value == "What is the refund policy?"
    assert app.chat_message[1].markdown[0].value == "Hello world [handbook.pdf, page 1]."
    assert "wrong.pdf" not in app.chat_message[1].markdown[0].value
    assert len(app.expander) == 1
    assert app.expander[0].label == "Sources (1)"
    assert "handbook.pdf" in app.expander[0].markdown[0].value

    # One stream_answer call and one iteration despite the internal rerun.
    assert len(fake_pipeline.calls) == 1
    assert len(fake_pipeline.streams) == 1
    assert fake_pipeline.streams[0].iterations == 1

    # A plain rerun must not submit the same question again or duplicate history.
    app.run()
    assert list(app.exception) == []
    assert len(app.chat_message) == 2
    assert len(fake_pipeline.calls) == 1
    assert len(fake_pipeline.streams) == 1
    assert fake_pipeline.streams[0].iterations == 1
    assert len(app.session_state["history"]) == 1

    send_question(app, "And what about shipping?")
    assert list(app.exception) == []
    assert len(app.chat_message) == 4
    assert len(fake_pipeline.calls) == 2
    assert len(fake_pipeline.streams) == 2
    assert fake_pipeline.streams[1].iterations == 1
    history = fake_pipeline.calls[1]["history"]
    assert len(history) == 1
    assert history[0].question == "What is the refund policy?"
    assert history[0].answer == "Hello world [handbook.pdf, page 1]."
    assert "dummy-key" not in app.chat_message[1].markdown[0].value


def test_streamlit_renders_answer_progressively(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)
    original_write_stream = st.write_stream
    recorded = []

    def recording_write_stream(stream, *args, **kwargs):
        def wrapped():
            for piece in stream:
                recorded.append((time.monotonic(), piece))
                yield piece

        return original_write_stream(wrapped(), *args, **kwargs)

    monkeypatch.setattr(st, "write_stream", recording_write_stream)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    send_question(app, "What is the refund policy?")
    assert list(app.exception) == []

    assert "".join(piece for _, piece in recorded) == "Hello world [wrong.pdf, page 9]."
    # Two raw Gemini chunks are split into several visible pieces.
    assert len(recorded) > 2
    # The pieces reach Streamlit over time instead of in one burst.
    assert recorded[-1][0] - recorded[0][0] >= 0.05


def test_open_dashboard_list_documents_and_render_chat_make_no_requests(monkeypatch):
    document = IndexedDocument(
        doc_id="a" * 64,
        filename="handbook.pdf",
        chunk_count=2,
        pages=[1, 2],
    )
    fake_pipeline = FakePipeline(documents=[document])
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []
    assert fake_pipeline.index_checks == 1
    assert fake_pipeline.list_calls == 1
    assert fake_pipeline.calls == []
    assert fake_pipeline.ingest_calls == []
    assert any("handbook.pdf" in block.value for block in app.markdown)

    # A plain browser rerun only repeats read-only dashboard calls.
    app.run()
    assert list(app.exception) == []
    assert fake_pipeline.index_checks == 2
    assert fake_pipeline.list_calls == 2
    assert fake_pipeline.calls == []
    assert fake_pipeline.ingest_calls == []

    # Render saved chat messages in the session: still no answer or ingest calls.
    app.session_state["messages"] = [
        {"role": "user", "content": "Old question?"},
        {
            "role": "assistant",
            "content": "Old answer [handbook.pdf, page 1].",
            "sources": [("handbook.pdf", 1)],
        },
    ]
    app.run()
    assert list(app.exception) == []
    assert len(app.chat_message) == 2
    assert app.chat_message[1].markdown[0].value == "Old answer [handbook.pdf, page 1]."
    assert len(app.expander) == 1
    assert fake_pipeline.calls == []
    assert fake_pipeline.ingest_calls == []


def test_upload_progress_reports_stages_completes_and_refreshes_documents(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)
    pdf = make_pdf_bytes(["Refunds are available within 30 days."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.file_uploader[0].set_value(
        [("handbook.pdf", pdf, "application/pdf")]
    ).run()
    assert any("Upload selected: handbook.pdf" in caption.value for caption in app.caption)

    list_calls_before = fake_pipeline.list_calls
    next(button for button in app.button if button.label == "Index uploaded files").click().run()

    assert list(app.exception) == []
    assert fake_pipeline.reported_stages == [
        "Extracting",
        "Chunking",
        "Embedding",
        "Storing in Pinecone",
        "Verifying",
    ]
    assert len(app.progress) == 1
    assert app.progress[0].value == 100
    assert "Completed" in app.progress[0].text
    assert any("1 of 1 chunks indexed, 0 failed" in item.value for item in app.success)
    # Initial dashboard load plus refresh after successful indexing.
    assert fake_pipeline.list_calls == list_calls_before + 2


def test_failed_upload_shows_failed_state_without_full_progress_or_stats_refresh(monkeypatch):
    fake_pipeline = FakePipeline(
        ingest_error=RuntimeError(
            "Pinecone stored 0 of 1 chunks (1 failed). 0 of 1 chunks are stored; "
            "1 chunks failed. Index this file again to resume."
        )
    )
    install_pipeline(monkeypatch, fake_pipeline)
    pdf = make_pdf_bytes(["Refunds are available within 30 days."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.file_uploader[0].set_value(
        [("resume.pdf", pdf, "application/pdf")]
    ).run()
    list_calls_before = fake_pipeline.list_calls
    next(button for button in app.button if button.label == "Index uploaded files").click().run()

    assert list(app.exception) == []
    assert len(app.progress) == 1
    assert app.progress[0].value < 100
    assert "Failed" in app.progress[0].text
    assert any("Pinecone stored 0 of 1 chunks" in error.value for error in app.error)
    # No extra document fetch after a failed upload.
    assert fake_pipeline.list_calls == list_calls_before + 1
    # The failed selection stays available for a deliberate retry or removal.
    assert app.file_uploader[0].value
    assert any(button.label == "Remove selected files" for button in app.button)


def test_partial_upload_failure_shows_partial_state_and_refreshes_documents(monkeypatch):
    fake_pipeline = FakePipeline(
        ingest_errors={
            "bad.pdf": RuntimeError(
                "Pinecone stored 0 of 1 chunks (1 failed). 0 of 1 chunks are stored; "
                "1 chunks failed."
            )
        }
    )
    install_pipeline(monkeypatch, fake_pipeline)
    pdf = make_pdf_bytes(["Refunds are available within 30 days."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.file_uploader[0].set_value(
        [
            ("good.pdf", pdf, "application/pdf"),
            ("bad.pdf", pdf, "application/pdf"),
        ]
    ).run()
    list_calls_before = fake_pipeline.list_calls
    next(button for button in app.button if button.label == "Index uploaded files").click().run()

    assert list(app.exception) == []
    assert app.progress[0].value < 100
    assert "Partially completed" in app.progress[0].text
    assert "1 of 2 file(s) indexed" in app.progress[0].text
    assert any("Indexed 'good.pdf'" in item.value for item in app.success)
    assert any("'bad.pdf':" in error.value for error in app.error)
    # One dashboard load plus one refresh after the successful file.
    assert fake_pipeline.list_calls == list_calls_before + 2


def test_failed_upload_can_be_retried_then_removed(monkeypatch):
    fake_pipeline = FakePipeline(ingest_error=RuntimeError("temporary failure"))
    install_pipeline(monkeypatch, fake_pipeline)
    pdf = make_pdf_bytes(["Refunds are available within 30 days."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.file_uploader[0].set_value(
        [("handbook.pdf", pdf, "application/pdf")]
    ).run()
    next(button for button in app.button if button.label == "Index uploaded files").click().run()
    assert app.progress[0].value < 100
    assert "Failed" in app.progress[0].text

    # Deliberate retry without uploading again.
    fake_pipeline.ingest_error = None
    next(button for button in app.button if button.label == "Index uploaded files").click().run()
    assert list(app.exception) == []
    assert app.progress[0].value == 100
    assert "Completed" in app.progress[0].text
    assert fake_pipeline.ingest_calls == [
        ("handbook.pdf", len(pdf)),
        ("handbook.pdf", len(pdf)),
    ]

    # Remove the selected file to replace the failed upload.
    next(button for button in app.button if button.label == "Remove selected files").click().run()
    assert list(app.exception) == []
    assert not app.file_uploader[0].value
    assert not any(button.label == "Index uploaded files" for button in app.button)


def test_demo_mode_hides_admin_controls_and_scopes_chat_to_demo_handbook(monkeypatch):
    demo_document = IndexedDocument(
        doc_id="d" * 64,
        filename=config.DEMO_DOCUMENT_FILENAME,
        chunk_count=3,
        pages=[1, 2, 3],
    )
    personal_document = IndexedDocument(
        doc_id="p" * 64,
        filename="resume.pdf",
        chunk_count=5,
        pages=[1],
    )
    fake_pipeline = FakePipeline(documents=[personal_document, demo_document])
    install_pipeline(monkeypatch, fake_pipeline, make_demo_settings())

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()

    assert list(app.exception) == []
    assert len(app.file_uploader) == 0
    labels = [button.label for button in app.button]
    for forbidden in (
        "Upload a PDF",
        "Index uploaded files",
        "Delete",
        "Confirm delete",
        "Create Pinecone index",
    ):
        assert forbidden not in labels
    rendered = "\n".join(block.value for block in app.markdown)
    sidebar = "\n".join(block.value for block in app.sidebar.markdown)
    assert config.DEMO_DOCUMENT_FILENAME in rendered
    assert config.DEMO_DOCUMENT_FILENAME in sidebar
    assert "resume.pdf" not in rendered
    assert "resume.pdf" not in sidebar
    assert "Ask questions about the demo documents" in rendered
    assert any(box.label == "Chat with" for box in app.selectbox)

    send_question(app, "What are the library opening hours?")
    assert list(app.exception) == []
    assert len(fake_pipeline.calls) == 1
    assert fake_pipeline.calls[0]["doc_id"] == "d" * 64
    assert fake_pipeline.ingest_calls == []
    assert fake_pipeline.delete_calls == []


def test_demo_mode_lists_approved_study_documents_and_allows_scope_choice(monkeypatch):
    documents = [
        IndexedDocument("o" * 64, "os.pdf", 1000, list(range(3, 332))),
        IndexedDocument("s" * 64, "sample.pdf", 226, list(range(1, 113))),
        IndexedDocument("d" * 64, config.DEMO_DOCUMENT_FILENAME, 3, [1, 2, 3]),
        IndexedDocument("p" * 64, "resume.pdf", 5, [1]),
    ]
    fake_pipeline = FakePipeline(documents=documents)
    install_pipeline(monkeypatch, fake_pipeline, make_demo_settings())

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []
    rendered = "\n".join(block.value for block in app.markdown)
    sidebar = "\n".join(block.value for block in app.sidebar.markdown)
    for filename in ("os.pdf", "sample.pdf", config.DEMO_DOCUMENT_FILENAME):
        assert filename in rendered
        assert filename in sidebar
    assert "resume.pdf" not in rendered
    assert "resume.pdf" not in sidebar
    scope = next(box for box in app.selectbox if box.label == "Chat with")
    assert scope.options == [f"{config.DEMO_DOCUMENT_FILENAME} (dddddddd)", "os.pdf (oooooooo)", "sample.pdf (ssssssss)"]

    scope.select("sample.pdf (ssssssss)").run()
    send_question(app, "Explain linked lists.")
    assert list(app.exception) == []
    assert fake_pipeline.calls[-1]["doc_id"] == "s" * 64
    assert len(app.file_uploader) == 0
    assert not any(button.label == "Delete" for button in app.button)


def test_demo_mode_index_error_shows_no_admin_controls(monkeypatch):
    class BrokenIndexPipeline(FakePipeline):
        def index_status(self):
            raise RuntimeError("Pinecone unreachable")

    fake_pipeline = BrokenIndexPipeline()
    install_pipeline(monkeypatch, fake_pipeline, make_demo_settings())
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()

    assert list(app.exception) == []
    assert any(
        "The public demo is not ready yet" in error.value for error in app.error
    )
    assert len(app.file_uploader) == 0
    assert not any(button.label == "Create Pinecone index" for button in app.button)
    rendered = "\n".join(block.value for block in app.markdown)
    assert "Ask questions about the demo documents" in rendered


def test_chat_message_css_forces_readable_dark_text():
    source = APP_PATH.read_text()
    assert "color-scheme: light;" in source
    assert '[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"]' in source
    assert "color: var(--di-text) !important;" in source
    assert "[data-testid=\"stChatMessage\"] [data-testid=\"stExpander\"] [data-testid=\"stMarkdownContainer\"]" in source
    assert "[data-testid=\"stChatMessage\"] [data-testid=\"stCaptionContainer\"]" in source
    # Expander headers must stay light in dark browser themes. Streamlit uses a
    # dark header background there, which hides the forced dark label text.
    assert "[data-testid=\"stExpander\"] summary {" in source
    assert "background-color: var(--di-surface) !important;" in source
    assert "[data-testid=\"stExpander\"] summary p," in source


def test_uploaded_file_ingests_only_after_button_click_and_not_on_rerun(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)
    pdf = make_pdf_bytes(["Refunds are available within 30 days."])

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []

    # Uploading a file alone must not index or embed it.
    app.file_uploader[0].set_value(
        [("handbook.pdf", pdf, "application/pdf")]
    ).run()
    assert list(app.exception) == []
    assert fake_pipeline.ingest_calls == []
    assert fake_pipeline.calls == []

    index_button = next(
        button for button in app.button if button.label == "Index uploaded files"
    )
    index_button.click().run()
    assert list(app.exception) == []
    assert fake_pipeline.ingest_calls == [("handbook.pdf", len(pdf))]

    # The uploaded file stays in the widget, but later reruns must not re-ingest it.
    app.run()
    assert list(app.exception) == []
    assert fake_pipeline.ingest_calls == [("handbook.pdf", len(pdf))]
    assert fake_pipeline.calls == []


class FakeTimeline:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class QuotaModels:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def embed_content(self, *, model, contents, config):
        self.calls += 1
        raise self.error


class QuotaClient:
    def __init__(self, models):
        self.models = models


class QuotaStore:
    def describe_index(self):
        return {"name": "test-index"}

    def ensure_ready(self, create=False):
        return False

    def list_documents(self):
        return []

    def query(self, vector, top_k, min_score=None):
        raise AssertionError("Pinecone query must not run when embedding fails")


class NoGenerator:
    def stream(self, *args, **kwargs):
        raise AssertionError("answer generation must not start when embedding fails")

    def generate(self, *args, **kwargs):
        raise AssertionError("answer generation must not start when embedding fails")


def test_daily_quota_error_is_shown_immediately_without_retry_or_sleep(monkeypatch):
    timeline = FakeTimeline()
    models = QuotaModels(API_ERROR_429_DAILY_19H)
    embedder = GeminiEmbedder(
        api_key="dummy-key",
        model="gemini-embedding-001",
        dimension=768,
        client=QuotaClient(models),
        max_retries=5,
        retry_delay_margin=0,
        rate_limiter=RateLimiter(100, clock=timeline.clock, sleep=timeline.sleep),
    )
    store = QuotaStore()
    retriever = Retriever(embedder, store, top_k=2, min_score=0.35)
    pipeline = RagPipeline(make_settings(), embedder, store, retriever, NoGenerator())
    install_pipeline(monkeypatch, pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=10)
    app.run()
    assert list(app.exception) == []

    send_question(app, "What is the refund policy?")
    assert list(app.exception) == []

    # The 19-hour RetryInfo wait is not slept. The error is shown at once.
    assert models.calls == 1
    assert timeline.sleeps == []
    assert len(app.error) == 1
    message = app.error[0].value
    assert "Could not answer the question:" in message
    assert "19.6 hours" in message
    assert "quota" in message.lower()
    assert len(app.chat_message) == 1
    assert app.session_state["history"] == []


def test_dashboard_shows_real_stats_recent_documents_and_examples(monkeypatch):
    documents = [
        IndexedDocument(
            doc_id="a" * 64,
            filename="handbook.pdf",
            chunk_count=2,
            pages=[1, 2],
        ),
        IndexedDocument(
            doc_id="b" * 64,
            filename="notes.pdf",
            chunk_count=3,
            pages=[1, 2, 3, 4],
        ),
    ]
    fake_pipeline = FakePipeline(documents=documents)
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()

    assert list(app.exception) == []
    rendered = "\n".join(block.value for block in app.markdown)
    assert "Welcome to your document workspace" in rendered
    assert "di-stat-value\">2<" in rendered
    assert "di-stat-value\">5<" in rendered
    assert "di-stat-value\">6<" in rendered
    assert "handbook.pdf" in rendered
    assert "notes.pdf" in rendered
    assert any(
        uploader.label == "Upload a PDF" for uploader in app.file_uploader
    )
    assert not any(button.label == "Upload a PDF" for button in app.button)
    assert any(
        button.label == "What are the key points in these documents?"
        for button in app.button
    )
    assert fake_pipeline.calls == []


def test_document_search_filters_sidebar_library(monkeypatch):
    documents = [
        IndexedDocument(doc_id="a" * 64, filename="handbook.pdf", chunk_count=2, pages=[1, 2]),
        IndexedDocument(doc_id="b" * 64, filename="invoice.pdf", chunk_count=1, pages=[1]),
    ]
    fake_pipeline = FakePipeline(documents=documents)
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    search = next(box for box in app.text_input if box.label == "Search documents")
    search.set_value("invoice").run()

    assert list(app.exception) == []
    sidebar_markdown = "\n".join(block.value for block in app.sidebar.markdown)
    assert "invoice.pdf" in sidebar_markdown
    assert "handbook.pdf" not in sidebar_markdown
    assert fake_pipeline.calls == []

    next(box for box in app.text_input if box.label == "Search documents").set_value(
        "no-such-file"
    ).run()
    assert list(app.exception) == []
    assert any("No documents match your search." in c.value for c in app.caption)


def test_chat_scope_selector_defaults_to_all_and_scopes_to_one_pdf(monkeypatch):
    documents = [
        IndexedDocument(
            doc_id="a" * 64, filename="handbook.pdf", chunk_count=2, pages=[1, 2]
        ),
        IndexedDocument(
            doc_id="b" * 64, filename="invoice.pdf", chunk_count=1, pages=[1]
        ),
    ]
    fake_pipeline = FakePipeline(documents=documents)
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []

    scope = next(box for box in app.selectbox if box.label == "Chat with")
    assert scope.value == "__all__"
    assert list(scope.options) == [
        "All Documents",
        "handbook.pdf (aaaaaaaa)",
        "invoice.pdf (bbbbbbbb)",
    ]

    send_question(app, "What is the refund policy?")
    assert fake_pipeline.calls[0]["doc_id"] is None

    scope = next(box for box in app.selectbox if box.label == "Chat with")
    scope.set_value("a" * 64).run()
    assert list(app.exception) == []
    assert scope.value == "a" * 64

    assert app.session_state["history"] == []

    send_question(app, "And what about shipping?")
    assert fake_pipeline.calls[1]["doc_id"] == "a" * 64
    assert fake_pipeline.calls[0]["doc_id"] is None
    # Switching scope clears the model history so another PDF's earlier
    # answer cannot enter the selected document's answer context.
    assert fake_pipeline.calls[1]["history"] == []
    assert len(app.session_state["history"]) == 1
    assert all(turn.question == "And what about shipping?" for turn in app.session_state["history"])



def test_delete_cancel_keeps_document_and_closes_confirmation(monkeypatch):
    document = IndexedDocument(
        doc_id="a" * 64,
        filename="handbook.pdf",
        chunk_count=2,
        pages=[1, 2],
    )
    fake_pipeline = FakePipeline(documents=[document])
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    next(button for button in app.button if button.label == "Delete").click().run()
    assert any(button.label == "Cancel" for button in app.button)

    next(button for button in app.button if button.label == "Cancel").click().run()

    assert list(app.exception) == []
    assert fake_pipeline.delete_calls == []
    assert fake_pipeline.documents == [document]
    assert not any(button.label == "Confirm delete" for button in app.button)
    assert any(button.label == "Delete" for button in app.button)
    rendered = "\n".join(block.value for block in app.sidebar.markdown)
    assert "handbook.pdf" in rendered


def test_deleting_active_pdf_resets_chat_scope_to_all_documents(monkeypatch):
    documents = [
        IndexedDocument(
            doc_id="a" * 64, filename="handbook.pdf", chunk_count=2, pages=[1, 2]
        ),
        IndexedDocument(
            doc_id="b" * 64, filename="invoice.pdf", chunk_count=1, pages=[1]
        ),
    ]
    fake_pipeline = FakePipeline(documents=documents)
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    scope = next(box for box in app.selectbox if box.label == "Chat with")
    scope.set_value("a" * 64).run()
    assert scope.value == "a" * 64

    next(
        button for button in app.button if button.key == f"delete_{'a' * 64}"
    ).click().run()
    next(
        button for button in app.button if button.key == f"confirm_{'a' * 64}"
    ).click().run()

    assert list(app.exception) == []
    assert fake_pipeline.delete_calls == ["a" * 64]
    assert [doc.doc_id for doc in fake_pipeline.documents] == ["b" * 64]
    scope = next(box for box in app.selectbox if box.label == "Chat with")
    assert scope.value == "__all__"
    assert list(scope.options) == ["All Documents", "invoice.pdf (bbbbbbbb)"]


def test_delete_requires_confirmation_and_handles_errors(monkeypatch):
    document = IndexedDocument(
        doc_id="a" * 64,
        filename="handbook.pdf",
        chunk_count=2,
        pages=[1, 2],
    )
    fake_pipeline = FakePipeline(documents=[document])
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    next(button for button in app.button if button.label == "Delete").click().run()
    assert list(app.exception) == []
    assert fake_pipeline.delete_calls == []
    assert any(button.label == "Confirm delete" for button in app.button)

    next(button for button in app.button if button.label == "Confirm delete").click().run()
    assert list(app.exception) == []
    assert fake_pipeline.delete_calls == ["a" * 64]
    assert fake_pipeline.documents == []


@pytest.mark.parametrize(
    "making_pipeline",
    [
        lambda: FakePipeline(
            delete_error=RuntimeError("delete unavailable")
        ),
        lambda: FakePipeline(ingest_error=RuntimeError("embedding quota")),
    ],
)
def test_document_management_errors_are_visible(monkeypatch, making_pipeline):
    document = IndexedDocument(
        doc_id="a" * 64,
        filename="handbook.pdf",
        chunk_count=2,
        pages=[1, 2],
    )
    fake_pipeline = making_pipeline()
    if fake_pipeline.delete_error is not None:
        fake_pipeline.documents = [document]
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    if fake_pipeline.delete_error is not None:
        next(button for button in app.button if button.label == "Delete").click().run()
        next(button for button in app.button if button.label == "Confirm delete").click().run()
        expected = "Could not delete 'handbook.pdf': delete unavailable"
    else:
        pdf = make_pdf_bytes(["Refunds are available within 30 days."])
        app.file_uploader[0].set_value(
            [("handbook.pdf", pdf, "application/pdf")]
        ).run()
        next(
            button for button in app.button if button.label == "Index uploaded files"
        ).click().run()
        expected = "'handbook.pdf': embedding quota"

    assert list(app.exception) == []
    assert any(expected in error.value for error in app.error)
    if fake_pipeline.delete_error is not None:
        # A failed delete keeps the document and the library card in place.
        assert fake_pipeline.documents == [document]
        rendered = "\n".join(block.value for block in app.sidebar.markdown)
        assert "handbook.pdf" in rendered
        assert any(button.label == "Confirm delete" for button in app.button)


def test_example_question_starts_streaming_chat(monkeypatch):
    document = IndexedDocument(
        doc_id="a" * 64,
        filename="handbook.pdf",
        chunk_count=2,
        pages=[1, 2],
    )
    fake_pipeline = FakePipeline(documents=[document])
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    example = next(
        button
        for button in app.button
        if button.label == "What are the key points in these documents?"
    )
    example.click().run()

    assert list(app.exception) == []
    assert len(fake_pipeline.calls) == 1
    assert fake_pipeline.calls[0]["question"] == (
        "What are the key points in these documents?"
    )
    assert len(fake_pipeline.streams) == 1
    assert len(app.chat_message) == 2
    assert app.chat_message[1].markdown[0].value == (
        "Hello world [handbook.pdf, page 1]."
    )
    assert len(app.expander) == 1


def test_index_status_error_is_shown_without_crashing(monkeypatch):
    class BrokenIndexPipeline(FakePipeline):
        def index_status(self):
            raise RuntimeError("Pinecone unreachable")

    fake_pipeline = BrokenIndexPipeline()
    install_pipeline(monkeypatch, fake_pipeline)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()

    assert list(app.exception) == []
    errors = [error.value for error in app.error]
    assert any("Pinecone unreachable" in message for message in errors)
    assert any("The Pinecone index is not ready" in message for message in errors)
    assert any(button.label == "Create Pinecone index" for button in app.button)
    rendered = "\n".join(block.value for block in app.markdown)
    assert "Welcome to your document workspace" in rendered
    assert fake_pipeline.list_calls == 0


def test_clear_conversation_resets_session_state(monkeypatch):
    document = IndexedDocument(
        doc_id="a" * 64, filename="handbook.pdf", chunk_count=1, pages=[1]
    )
    install_pipeline(monkeypatch, FakePipeline(documents=[document]))
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.session_state["messages"] = [
        {"role": "user", "content": "Old question?"}
    ]
    app.session_state["history"] = [
        ChatTurn(question="Old question?", answer="Old answer.")
    ]
    app.run()

    next(button for button in app.button if button.label == "Clear conversation").click().run()

    assert list(app.exception) == []
    assert app.session_state["messages"] == []
    assert app.session_state["history"] == []
    assert len(app.chat_message) == 0


def test_source_filename_markdown_is_escaped(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)
    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    app.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Answer.",
            "sources": [("[click](https://evil.example)", 1)],
        }
    ]
    app.run()

    assert list(app.exception) == []
    source_markdown = app.expander[0].markdown[0].value
    assert "[click](https://evil.example)" not in source_markdown
    assert "evil.example" in source_markdown
