"""Streamlit integration tests with fake pipelines and fake API clients."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import streamlit as st
from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

import app.config as config
from app.embeddings.embedder import GeminiEmbedder, RateLimiter
from app.models import Answer, IndexedDocument, IngestResult, SourceReference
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
    def __init__(self, documents=None):
        self.calls = []
        self.streams = []
        self.ingest_calls = []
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

    def ingest_pdf(self, data, filename):
        self.ingest_calls.append((filename, len(data)))
        return IngestResult(
            doc_id="a" * 64,
            filename=filename,
            page_count=1,
            chunk_count=1,
            replaced_existing=False,
        )

    def delete_document(self, doc_id):
        return 0

    def stream_answer(self, question, history=()):
        self.calls.append({"question": question, "history": list(history)})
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


def install_pipeline(monkeypatch, pipeline):
    settings = make_settings()
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    monkeypatch.setattr(
        RagPipeline,
        "from_settings",
        classmethod(lambda cls, loaded_settings: pipeline),
    )
    return settings


def test_streamlit_streams_answer_once_with_sources_and_history(monkeypatch):
    fake_pipeline = FakePipeline()
    install_pipeline(monkeypatch, fake_pipeline)

    app = AppTest.from_file(str(APP_PATH), default_timeout=20)
    app.run()
    assert list(app.exception) == []
    assert fake_pipeline.calls == []
    assert fake_pipeline.ingest_calls == []

    app.chat_input[0].set_value("What is the refund policy?").run()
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

    app.chat_input[0].set_value("And what about shipping?").run()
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

    app.chat_input[0].set_value("What is the refund policy?").run()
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
