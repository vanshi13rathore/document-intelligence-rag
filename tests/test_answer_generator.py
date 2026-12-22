"""Tests for grounded answer generation (Gemini mocked)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from google.genai import errors as genai_errors

from app.generation.answer_generator import (
    NO_ANSWER_TEXT,
    SYSTEM_INSTRUCTION,
    AnswerGenerationError,
    AnswerGenerator,
    build_context_prompt,
    collect_sources,
    sanitize_citations,
)
from app.models import ChatTurn, RetrievedChunk


class FakeModels:
    def __init__(self, replies=None, error=None):
        self.replies = list(replies or ["Grounded answer [handbook.pdf, page 2]."])
        self.error = error
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        reply = self.replies.pop(0) if self.replies else ""
        return SimpleNamespace(text=reply)


class FakeStreamModels:
    def __init__(self, streams=None):
        self.streams = list(streams or [["Grounded ", "answer [handbook.pdf, page 2]."]])
        self.calls = []

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        stream = self.streams.pop(0) if self.streams else []
        if isinstance(stream, BaseException):
            raise stream

        def iterator():
            for item in stream:
                if isinstance(item, BaseException):
                    raise item
                yield SimpleNamespace(text=item)

        return iterator()


class FakeClient:
    def __init__(self, models):
        self.models = models


API_ERROR_429 = genai_errors.APIError(429, {"error": {"message": "RESOURCE_EXHAUSTED", "status": "RESOURCE_EXHAUSTED"}})
API_ERROR_400 = genai_errors.APIError(400, {"error": {"message": "API key not valid", "status": "INVALID_ARGUMENT"}})
API_ERROR_500 = genai_errors.APIError(500, {"error": {"message": "internal error", "status": "INTERNAL"}})


def make_chunk(chunk_id="c1", filename="handbook.pdf", page=2, text="Refunds are available within 30 days."):
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id="a" * 64,
        filename=filename,
        page=page,
        chunk_index=0,
        text=text,
        score=0.8,
    )


def make_generator(fake_client, **kwargs):
    params = {"api_key": "test-key", "model": "gemini-2.5-flash", "client": fake_client, "base_delay": 0}
    params.update(kwargs)
    return AnswerGenerator(**params)


def call_text(call, index):
    return call["contents"][index].parts[0].text


def collect_stream(generator):
    """Read a text generator and return (chunks, final return value)."""
    chunks = []
    while True:
        try:
            chunks.append(next(generator))
        except StopIteration as stop:
            return chunks, stop.value


def test_requires_api_key_without_client():
    with pytest.raises(AnswerGenerationError, match="GEMINI_API_KEY"):
        AnswerGenerator(api_key="")


def test_generates_answer_with_context_rules_and_sources():
    models = FakeModels()
    generator = make_generator(FakeClient(models))
    chunks = [make_chunk(), make_chunk("c2", page=5, text="Shipping takes 3 days."), make_chunk("c3", page=2)]

    answer = generator.generate("What is the refund policy?", chunks)

    assert answer.text == "Grounded answer [handbook.pdf, page 2]."
    assert answer.used_context is True
    assert [(s.filename, s.page) for s in answer.sources] == [("handbook.pdf", 2), ("handbook.pdf", 5)]
    call = models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert call["config"].system_instruction == SYSTEM_INSTRUCTION
    assert "Do not use outside knowledge" in call["config"].system_instruction
    prompt = call_text(call, 0)
    assert "[Source 1: handbook.pdf, page 2]" in prompt
    assert "Refunds are available within 30 days." in prompt
    assert "[Source 2: handbook.pdf, page 5]" in prompt
    assert "Question: What is the refund policy?" in prompt


def test_no_chunks_returns_not_found_message_without_api_call():
    models = FakeModels()
    generator = make_generator(FakeClient(models))

    answer = generator.generate("What is the refund policy?", [])

    assert answer.text == NO_ANSWER_TEXT
    assert answer.sources == []
    assert answer.used_context is False
    assert models.calls == []


def test_empty_question_raises():
    generator = make_generator(FakeClient(FakeModels()))

    with pytest.raises(ValueError, match="must not be empty"):
        generator.generate("  ", [make_chunk()])


def test_history_is_sent_before_the_current_question():
    models = FakeModels()
    generator = make_generator(FakeClient(models))
    history = [
        ChatTurn(question="What is the refund policy?", answer="Refunds are available within 30 days."),
        ChatTurn(question="Does it apply to sale items?", answer="Sale items are final."),
    ]

    generator.generate("And what about shipping?", [make_chunk()], history)

    contents = models.calls[0]["contents"]
    assert [c.role for c in contents] == ["user", "model", "user", "model", "user"]
    assert contents[0].parts[0].text == "What is the refund policy?"
    assert contents[1].parts[0].text == "Refunds are available within 30 days."
    assert "Does it apply to sale items?" in contents[2].parts[0].text
    assert "And what about shipping?" in contents[4].parts[0].text


def test_retries_on_rate_limit_then_succeeds():
    models = FakeModels(error=API_ERROR_429)
    generator = make_generator(FakeClient(models), max_retries=2)

    with pytest.raises(AnswerGenerationError, match="rate limit"):
        generator.generate("question", [make_chunk()])
    assert len(models.calls) == 3


def test_does_not_retry_bad_request():
    models = FakeModels(error=API_ERROR_400)
    generator = make_generator(FakeClient(models), max_retries=3)

    with pytest.raises(AnswerGenerationError, match="API key not valid"):
        generator.generate("question", [make_chunk()])
    assert len(models.calls) == 1


def test_empty_response_raises():
    generator = make_generator(FakeClient(FakeModels(replies=["   "])))

    with pytest.raises(AnswerGenerationError, match="empty answer"):
        generator.generate("question", [make_chunk()])


def test_helpers_build_prompt_and_unique_sources():
    chunks = [make_chunk("c1", page=1), make_chunk("c2", page=1), make_chunk("c3", "other.pdf", 3)]

    prompt = build_context_prompt("Question?", chunks)
    sources = collect_sources(chunks)

    assert prompt.count("[Source ") == 3
    assert prompt.endswith("Question: Question?")
    assert [(s.filename, s.page) for s in sources] == [("handbook.pdf", 1), ("other.pdf", 3)]


def test_system_instruction_requires_missing_info_statement_and_supplied_labels():
    assert "do not contain enough information" in SYSTEM_INSTRUCTION
    assert "Never cite a file, page number, or Source number that is not listed" in SYSTEM_INSTRUCTION
    assert "Do not skip steps" in SYSTEM_INSTRUCTION


def test_invalid_page_citation_is_removed_from_answer():
    models = FakeModels(
        replies=["Refunds are available within 30 days [handbook.pdf, page 3]."]
    )
    generator = make_generator(FakeClient(models))

    answer = generator.generate("What is the refund policy?", [make_chunk(page=2)])

    assert "page 3" not in answer.text
    assert answer.text == "Refunds are available within 30 days."
    assert [(s.filename, s.page) for s in answer.sources] == [("handbook.pdf", 2)]


def test_citation_to_nonexistent_source_is_removed():
    models = FakeModels(
        replies=[
            "Refunds are available [other.pdf, page 1] and [handbook.pdf, page 2]. "
            "See also [Source 9] and [Source 2: sample.pdf, page 3]."
        ]
    )
    generator = make_generator(FakeClient(models))

    answer = generator.generate("What is the refund policy?", [make_chunk(page=2)])

    assert "[handbook.pdf, page 2]" in answer.text
    assert "other.pdf" not in answer.text
    assert "Source 9" not in answer.text
    assert "sample.pdf" not in answer.text
    assert [(s.filename, s.page) for s in answer.sources] == [("handbook.pdf", 2)]


def test_valid_source_number_citations_are_kept():
    chunks = [make_chunk("c1", page=2), make_chunk("c2", "other.pdf", 5)]
    models = FakeModels(replies=["Fact one [Source 1] and fact two (Source 2)."])
    generator = make_generator(FakeClient(models))

    answer = generator.generate("question", chunks)

    assert "[Source 1]" in answer.text
    assert "(Source 2)" in answer.text
    assert [(s.filename, s.page) for s in answer.sources] == [("handbook.pdf", 2), ("other.pdf", 5)]


def test_missing_source_metadata_is_not_citable_or_listed():
    chunks = [
        make_chunk("c1", filename="", page=2),
        make_chunk("c2", filename="handbook.pdf", page=0),
        make_chunk("c3", filename="handbook.pdf", page=2),
    ]
    prompt = build_context_prompt("Question?", chunks)

    assert prompt.count("source metadata unavailable") == 2
    assert "[Source 3: handbook.pdf, page 2]" in prompt
    assert [(s.filename, s.page) for s in collect_sources(chunks)] == [("handbook.pdf", 2)]

    cleaned, dropped = sanitize_citations(
        "Fact [handbook.pdf, page 2] and [handbook.pdf, page 0] and (Source 1).",
        chunks,
    )
    assert dropped == 2
    assert "[handbook.pdf, page 2]" in cleaned
    assert "page 0" not in cleaned
    assert "Source 1" not in cleaned


def test_answer_with_only_invalid_citations_returns_not_found():
    models = FakeModels(replies=["[sample.pdf, page 3]"])
    generator = make_generator(FakeClient(models))

    answer = generator.generate("question", [make_chunk(page=2)])

    assert answer.text == NO_ANSWER_TEXT
    assert answer.sources == []
    assert answer.used_context is False


def test_stream_yields_partial_chunks_with_same_rules_context_and_history():
    models = FakeStreamModels(
        streams=[["Refunds are ", "available [handbook.pdf, page 2]. ", "Bad [handbook.pdf, page 9]."]]
    )
    generator = make_generator(FakeClient(models))
    history = [ChatTurn(question="Earlier?", answer="Earlier answer.")]

    chunks, answer = collect_stream(
        generator.stream("What is the refund policy?", [make_chunk(page=2)], history)
    )

    assert chunks == ["Refunds are ", "available [handbook.pdf, page 2]. ", "Bad [handbook.pdf, page 9]."]
    assert answer.text == "Refunds are available [handbook.pdf, page 2]. Bad."
    assert answer.used_context is True
    assert [(s.filename, s.page) for s in answer.sources] == [("handbook.pdf", 2)]
    assert "page 9" not in answer.text
    call = models.calls[0]
    assert call["model"] == "gemini-2.5-flash"
    assert call["config"].system_instruction == SYSTEM_INSTRUCTION
    assert "Do not use outside knowledge" in call["config"].system_instruction
    contents = call["contents"]
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert contents[0].parts[0].text == "Earlier?"
    assert contents[1].parts[0].text == "Earlier answer."
    prompt = contents[-1].parts[0].text
    assert "[Source 1: handbook.pdf, page 2]" in prompt
    assert "Refunds are available within 30 days." in prompt
    assert "Question: What is the refund policy?" in prompt


def test_stream_retries_before_first_chunk_then_succeeds():
    models = FakeStreamModels(streams=[API_ERROR_429, ["Recovered [handbook.pdf, page 2]."]])
    generator = make_generator(FakeClient(models), max_retries=2)

    chunks, answer = collect_stream(generator.stream("question", [make_chunk(page=2)]))

    assert chunks == ["Recovered [handbook.pdf, page 2]."]
    assert answer.text == "Recovered [handbook.pdf, page 2]."
    assert len(models.calls) == 2


def test_stream_quota_error_exhausts_retries_and_reports_rate_limit():
    models = FakeStreamModels(streams=[API_ERROR_429, API_ERROR_429])
    generator = make_generator(FakeClient(models), max_retries=1)

    emitted = []
    with pytest.raises(AnswerGenerationError, match="rate limit"):
        for piece in generator.stream("question", [make_chunk()]):
            emitted.append(piece)

    assert emitted == []
    assert len(models.calls) == 2


def test_stream_interrupted_after_partial_chunk_does_not_retry_or_repeat():
    models = FakeStreamModels(streams=[["Partial ", API_ERROR_500]])
    generator = make_generator(FakeClient(models), max_retries=2)
    stream = generator.stream("question", [make_chunk(page=2)])

    assert next(stream) == "Partial "
    with pytest.raises(AnswerGenerationError, match="interrupted"):
        next(stream)
    assert len(models.calls) == 1


def test_stream_whitespace_only_response_raises_empty_answer():
    models = FakeStreamModels(streams=[["", "   "]])
    generator = make_generator(FakeClient(models))

    emitted = []
    with pytest.raises(AnswerGenerationError, match="empty answer"):
        for piece in generator.stream("question", [make_chunk()]):
            emitted.append(piece)

    assert emitted == ["   "]


def test_stream_no_text_chunks_raises_empty_answer():
    models = FakeStreamModels(streams=[[]])
    generator = make_generator(FakeClient(models))

    emitted = []
    with pytest.raises(AnswerGenerationError, match="empty answer"):
        for piece in generator.stream("question", [make_chunk()]):
            emitted.append(piece)

    assert emitted == []


def test_stream_with_only_invalid_citations_returns_not_found_answer():
    models = FakeStreamModels(streams=[["[other.pdf, page 1]"]])
    generator = make_generator(FakeClient(models))

    chunks, answer = collect_stream(generator.stream("question", [make_chunk(page=2)]))

    assert chunks == ["[other.pdf, page 1]"]
    assert answer.text == NO_ANSWER_TEXT
    assert answer.sources == []
    assert answer.used_context is False


def test_stream_without_chunks_streams_not_found_without_api_call():
    models = FakeStreamModels()
    generator = make_generator(FakeClient(models))

    chunks, answer = collect_stream(generator.stream("question", []))

    assert chunks == [NO_ANSWER_TEXT]
    assert answer.text == NO_ANSWER_TEXT
    assert answer.sources == []
    assert answer.used_context is False
    assert models.calls == []


def test_stream_rejects_empty_question():
    generator = make_generator(FakeClient(FakeStreamModels()))

    with pytest.raises(ValueError, match="must not be empty"):
        generator.stream("  ", [make_chunk()])
