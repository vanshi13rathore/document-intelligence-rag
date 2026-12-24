"""Tests for threshold sensitivity analysis with mocked retrieval."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import load_settings
from app.evaluation import threshold_sweep
from app.evaluation.retrieval_eval import DEFAULT_DATASET_PATH, EvalQuestion
from app.evaluation.threshold_sweep import (
    DEFAULT_THRESHOLDS,
    collect_and_evaluate,
    evaluate_threshold_sweep,
    format_sweep_report,
    parse_thresholds,
    run_threshold_sweep,
    sweep_thresholds,
)
from app.models import RetrievedChunk

DOC_ID = "8" * 64
SENTINEL_TEXT = "SECRET_DOCUMENT_TEXT_SHOULD_NEVER_BE_LOGGED"


class FakeEmbedder:
    def __init__(self, vectors: dict[str, list[float]] | None = None):
        self.vectors = vectors or {}
        self.questions: list[str] = []
        self.closed = False

    def embed_query(self, text: str) -> list[float]:
        self.questions.append(text)
        return self.vectors.get(text, [0.1, 0.2, 0.3])

    def close(self) -> None:
        self.closed = True


class FakeStore:
    def __init__(self, responses: dict[tuple[float, ...], list[RetrievedChunk]]):
        self.responses = responses
        self.calls: list[dict] = []

    def query(self, vector, top_k, min_score=None, doc_id=None):
        self.calls.append(
            {
                "vector": list(vector),
                "top_k": top_k,
                "min_score": min_score,
                "doc_id": doc_id,
            }
        )
        results = list(self.responses.get(tuple(vector), []))
        if doc_id is not None:
            results = [c for c in results if c.doc_id == doc_id]
        if min_score is not None:
            results = [c for c in results if c.score >= min_score]
        return results[:top_k]


def make_chunk(chunk_id: str, score: float, page: int = 1, text: str = SENTINEL_TEXT) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=DOC_ID,
        filename="sample.pdf",
        page=page,
        chunk_index=0,
        text=text,
        score=score,
    )


def make_question(
    qid: str,
    category: str,
    terms: tuple[str, ...] = (),
    pages: tuple[int, ...] = (),
    question: str | None = None,
) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        category=category,
        question=question or f"Question {qid}?",
        expected_answer="Expected answer." if category == "relevant" else None,
        evidence_terms=terms,
        expected_pages=pages,
    )


def test_default_thresholds_match_requested_values():
    assert DEFAULT_THRESHOLDS == (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def test_parse_thresholds_validation():
    assert parse_thresholds("0.35, 0.5, 0.80") == (0.35, 0.5, 0.80)
    with pytest.raises(ValueError, match="at least one"):
        parse_thresholds(" , ")
    with pytest.raises(ValueError, match="not a number"):
        parse_thresholds("abc")
    with pytest.raises(ValueError, match="between 0 and 1"):
        parse_thresholds("0.5, 1.2")


def test_candidates_are_retrieved_once_and_reused_for_all_thresholds():
    questions = [
        make_question("r1", "relevant", terms=("alpha",), pages=(1,), question="R1?"),
        make_question("r2", "relevant", terms=("beta",), pages=(2,), question="R2?"),
        make_question("u1", "unrelated", question="U1?"),
        make_question("u2", "unrelated", question="U2?"),
    ]
    embedder = FakeEmbedder({"R1?": [1.0], "R2?": [2.0], "U1?": [3.0], "U2?": [4.0]})
    store = FakeStore(
        {
            (1.0,): [make_chunk("r1-hit", 0.80, page=1, text="alpha")],
            (2.0,): [make_chunk("r2-hit", 0.45, page=2, text="beta")],
            (3.0,): [make_chunk("u1-hit", 0.50, page=1)],
            (4.0,): [make_chunk("u2-hit", 0.30, page=1)],
        }
    )

    report, collected = collect_and_evaluate(
        questions,
        embedder,
        store,
        top_k=5,
        thresholds=[0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80],
    )

    # One embedding call and one Pinecone query per question, not per threshold.
    assert embedder.questions == ["R1?", "R2?", "U1?", "U2?"]
    assert len(store.calls) == 4
    assert all(
        call == {
            "vector": call["vector"],
            "top_k": 5,
            "min_score": None,
            "doc_id": None,
        }
        for call in store.calls
    )
    assert len(collected) == 4
    assert report["thresholds"] == [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    assert len(report["results"]) == 10


def test_sweep_calculates_query_and_candidate_metrics_separately():
    questions = [
        make_question("r1", "relevant", terms=("alpha",), pages=(1,), question="R1?"),
        make_question("r2", "relevant", terms=("beta",), pages=(2,), question="R2?"),
        make_question("u1", "unrelated", question="U1?"),
        make_question("u2", "unrelated", question="U2?"),
    ]
    embedder = FakeEmbedder({"R1?": [1.0], "R2?": [2.0], "U1?": [3.0], "U2?": [4.0]})
    store = FakeStore(
        {
            (1.0,): [
                make_chunk("r1-hit", 0.80, page=1, text="alpha"),
                make_chunk("r1-mid", 0.40, page=1, text="other"),
                make_chunk("r1-low", 0.20, page=1, text="other"),
            ],
            (2.0,): [
                make_chunk("r2-hit", 0.45, page=2, text="beta"),
                make_chunk("r2-low", 0.30, page=2, text="other"),
            ],
            (3.0,): [
                make_chunk("u1-hit", 0.50, page=1),
                make_chunk("u1-mid", 0.40, page=1),
            ],
            (4.0,): [
                make_chunk("u2-mid", 0.30, page=1),
                make_chunk("u2-low", 0.20, page=1),
            ],
        }
    )

    report = evaluate_threshold_sweep(questions, embedder, store, top_k=5, thresholds=[0.35, 0.50])
    low, high = report["results"]

    assert low["threshold"] == 0.35
    lq = low["query_level"]
    lc = low["candidate_level"]
    assert lq["relevant_queries_total"] == 2
    assert lq["relevant_queries_with_useful_chunk"] == 2
    assert lq["relevant_query_recall"] == pytest.approx(1.0)
    assert lq["relevant_queries_losing_all_useful_chunks"] == 0
    assert lq["relevant_queries_with_answer_present"] == 2
    assert lq["unrelated_queries_total"] == 2
    assert lq["unrelated_queries_with_any_chunk"] == 1
    assert lq["unrelated_false_positive_rate"] == pytest.approx(0.5)
    # Relevant candidates: 5 total, r1(.80,.40) + r2(.45) = 3 retained.
    assert lc["relevant_queries"] == {
        "total_candidates": 5,
        "retained_candidates": 3,
        "retention_rate": pytest.approx(0.6),
    }
    # Unrelated candidates: 4 total, u1(.50,.40) = 2 retained.
    assert lc["unrelated_queries"] == {
        "total_candidates": 4,
        "retained_candidates": 2,
        "retention_rate": pytest.approx(0.5),
    }

    assert high["threshold"] == 0.50
    hq = high["query_level"]
    hc = high["candidate_level"]
    # r1 keeps its useful chunk at .80; r2 loses its useful chunk at .45.
    assert hq["relevant_queries_with_useful_chunk"] == 1
    assert hq["relevant_query_recall"] == pytest.approx(0.5)
    assert hq["relevant_queries_losing_all_useful_chunks"] == 1
    assert hq["relevant_queries_with_answer_present"] == 1
    # u1 keeps a chunk exactly at 0.50; u2 keeps none.
    assert hq["unrelated_queries_with_any_chunk"] == 1
    assert hq["unrelated_false_positive_rate"] == pytest.approx(0.5)
    # Relevant retention: r1(.80) only = 1/5.
    assert hc["relevant_queries"]["retained_candidates"] == 1
    assert hc["relevant_queries"]["retention_rate"] == pytest.approx(0.2)
    # Unrelated retention: u1(.50) only = 1/4.
    assert hc["unrelated_queries"]["retained_candidates"] == 1
    assert hc["unrelated_queries"]["retention_rate"] == pytest.approx(0.25)

    low_by_id = {item["question_id"]: item for item in low["per_question"]}
    high_by_id = {item["question_id"]: item for item in high["per_question"]}
    assert low_by_id["r1"]["retained_chunk_ids"] == ["r1-hit", "r1-mid"]
    assert low_by_id["r1"]["useful_retained_count"] == 1
    assert low_by_id["r1"]["candidate_retention_rate"] == pytest.approx(2 / 3)
    assert low_by_id["u2"]["any_retained"] is False
    assert low_by_id["u2"]["false_positive"] is False
    assert high_by_id["r2"]["lose_all_useful_chunks"] is True
    assert high_by_id["r2"]["useful_retained_count"] == 0
    assert high_by_id["u1"]["false_positive"] is True  # boundary 0.50 passes
    assert high_by_id["u1"]["retained_chunk_ids"] == ["u1-hit"]


def test_relevant_query_with_no_useful_candidate_counts_as_losing_all_useful():
    question = make_question("r1", "relevant", terms=("alpha",), pages=(1,), question="R?")
    embedder = FakeEmbedder({"R?": [1.0]})
    store = FakeStore({(1.0,): [make_chunk("noise", 0.80, page=1, text="other")]})

    report = evaluate_threshold_sweep([question], embedder, store, top_k=5, thresholds=[0.35])
    query = report["results"][0]["query_level"]
    per_question = report["results"][0]["per_question"][0]

    assert query["relevant_queries_with_useful_chunk"] == 0
    assert query["relevant_query_recall"] == 0.0
    assert query["relevant_queries_losing_all_useful_chunks"] == 1
    assert per_question["candidate_count"] == 1
    assert per_question["retained_count"] == 1
    assert per_question["useful_candidate_count"] == 0
    assert per_question["lose_all_useful_chunks"] is True


def test_sweep_empty_candidates_and_invalid_inputs():
    questions = [make_question("u1", "unrelated", question="U?")]
    embedder = FakeEmbedder()
    store = FakeStore({})
    report = evaluate_threshold_sweep(questions, embedder, store, top_k=5, thresholds=[0.35])
    candidate = report["results"][0]["candidate_level"]["unrelated_queries"]
    assert candidate == {
        "total_candidates": 0,
        "retained_candidates": 0,
        "retention_rate": None,
    }
    assert report["results"][0]["query_level"]["relevant_query_recall"] is None
    assert "n/a" in format_sweep_report(report)

    with pytest.raises(ValueError, match="top_k"):
        evaluate_threshold_sweep(questions, embedder, store, top_k=0, thresholds=[0.35])
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_threshold_sweep(questions, embedder, store, top_k=5, thresholds=[0.35, 1.1])
    with pytest.raises(ValueError, match="at least one"):
        evaluate_threshold_sweep(questions, embedder, store, top_k=5, thresholds=[])


def test_format_report_shows_query_and_candidate_sections_and_per_question():
    question = make_question("r1", "relevant", terms=("alpha",), pages=(1,), question="R?")
    embedder = FakeEmbedder({"R?": [1.0]})
    store = FakeStore({(1.0,): [make_chunk("hit", 0.80, page=1, text="alpha")]})
    report = evaluate_threshold_sweep([question], embedder, store, top_k=5, thresholds=[0.35, 0.80])

    text = format_sweep_report(report)

    assert "Summary table" in text
    assert "Query level:" in text
    assert "Candidate level:" in text
    assert "Per question:" in text
    assert "r1 [relevant]" in text
    assert "retained 1/1" in text
    assert "false_positive=" not in text  # relevant questions do not show it
    assert "SECRET_DOCUMENT_TEXT" not in text


def test_cli_sweep_writes_report_and_hides_document_text(tmp_path, monkeypatch, caplog):
    questions = []
    for i in range(5):
        questions.append(
            {
                "id": f"r{i}",
                "category": "relevant",
                "question": f"Relevant question {i}?",
                "expected_answer": "Expected answer.",
                "evidence_terms": ["alpha"],
                "expected_pages": [1],
            }
        )
        questions.append(
            {
                "id": f"u{i}",
                "category": "unrelated",
                "question": f"Unrelated question {i}?",
                "expected_answer": None,
                "evidence_terms": [],
                "expected_pages": [],
            }
        )
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    output_path = tmp_path / "report.json"
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="test-gemini-key",
        pinecone_api_key="test-pinecone-key",
        top_k=5,
        min_similarity_score=0.35,
    )

    class FakePineconeStore:
        def __init__(self, **_kwargs):
            pass

        def ensure_ready(self, create=False):
            assert create is False
            return False

        def query(self, vector, top_k, min_score=None, doc_id=None):
            return [make_chunk("c1", 0.70, page=1, text=SENTINEL_TEXT)][:top_k]

    monkeypatch.setattr(threshold_sweep, "load_settings", lambda: settings)
    monkeypatch.setattr(
        threshold_sweep,
        "GeminiEmbedder",
        lambda **_kwargs: FakeEmbedder(vectors={f"Relevant question {i}?": [float(i)] for i in range(5)}),
    )
    monkeypatch.setattr(threshold_sweep, "PineconeStore", FakePineconeStore)

    with caplog.at_level(logging.DEBUG):
        exit_code = threshold_sweep.main(
            [
                "--dataset",
                str(dataset_path),
                "--thresholds",
                "0.35,0.70,0.80",
                "--output",
                str(output_path),
            ]
        )

    assert exit_code == 0
    assert output_path.exists()
    report_text = output_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["thresholds"] == [0.35, 0.70, 0.80]
    assert len(report["results"]) == 3
    assert len(report["results"][0]["per_question"]) == 10
    assert "Summary table" in report_text or "top_k" in report_text
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert SENTINEL_TEXT not in report_text
    assert SENTINEL_TEXT not in logged
    assert "test-gemini-key" not in report_text
    assert "test-pinecone-key" not in report_text


def test_run_threshold_sweep_keeps_batch_size_within_low_configured_rate(monkeypatch):
    captured = {}

    def fake_embedder_factory(**kwargs):
        captured.update(kwargs)
        return FakeEmbedder()

    monkeypatch.setattr(threshold_sweep, "GeminiEmbedder", fake_embedder_factory)
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="test-gemini-key",
        pinecone_api_key="test-pinecone-key",
        gemini_embed_texts_per_minute=9,
        top_k=5,
        min_similarity_score=0.35,
    )
    store = FakeStore({(0.1, 0.2, 0.3): [make_chunk("c1", 0.70, page=1, text="alpha")]})

    report = run_threshold_sweep(settings, DEFAULT_DATASET_PATH, store=store)

    assert captured["texts_per_minute"] == 9
    assert captured["batch_size"] == 9
    assert report["top_k"] == 5


def test_run_threshold_sweep_uses_default_thresholds_and_settings(tmp_path):
    settings = replace(
        load_settings(env_file=None),
        top_k=5,
        min_similarity_score=0.35,
    )
    questions = []
    for i in range(5):
        questions.append({"id": f"r{i}", "category": "relevant", "question": f"R{i}?", "expected_answer": "A", "evidence_terms": ["alpha"], "expected_pages": [1]})
        questions.append({"id": f"u{i}", "category": "unrelated", "question": f"U{i}?", "expected_answer": None, "evidence_terms": [], "expected_pages": []})
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    embedder = FakeEmbedder()
    store = FakeStore({(0.1, 0.2, 0.3): [make_chunk("c1", 0.70, page=1, text="alpha")]})

    report = run_threshold_sweep(settings, path, embedder=embedder, store=store)

    assert report["top_k"] == 5
    assert report["thresholds"] == list(DEFAULT_THRESHOLDS)
    assert len(report["results"]) == len(DEFAULT_THRESHOLDS)
    assert len(embedder.questions) == 10  # one query per question
    assert len(store.calls) == 10
    assert embedder.closed is False
    # At 0.80, no chunk at 0.70 is retained.
    last = report["results"][-1]
    assert last["threshold"] == 0.80
    assert last["query_level"]["unrelated_queries_with_any_chunk"] == 0
