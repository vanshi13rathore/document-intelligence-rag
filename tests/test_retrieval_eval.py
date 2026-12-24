"""Tests for the retrieval evaluation module with mocked vector search."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path

import pytest

from app.config import load_settings
from app.evaluation import retrieval_eval
from app.evaluation.retrieval_eval import (
    DEFAULT_DATASET_PATH,
    EvalQuestion,
    evaluate_retrieval,
    format_report,
    load_dataset,
    run_evaluation,
)
from app.ingestion.chunker import chunk_document
from app.ingestion.pdf_loader import load_pdf
from app.models import RetrievedChunk

DOC_ID = "7" * 64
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
    """Mimics PineconeStore.query with mocked responses keyed by vector."""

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
    source_doc_id: str | None = None,
) -> EvalQuestion:
    return EvalQuestion(
        id=qid,
        category=category,
        question=question or f"Question {qid}?",
        expected_answer="Expected answer." if category == "relevant" else None,
        evidence_terms=terms,
        expected_pages=pages,
        source_doc_id=source_doc_id,
    )


def test_default_dataset_has_required_groups_and_labels():
    questions = load_dataset(DEFAULT_DATASET_PATH)

    assert all(
        question.source_doc_id
        == "7411267b7e20b7681c61cdc0360942b53a649d895d1e2edf6f4e5669fcb339f5"
        for question in questions
    )
    assert len(questions) >= 10
    relevant = [q for q in questions if q.category == "relevant"]
    unrelated = [q for q in questions if q.category == "unrelated"]
    assert len(relevant) >= 5
    assert len(unrelated) >= 5
    for question in relevant:
        assert question.expected_answer
        assert question.evidence_terms
        assert question.expected_pages
    for question in unrelated:
        assert question.expected_answer is None
        assert question.evidence_terms == ()
        assert question.expected_pages == ()


def test_default_dataset_evidence_terms_exist_in_sample_pdf_chunks():
    pdf_path = Path("data/sample.pdf")
    if not pdf_path.exists():
        pytest.skip("data/sample.pdf is not present")
    settings = load_settings(env_file=None)
    document = load_pdf(pdf_path.read_bytes(), "sample.pdf")
    chunks = chunk_document(
        document,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    def contains(text: str, term: str) -> bool:
        return " ".join(term.split()).casefold() in " ".join(text.split()).casefold()

    for question in load_dataset(DEFAULT_DATASET_PATH):
        if question.category != "relevant":
            continue
        matching = [
            chunk
            for chunk in chunks
            if chunk.page in question.expected_pages
            and all(contains(chunk.text, term) for term in question.evidence_terms)
        ]
        assert matching, (
            f"Question {question.id} evidence terms were not found in its expected "
            "pages in the chunked sample.pdf."
        )


def test_load_dataset_validates_source_doc_id(tmp_path):
    path = tmp_path / "bad_source.json"
    path.write_text(
        json.dumps({"source_doc_id": "   ", "questions": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="source_doc_id"):
        load_dataset(path)


def test_load_dataset_rejects_too_few_or_invalid_questions(tmp_path):
    path = tmp_path / "small.json"
    path.write_text(json.dumps({"questions": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="at least 10"):
        load_dataset(path)

    questions = []
    for i in range(5):
        questions.append(
            {"id": f"r{i}", "category": "relevant", "question": "Q?", "expected_answer": "A", "evidence_terms": ["x"], "expected_pages": [1]}
        )
        questions.append(
            {"id": f"u{i}", "category": "unrelated", "question": "Q?", "expected_answer": None, "evidence_terms": [], "expected_pages": []}
        )
    questions[0]["expected_pages"] = []
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_pages"):
        load_dataset(path)


def test_evaluate_question_records_ids_scores_relevance_and_answer_presence():
    question = make_question(
        "q1", "relevant", terms=("alpha", "beta"), pages=(1,), question="Q1?"
    )
    embedder = FakeEmbedder({"Q1?": [1.0, 0.0]})
    store = FakeStore(
        {
            (1.0, 0.0): [
                make_chunk("c1", 0.80, page=1, text="alpha beta"),
                make_chunk("c2", 0.40, page=2, text="alpha beta"),
                make_chunk("c3", 0.35, page=1, text="alpha only"),
                make_chunk("c4", 0.34, page=1, text="alpha beta"),
                make_chunk("c5", 0.20, page=1, text="unrelated"),
                make_chunk("c6", 0.10, page=1, text="alpha beta"),
            ]
        }
    )

    report = evaluate_retrieval([question], embedder, store, top_k=5, min_score=0.35)
    result = report["results"][0]

    # The store is queried without a threshold and with top_k=5.
    assert store.calls == [
        {"vector": [1.0, 0.0], "top_k": 5, "min_score": None, "doc_id": None}
    ]
    assert result["retrieved_chunk_ids"] == ["c1", "c2", "c3", "c4", "c5"]
    assert result["similarity_scores"] == [0.80, 0.40, 0.35, 0.34, 0.20]
    assert result["context_chunk_ids"] == ["c1", "c2", "c3"]
    # c1 and c4 contain the expected answer, but c4 is below threshold.
    assert [r["answer_present"] for r in result["retrieved"]] == [True, False, False, True, False]
    # c2 is on page 2, not an expected page. The other chunks with page 1 and
    # an evidence term are relevant.
    assert [r["relevant"] for r in result["retrieved"]] == [True, False, True, True, False]
    # 0.35 is the boundary: it passes.
    assert [r["passed_threshold"] for r in result["retrieved"]] == [True, True, True, False, False]
    assert result["top1_similarity"] == pytest.approx(0.80)
    assert result["avg_top5_similarity"] == pytest.approx((0.80 + 0.40 + 0.35 + 0.34 + 0.20) / 5)
    assert result["relevant_retrieved"] is True
    assert result["relevant_in_context"] is True
    assert result["expected_answer_in_context"] is True
    assert result["false_positive"] is False


def test_evaluation_scopes_query_to_source_document_and_ignores_other_documents():
    question = make_question(
        "r1",
        "relevant",
        terms=("alpha",),
        pages=(1,),
        question="Q1?",
        source_doc_id=DOC_ID,
    )
    other_doc_chunk = RetrievedChunk(
        chunk_id="other-doc-chunk",
        doc_id="9" * 64,
        filename="other.pdf",
        page=1,
        chunk_index=0,
        text="alpha",
        score=0.95,
    )
    good_chunk = make_chunk("good", 0.80, page=1, text="alpha")
    embedder = FakeEmbedder({"Q1?": [1.0]})
    store = FakeStore({(1.0,): [other_doc_chunk, good_chunk]})

    report = evaluate_retrieval([question], embedder, store, top_k=5, min_score=0.35)
    result = report["results"][0]

    assert store.calls[0]["doc_id"] == DOC_ID
    assert result["retrieved_chunk_ids"] == ["good"]
    assert result["relevant_retrieved"] is True

    class LeakyStore(FakeStore):
        def query(self, vector, top_k, min_score=None, doc_id=None):
            self.calls.append(
                {"vector": list(vector), "top_k": top_k, "min_score": min_score, "doc_id": doc_id}
            )
            return [other_doc_chunk, good_chunk][:top_k]

    leaky = LeakyStore({})
    leaky_report = evaluate_retrieval(
        [question], embedder, leaky, top_k=5, min_score=0.35
    )
    leaky_result = leaky_report["results"][0]
    by_id = {
        item["chunk_id"]: item for item in leaky_result["retrieved"]
    }
    assert by_id["other-doc-chunk"]["relevant"] is False
    assert by_id["good"]["relevant"] is True


def test_evaluate_retrieval_calculates_group_metrics_and_false_positive_rate():
    relevant = [
        make_question("r1", "relevant", terms=("alpha",), pages=(1,), question="R1?"),
        make_question("r2", "relevant", terms=("beta",), pages=(2,), question="R2?"),
    ]
    unrelated = [
        make_question("u1", "unrelated", question="U1?"),
        make_question("u2", "unrelated", question="U2?"),
    ]
    embedder = FakeEmbedder({"R1?": [1.0], "R2?": [2.0], "U1?": [3.0], "U2?": [4.0]})
    store = FakeStore(
        {
            (1.0,): [
                make_chunk("r1-hit", 0.90, page=1, text="alpha"),
                make_chunk("r1-low", 0.20, page=1, text="alpha"),
                make_chunk("r1-miss", 0.50, page=1, text="other"),
                make_chunk("r1-p2", 0.40, page=2, text="alpha"),
                make_chunk("r1-extra", 0.10, page=1, text="other"),
            ],
            (2.0,): [
                make_chunk("r2-low", 0.30, page=2, text="beta"),
                make_chunk("r2-low2", 0.10, page=2, text="other"),
            ],
            (3.0,): [
                make_chunk("u1-pass", 0.35, page=1, text="anything"),
                make_chunk("u1-low", 0.10, page=1, text="anything"),
            ],
            (4.0,): [
                make_chunk("u2-low", 0.34, page=1, text="anything"),
            ],
        }
    )

    report = evaluate_retrieval(relevant + unrelated, embedder, store, top_k=5, min_score=0.35)
    summary = report["summary"]

    # Relevant top-1: (0.90 + 0.30) / 2; unrelated top-1: (0.35 + 0.34) / 2.
    assert summary["avg_top1_similarity"]["relevant"] == pytest.approx(0.60)
    assert summary["avg_top1_similarity"]["unrelated"] == pytest.approx(0.345)
    # r1 top-5 mean = (0.90+0.20+0.50+0.40+0.10)/5; r2 has only 2 results.
    r1_avg = (0.90 + 0.20 + 0.50 + 0.40 + 0.10) / 5
    r2_avg = (0.30 + 0.10) / 2
    u1_avg = (0.35 + 0.10) / 2
    u2_avg = 0.34
    assert summary["avg_top5_similarity"]["relevant"] == pytest.approx((r1_avg + r2_avg) / 2)
    assert summary["avg_top5_similarity"]["unrelated"] == pytest.approx((u1_avg + u2_avg) / 2)

    # Only r1 has a relevant chunk above threshold. r2's chunk is below threshold.
    assert summary["relevant_retrieval_rate"] == pytest.approx(0.5)
    assert summary["relevant_retrieved_count"] == 1
    assert summary["relevant_total"] == 2
    assert summary["expected_answer_present_rate"] == pytest.approx(0.5)
    # u1 has a chunk at the threshold (false positive); u2 is below it.
    assert summary["unrelated_false_positive_rate"] == pytest.approx(0.5)
    assert summary["unrelated_false_positive_count"] == 1
    assert summary["unrelated_total"] == 2
    by_id = {r["question_id"]: r for r in report["results"]}
    assert by_id["u1"]["false_positive"] is True
    assert by_id["u2"]["false_positive"] is False
    assert by_id["r2"]["expected_answer_in_context"] is False


def test_unrelated_queries_are_never_labeled_relevant_and_high_scores_count_as_false_positives():
    question = make_question("u1", "unrelated", question="U?")
    embedder = FakeEmbedder({"U?": [1.0]})
    store = FakeStore(
        {
            (1.0,): [
                make_chunk("c1", 0.56, page=1, text="alpha beta"),
                make_chunk("c2", 0.55, page=2, text="queue"),
            ]
        }
    )

    report = evaluate_retrieval([question], embedder, store, top_k=5, min_score=0.35)
    result = report["results"][0]

    assert result["relevant_retrieved"] is False
    assert result["relevant_in_context"] is False
    assert result["expected_answer_in_context"] is False
    assert result["false_positive"] is True
    assert all(r["relevant"] is False for r in result["retrieved"])
    assert all(r["answer_present"] is False for r in result["retrieved"])
    assert report["summary"]["unrelated_false_positive_rate"] == 1.0


def test_empty_results_produce_undefined_similarity_and_zero_retrieval():
    questions = [
        make_question("r1", "relevant", terms=("alpha",), pages=(1,)),
        make_question("u1", "unrelated"),
    ]
    embedder = FakeEmbedder()
    store = FakeStore({})

    report = evaluate_retrieval(questions, embedder, store, top_k=5, min_score=0.35)
    summary = report["summary"]

    assert summary["avg_top1_similarity"] == {"relevant": None, "unrelated": None}
    assert summary["avg_top5_similarity"] == {"relevant": None, "unrelated": None}
    assert summary["relevant_retrieval_rate"] == 0.0
    assert summary["expected_answer_present_rate"] == 0.0
    assert summary["unrelated_false_positive_rate"] == 0.0
    assert all(r["retrieved_chunk_ids"] == [] for r in report["results"])
    assert "n/a" in format_report(report)


def test_invalid_evaluation_settings_raise():
    questions = [make_question("u1", "unrelated")]
    with pytest.raises(ValueError, match="top_k"):
        evaluate_retrieval(questions, FakeEmbedder(), FakeStore({}), top_k=0, min_score=0.35)
    with pytest.raises(ValueError, match="min_score"):
        evaluate_retrieval(questions, FakeEmbedder(), FakeStore({}), top_k=5, min_score=1.5)


def test_cli_writes_report_and_never_exposes_document_text(tmp_path, monkeypatch, caplog):
    # Small valid dataset with 5 relevant and 5 unrelated questions.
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

    def fake_embedder_factory(**_kwargs):
        return FakeEmbedder()

    class FakePineconeStore:
        def __init__(self, **_kwargs):
            self.ready_called = False

        def ensure_ready(self, create=False):
            assert create is False
            self.ready_called = True
            return False

        def query(self, vector, top_k, min_score=None, doc_id=None):
            # Same fake response for every query. The text must stay hidden.
            return [
                make_chunk("c1", 0.70, page=1, text=SENTINEL_TEXT),
                make_chunk("c2", 0.40, page=1, text=SENTINEL_TEXT),
            ][:top_k]

    monkeypatch.setattr(retrieval_eval, "load_settings", lambda: settings)
    monkeypatch.setattr(retrieval_eval, "GeminiEmbedder", fake_embedder_factory)
    monkeypatch.setattr(retrieval_eval, "PineconeStore", FakePineconeStore)

    with caplog.at_level(logging.DEBUG):
        exit_code = retrieval_eval.main(
            ["--dataset", str(dataset_path), "--output", str(output_path)]
        )

    assert exit_code == 0
    assert output_path.exists()
    report_text = output_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert "summary" in report and len(report["results"]) == 10
    for result in report["results"]:
        assert {"retrieved_chunk_ids", "similarity_scores", "retrieved", "relevant_in_context", "expected_answer_in_context", "false_positive"} <= set(result)
        for item in result["retrieved"]:
            assert {"chunk_id", "score", "relevant", "answer_present", "passed_threshold"} <= set(item)
            assert "text" not in item
    logged = "\n".join(record.getMessage() for record in caplog.records)
    assert SENTINEL_TEXT not in report_text
    assert SENTINEL_TEXT not in logged
    assert "test-gemini-key" not in report_text
    assert "test-pinecone-key" not in report_text


def test_run_evaluation_keeps_batch_size_within_low_configured_rate(monkeypatch):
    captured = {}

    def fake_embedder_factory(**kwargs):
        captured.update(kwargs)
        return FakeEmbedder()

    monkeypatch.setattr(retrieval_eval, "GeminiEmbedder", fake_embedder_factory)
    settings = replace(
        load_settings(env_file=None),
        gemini_api_key="test-gemini-key",
        pinecone_api_key="test-pinecone-key",
        gemini_embed_texts_per_minute=12,
        top_k=5,
        min_similarity_score=0.35,
    )

    report = run_evaluation(settings, DEFAULT_DATASET_PATH, store=FakeStore({}))

    assert captured["texts_per_minute"] == 12
    assert captured["batch_size"] == 12
    assert report["summary"]["top_k"] == 5


def test_run_evaluation_uses_production_settings_by_default():
    settings = replace(
        load_settings(env_file=None),
        top_k=5,
        min_similarity_score=0.35,
    )
    embedder = FakeEmbedder()
    store = FakeStore({(0.1, 0.2, 0.3): [make_chunk("c1", 0.50)]})
    # Use a temp dataset with 10 valid questions to pass validation.
    import tempfile

    questions = []
    for i in range(5):
        questions.append({"id": f"r{i}", "category": "relevant", "question": f"R{i}?", "expected_answer": "A", "evidence_terms": ["alpha"], "expected_pages": [1]})
        questions.append({"id": f"u{i}", "category": "unrelated", "question": f"U{i}?", "expected_answer": None, "evidence_terms": [], "expected_pages": []})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dataset.json"
        path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
        report = run_evaluation(settings, path, embedder=embedder, store=store)

    assert report["summary"]["top_k"] == 5
    assert report["summary"]["threshold"] == 0.35
    assert report["summary"]["unrelated_false_positive_rate"] == 1.0
    assert "U0?" in embedder.questions
    # An injected embedder is owned by the caller and is not closed here.
    assert embedder.closed is False
