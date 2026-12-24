"""Evaluate retrieval quality on a labeled question dataset.

This module is separate from production ingestion and querying. It does not
change chunking, embeddings, TOP_K, or MIN_SIMILARITY_SCORE. It calls the
vector store directly with ``min_score=None`` so every top-k score is visible,
then applies the current threshold only for reporting.

No document text or API keys are logged or written to the report. The report
contains question IDs, chunk IDs, page numbers, scores, and boolean labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from app.config import ConfigError, Settings, load_settings
from app.embeddings.embedder import GeminiEmbedder, batch_size_for_rate
from app.models import RetrievedChunk
from app.vector_store.pinecone_store import PineconeStore

logger = logging.getLogger(__name__)

DEFAULT_DATASET_PATH = Path(__file__).with_name("dataset.json")
VALID_CATEGORIES = {"relevant", "unrelated"}
MIN_TOTAL_QUESTIONS = 10
MIN_QUESTIONS_PER_CATEGORY = 5


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class VectorSearcher(Protocol):
    def query(
        self,
        vector: list[float],
        top_k: int,
        min_score: float | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]: ...


@dataclass(frozen=True)
class EvalQuestion:
    """One labeled evaluation question."""

    id: str
    category: str
    question: str
    expected_answer: str | None
    evidence_terms: tuple[str, ...]
    expected_pages: tuple[int, ...]
    source_doc_id: str | None = None


@dataclass(frozen=True)
class LabeledCandidate:
    """One retrieved candidate with threshold-independent labels and no text."""

    chunk_id: str
    page: int
    score: float
    relevant: bool
    answer_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "page": self.page,
            "score": self.score,
            "relevant": self.relevant,
            "answer_present": self.answer_present,
        }


@dataclass(frozen=True)
class RetrievedChunkEval:
    """Evaluation labels for one retrieved chunk. No chunk text is stored."""

    chunk_id: str
    page: int
    score: float
    passed_threshold: bool
    relevant: bool
    answer_present: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "page": self.page,
            "score": self.score,
            "passed_threshold": self.passed_threshold,
            "relevant": self.relevant,
            "answer_present": self.answer_present,
        }


@dataclass(frozen=True)
class QuestionEvalResult:
    """Per-question evaluation record."""

    question_id: str
    category: str
    question: str
    retrieved: tuple[RetrievedChunkEval, ...]
    top1_similarity: float | None
    avg_top5_similarity: float | None
    context_chunk_ids: tuple[str, ...]
    relevant_retrieved: bool
    relevant_in_context: bool
    expected_answer_in_context: bool
    false_positive: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "category": self.category,
            "question": self.question,
            "retrieved_chunk_ids": [r.chunk_id for r in self.retrieved],
            "similarity_scores": [r.score for r in self.retrieved],
            "retrieved": [r.to_dict() for r in self.retrieved],
            "context_chunk_ids": list(self.context_chunk_ids),
            "top1_similarity": self.top1_similarity,
            "avg_top5_similarity": self.avg_top5_similarity,
            "relevant_retrieved": self.relevant_retrieved,
            "relevant_in_context": self.relevant_in_context,
            "expected_answer_in_context": self.expected_answer_in_context,
            "false_positive": self.false_positive,
        }


def _clean_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _contains_term(text: str, term: str) -> bool:
    return _clean_text(term) in _clean_text(text)


def _parse_question(
    raw: Any, index: int, source_doc_id: str | None = None
) -> EvalQuestion:
    if not isinstance(raw, dict):
        raise ValueError(f"Question at index {index} must be a JSON object.")
    qid = str(raw.get("id") or "").strip()
    question = str(raw.get("question") or "").strip()
    category = str(raw.get("category") or "").strip()
    if not qid:
        raise ValueError(f"Question at index {index} has no id.")
    if not question:
        raise ValueError(f"Question '{qid}' has no text.")
    if category not in VALID_CATEGORIES:
        raise ValueError(
            f"Question '{qid}' has invalid category '{category}'. "
            "Use 'relevant' or 'unrelated'."
        )

    terms_raw = raw.get("evidence_terms") or []
    pages_raw = raw.get("expected_pages") or []
    if not isinstance(terms_raw, list) or not isinstance(pages_raw, list):
        raise ValueError(f"Question '{qid}' has invalid evidence_terms or expected_pages.")
    evidence_terms = tuple(str(term).strip() for term in terms_raw if str(term).strip())
    try:
        expected_pages = tuple(int(page) for page in pages_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Question '{qid}' has a non-integer expected page.") from exc

    expected_answer_raw = raw.get("expected_answer")
    expected_answer = (
        str(expected_answer_raw).strip()
        if expected_answer_raw is not None and str(expected_answer_raw).strip()
        else None
    )

    if category == "relevant":
        if expected_answer is None:
            raise ValueError(f"Relevant question '{qid}' must state the expected answer.")
        if not evidence_terms:
            raise ValueError(f"Relevant question '{qid}' must have evidence_terms.")
        if not expected_pages or any(page < 1 for page in expected_pages):
            raise ValueError(f"Relevant question '{qid}' must have positive expected_pages.")
    else:
        if expected_answer is not None:
            raise ValueError(f"Unrelated question '{qid}' must have a null expected_answer.")
        if evidence_terms or expected_pages:
            raise ValueError(
                f"Unrelated question '{qid}' must not have evidence_terms or expected_pages."
            )

    return EvalQuestion(
        id=qid,
        category=category,
        question=question,
        expected_answer=expected_answer,
        evidence_terms=evidence_terms,
        expected_pages=expected_pages,
        source_doc_id=source_doc_id,
    )


def load_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> list[EvalQuestion]:
    """Load and validate the evaluation dataset."""
    dataset_path = Path(path)
    try:
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Cannot read evaluation dataset '{dataset_path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Evaluation dataset '{dataset_path}' is not valid JSON: {exc}") from exc

    raw_questions = payload.get("questions") if isinstance(payload, dict) else None
    if not isinstance(raw_questions, list):
        raise ValueError("Evaluation dataset must contain a 'questions' list.")

    raw_source_doc_id = payload.get("source_doc_id")
    source_doc_id: str | None = None
    if raw_source_doc_id is not None:
        if not isinstance(raw_source_doc_id, str) or not raw_source_doc_id.strip():
            raise ValueError("Dataset 'source_doc_id' must be a non-empty string.")
        source_doc_id = raw_source_doc_id.strip()

    questions = [
        _parse_question(raw, index, source_doc_id)
        for index, raw in enumerate(raw_questions)
    ]
    ids = [q.id for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Evaluation question IDs must be unique.")
    if len(questions) < MIN_TOTAL_QUESTIONS:
        raise ValueError(
            f"Evaluation dataset needs at least {MIN_TOTAL_QUESTIONS} questions."
        )
    for category in sorted(VALID_CATEGORIES):
        count = sum(1 for q in questions if q.category == category)
        if count < MIN_QUESTIONS_PER_CATEGORY:
            raise ValueError(
                f"Evaluation dataset needs at least {MIN_QUESTIONS_PER_CATEGORY} "
                f"'{category}' questions."
            )
    return questions


def _label_chunk(question: EvalQuestion, chunk: RetrievedChunk) -> tuple[bool, bool]:
    """Return (relevant, answer_present) for one chunk."""
    if question.category == "unrelated":
        return False, False
    if question.source_doc_id is not None and chunk.doc_id != question.source_doc_id:
        return False, False
    if chunk.page not in question.expected_pages:
        return False, False
    hits = [_contains_term(chunk.text, term) for term in question.evidence_terms]
    relevant = any(hits)
    answer_present = all(hits) if hits else False
    return relevant, answer_present


def retrieve_labeled_candidates(
    question: EvalQuestion,
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
) -> tuple[LabeledCandidate, ...]:
    """Embed one question and fetch top-k chunks once, with labels attached."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    vector = embedder.embed_query(question.question)
    # Query without a threshold so scores below MIN_SIMILARITY_SCORE are visible.
    # Scope the query to the dataset's source document when it is provided.
    if question.source_doc_id is not None:
        chunks = list(
            store.query(
                vector,
                top_k=top_k,
                min_score=None,
                doc_id=question.source_doc_id,
            )
        )[:top_k]
    else:
        chunks = list(store.query(vector, top_k=top_k, min_score=None))[:top_k]
    labeled: list[LabeledCandidate] = []
    for chunk in chunks:
        relevant, answer_present = _label_chunk(question, chunk)
        labeled.append(
            LabeledCandidate(
                chunk_id=chunk.chunk_id,
                page=chunk.page,
                score=float(chunk.score),
                relevant=relevant,
                answer_present=answer_present,
            )
        )
    return tuple(labeled)


def evaluate_question(
    question: EvalQuestion,
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
    min_score: float,
) -> QuestionEvalResult:
    """Retrieve top-k chunks for one question and label each result."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1.")

    candidates = retrieve_labeled_candidates(question, embedder, store, top_k)
    retrieved = [
        RetrievedChunkEval(
            chunk_id=candidate.chunk_id,
            page=candidate.page,
            score=candidate.score,
            passed_threshold=candidate.score >= min_score,
            relevant=candidate.relevant,
            answer_present=candidate.answer_present,
        )
        for candidate in candidates
    ]

    scores = [item.score for item in retrieved]
    top1 = scores[0] if scores else None
    top5 = sum(scores[:5]) / len(scores[:5]) if scores else None
    context_ids = tuple(item.chunk_id for item in retrieved if item.passed_threshold)
    relevant_retrieved = any(item.relevant for item in retrieved)
    relevant_in_context = any(
        item.relevant and item.passed_threshold for item in retrieved
    )
    answer_in_context = any(
        item.answer_present and item.passed_threshold for item in retrieved
    )
    false_positive = question.category == "unrelated" and bool(context_ids)

    return QuestionEvalResult(
        question_id=question.id,
        category=question.category,
        question=question.question,
        retrieved=tuple(retrieved),
        top1_similarity=top1,
        avg_top5_similarity=top5,
        context_chunk_ids=context_ids,
        relevant_retrieved=relevant_retrieved,
        relevant_in_context=relevant_in_context,
        expected_answer_in_context=answer_in_context,
        false_positive=false_positive,
    )


def _average(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return sum(present) / len(present)


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def evaluate_retrieval(
    questions: list[EvalQuestion],
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
    min_score: float,
) -> dict[str, Any]:
    """Evaluate all questions and return a JSON-serializable report."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between 0 and 1.")

    results = [
        evaluate_question(question, embedder, store, top_k, min_score)
        for question in questions
    ]
    relevant = [r for r in results if r.category == "relevant"]
    unrelated = [r for r in results if r.category == "unrelated"]

    relevant_retrieval_rate = _rate(
        sum(1 for r in relevant if r.relevant_in_context), len(relevant)
    )
    answer_present_rate = _rate(
        sum(1 for r in relevant if r.expected_answer_in_context), len(relevant)
    )
    false_positive_count = sum(1 for r in unrelated if r.false_positive)
    false_positive_rate = _rate(false_positive_count, len(unrelated))

    summary = {
        "top_k": top_k,
        "threshold": min_score,
        "question_counts": {
            "total": len(results),
            "relevant": len(relevant),
            "unrelated": len(unrelated),
        },
        "avg_top1_similarity": {
            "relevant": _average([r.top1_similarity for r in relevant]),
            "unrelated": _average([r.top1_similarity for r in unrelated]),
        },
        "avg_top5_similarity": {
            # Mean of each query's available top-5 scores, averaged by group.
            "relevant": _average([r.avg_top5_similarity for r in relevant]),
            "unrelated": _average([r.avg_top5_similarity for r in unrelated]),
        },
        "relevant_retrieval_rate": relevant_retrieval_rate,
        "relevant_retrieved_count": sum(1 for r in relevant if r.relevant_in_context),
        "relevant_total": len(relevant),
        "expected_answer_present_rate": answer_present_rate,
        "expected_answer_present_count": sum(
            1 for r in relevant if r.expected_answer_in_context
        ),
        "unrelated_false_positive_rate": false_positive_rate,
        "unrelated_false_positive_count": false_positive_count,
        "unrelated_total": len(unrelated),
    }
    return {"summary": summary, "results": [r.to_dict() for r in results]}


def format_report(report: dict[str, Any]) -> str:
    """Format the report for the terminal. Never print chunk text."""
    summary = report["summary"]
    counts = summary["question_counts"]

    def fmt(value: float | None, digits: int = 4) -> str:
        return "n/a" if value is None else f"{value:.{digits}f}"

    def rate(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.3f}"

    lines = [
        "Retrieval evaluation",
        f"Questions: {counts['relevant']} relevant, {counts['unrelated']} unrelated",
        f"TOP_K={summary['top_k']}, threshold={summary['threshold']}",
        "",
        "Summary",
        f"  Average top-1 similarity (relevant):   {fmt(summary['avg_top1_similarity']['relevant'])}",
        f"  Average top-1 similarity (unrelated):  {fmt(summary['avg_top1_similarity']['unrelated'])}",
        f"  Average top-5 similarity (relevant):   {fmt(summary['avg_top5_similarity']['relevant'])}",
        f"  Average top-5 similarity (unrelated):  {fmt(summary['avg_top5_similarity']['unrelated'])}",
        f"  Relevant retrieval rate:               {rate(summary['relevant_retrieval_rate'])} "
        f"({summary['relevant_retrieved_count']}/{summary['relevant_total']})",
        f"  Expected answer present in context:    {rate(summary['expected_answer_present_rate'])} "
        f"({summary['expected_answer_present_count']}/{summary['relevant_total']})",
        f"  Unrelated false-positive rate:         {rate(summary['unrelated_false_positive_rate'])} "
        f"({summary['unrelated_false_positive_count']}/{summary['unrelated_total']})",
        "",
        "Per question",
    ]
    for result in report["results"]:
        lines.append(
            f"  {result['question_id']} [{result['category']}] "
            f"top1={fmt(result['top1_similarity'])} "
            f"top5={fmt(result['avg_top5_similarity'])} "
            f"retrieved={len(result['retrieved'])} "
            f"context={len(result['context_chunk_ids'])} "
            f"relevant_retrieved={'yes' if result['relevant_retrieved'] else 'no'} "
            f"answer_in_context={'yes' if result['expected_answer_in_context'] else 'no'} "
            f"false_positive={'yes' if result['false_positive'] else 'no'}"
        )
        for item in result["retrieved"]:
            lines.append(
                f"    chunk={item['chunk_id']} page={item['page']} "
                f"score={item['score']:.4f} "
                f"pass={'yes' if item['passed_threshold'] else 'no'} "
                f"relevant={'yes' if item['relevant'] else 'no'} "
                f"answer={'yes' if item['answer_present'] else 'no'}"
            )
    return "\n".join(lines)


def run_evaluation(
    settings: Settings,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    *,
    top_k: int | None = None,
    min_score: float | None = None,
    embedder: QueryEmbedder | None = None,
    store: VectorSearcher | None = None,
) -> dict[str, Any]:
    """Run retrieval evaluation against the configured Pinecone index.

    This function only reads from Pinecone. It does not ingest, upsert, or
    delete documents. Optional ``top_k`` and ``min_score`` change only this
    evaluation report; they do not change the application settings.
    """
    questions = load_dataset(dataset_path)
    effective_top_k = settings.top_k if top_k is None else top_k
    effective_min_score = (
        settings.min_similarity_score if min_score is None else min_score
    )

    owns_embedder = embedder is None
    if embedder is None:
        embedder = GeminiEmbedder(
            api_key=settings.require_gemini(),
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=batch_size_for_rate(settings.gemini_embed_texts_per_minute),
            texts_per_minute=settings.gemini_embed_texts_per_minute,
            max_retries=settings.gemini_embed_max_retries,
        )
    if store is None:
        store = PineconeStore(
            api_key=settings.require_pinecone(),
            index_name=settings.pinecone_index_name,
            namespace=settings.pinecone_namespace,
            dimension=settings.embedding_dimension,
            cloud=settings.pinecone_cloud,
            region=settings.pinecone_region,
        )
        store.ensure_ready(create=False)

    try:
        return evaluate_retrieval(
            questions,
            embedder,
            store,
            top_k=effective_top_k,
            min_score=effective_min_score,
        )
    finally:
        close = getattr(embedder, "close", None)
        if owns_embedder and callable(close):
            close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval quality on a labeled question dataset."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="Path to the evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of results to evaluate. Defaults to TOP_K from settings.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Threshold used in the report. Defaults to MIN_SIMILARITY_SCORE. "
        "This does not change application settings.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write the full JSON report (no document text).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    try:
        settings = load_settings()
        report = run_evaluation(
            settings,
            args.dataset,
            top_k=args.top_k,
            min_score=args.threshold,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # show a clear message instead of a traceback
        logger.debug("Retrieval evaluation failed", exc_info=True)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_report(report))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
