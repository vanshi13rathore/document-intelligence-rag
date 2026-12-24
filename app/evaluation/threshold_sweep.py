"""Threshold sensitivity analysis for retrieval on the evaluation dataset.

Each question is embedded and queried once. All thresholds are then evaluated
from the saved candidate scores, so Gemini and Pinecone are not called again
for each threshold. This module does not change production settings or the
production retrieval pipeline.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config import ConfigError, Settings, load_settings
from app.embeddings.embedder import GeminiEmbedder, batch_size_for_rate
from app.evaluation.retrieval_eval import (
    DEFAULT_DATASET_PATH,
    EvalQuestion,
    LabeledCandidate,
    QueryEmbedder,
    VectorSearcher,
    load_dataset,
    retrieve_labeled_candidates,
)
from app.vector_store.pinecone_store import PineconeStore

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
)


@dataclass(frozen=True)
class CollectedQuestion:
    """One question with its retrieved candidates, collected once."""

    question: EvalQuestion
    candidates: tuple[LabeledCandidate, ...]


def parse_thresholds(raw: str) -> tuple[float, ...]:
    """Parse a comma-separated threshold list and validate every value."""
    thresholds: list[float] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Threshold '{text}' is not a number.") from exc
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Threshold {value} must be between 0 and 1.")
        thresholds.append(value)
    if not thresholds:
        raise ValueError("Give at least one threshold.")
    return tuple(thresholds)


def _validate_thresholds(thresholds: tuple[float, ...] | list[float]) -> tuple[float, ...]:
    values = tuple(float(value) for value in thresholds)
    if not values:
        raise ValueError("Give at least one threshold.")
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Threshold {value} must be between 0 and 1.")
    return values


def collect_candidates(
    questions: list[EvalQuestion],
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
) -> list[CollectedQuestion]:
    """Embed and query each question exactly once."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    return [
        CollectedQuestion(
            question=question,
            candidates=retrieve_labeled_candidates(question, embedder, store, top_k),
        )
        for question in questions
    ]


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def sweep_thresholds(
    collected: list[CollectedQuestion],
    thresholds: tuple[float, ...] | list[float],
) -> dict[str, Any]:
    """Evaluate query-level and candidate-level metrics for each threshold."""
    threshold_values = _validate_thresholds(thresholds)
    relevant_questions = [item for item in collected if item.question.category == "relevant"]
    unrelated_questions = [item for item in collected if item.question.category == "unrelated"]

    threshold_results: list[dict[str, Any]] = []
    for threshold in threshold_values:
        per_question: list[dict[str, Any]] = []
        relevant_candidates_total = 0
        relevant_candidates_retained = 0
        unrelated_candidates_total = 0
        unrelated_candidates_retained = 0
        relevant_with_useful = 0
        relevant_losing_all_useful = 0
        relevant_answer_present = 0
        unrelated_with_any = 0

        for item in collected:
            question = item.question
            candidates = item.candidates
            retained = [candidate for candidate in candidates if candidate.score >= threshold]
            useful_in_top_k = [candidate for candidate in candidates if candidate.relevant]
            useful_retained = [candidate for candidate in retained if candidate.relevant]
            any_retained = bool(retained)
            answer_present_retained = any(
                candidate.answer_present and candidate.score >= threshold
                for candidate in candidates
            )

            if question.category == "relevant":
                relevant_candidates_total += len(candidates)
                relevant_candidates_retained += len(retained)
                if useful_retained:
                    relevant_with_useful += 1
                else:
                    relevant_losing_all_useful += 1
                if answer_present_retained:
                    relevant_answer_present += 1
            else:
                unrelated_candidates_total += len(candidates)
                unrelated_candidates_retained += len(retained)
                if any_retained:
                    unrelated_with_any += 1

            per_question.append(
                {
                    "question_id": question.id,
                    "category": question.category,
                    "candidate_count": len(candidates),
                    "retained_count": len(retained),
                    "candidate_retention_rate": _rate(len(retained), len(candidates)),
                    "retained_chunk_ids": [candidate.chunk_id for candidate in retained],
                    "useful_candidate_count": len(useful_in_top_k),
                    "useful_retained_count": len(useful_retained),
                    "useful_chunk_retained": bool(useful_retained)
                    if question.category == "relevant"
                    else False,
                    "lose_all_useful_chunks": question.category == "relevant"
                    and not useful_retained,
                    "any_retained": any_retained,
                    "false_positive": question.category == "unrelated" and any_retained,
                    "answer_present_retained": answer_present_retained,
                }
            )

        query_level = {
            "relevant_queries_total": len(relevant_questions),
            "relevant_queries_with_useful_chunk": relevant_with_useful,
            "relevant_query_recall": _rate(relevant_with_useful, len(relevant_questions)),
            "relevant_queries_losing_all_useful_chunks": relevant_losing_all_useful,
            "relevant_queries_with_answer_present": relevant_answer_present,
            "unrelated_queries_total": len(unrelated_questions),
            "unrelated_queries_with_any_chunk": unrelated_with_any,
            "unrelated_false_positive_rate": _rate(
                unrelated_with_any, len(unrelated_questions)
            ),
        }
        candidate_level = {
            "relevant_queries": {
                "total_candidates": relevant_candidates_total,
                "retained_candidates": relevant_candidates_retained,
                "retention_rate": _rate(
                    relevant_candidates_retained, relevant_candidates_total
                ),
            },
            "unrelated_queries": {
                "total_candidates": unrelated_candidates_total,
                "retained_candidates": unrelated_candidates_retained,
                "retention_rate": _rate(
                    unrelated_candidates_retained, unrelated_candidates_total
                ),
            },
        }
        threshold_results.append(
            {
                "threshold": threshold,
                "query_level": query_level,
                "candidate_level": candidate_level,
                "per_question": per_question,
            }
        )

    return {
        "top_k": None,  # filled by evaluate_threshold_sweep
        "thresholds": list(threshold_values),
        "question_counts": {
            "total": len(collected),
            "relevant": len(relevant_questions),
            "unrelated": len(unrelated_questions),
        },
        "questions": [
            {
                "question_id": item.question.id,
                "category": item.question.category,
                "candidates": [candidate.to_dict() for candidate in item.candidates],
            }
            for item in collected
        ],
        "results": threshold_results,
    }


def evaluate_threshold_sweep(
    questions: list[EvalQuestion],
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
    thresholds: tuple[float, ...] | list[float] = DEFAULT_THRESHOLDS,
) -> dict[str, Any]:
    """Collect candidates once, then evaluate every threshold."""
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0.")
    collected = collect_candidates(questions, embedder, store, top_k)
    report = sweep_thresholds(collected, thresholds)
    report["top_k"] = top_k
    return report


def collect_and_evaluate(
    questions: list[EvalQuestion],
    embedder: QueryEmbedder,
    store: VectorSearcher,
    top_k: int,
    thresholds: tuple[float, ...] | list[float],
) -> tuple[dict[str, Any], list[CollectedQuestion]]:
    """Internal helper that also returns collected candidates for tests."""
    collected = collect_candidates(questions, embedder, store, top_k)
    report = sweep_thresholds(collected, thresholds)
    report["top_k"] = top_k
    return report, collected


def format_sweep_report(report: dict[str, Any]) -> str:
    """Format sweep results. Never print chunk text."""
    counts = report["question_counts"]

    def pct(value: float | None) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    lines = [
        "Threshold sensitivity analysis",
        f"Questions: {counts['relevant']} relevant, {counts['unrelated']} unrelated",
        f"TOP_K={report['top_k']}",
        "A useful chunk is a chunk labeled relevant for an answerable question.",
        "Query-level metrics count questions. Candidate-level metrics count chunks.",
        "",
        "Summary table",
        "Threshold | Relevant recall | Lose all useful | Unrelated FP | "
        "Relevant candidate retention | Unrelated candidate retention",
    ]
    for result in report["results"]:
        threshold = result["threshold"]
        query = result["query_level"]
        candidates = result["candidate_level"]
        rel_cand = candidates["relevant_queries"]
        unrel_cand = candidates["unrelated_queries"]
        lines.append(
            f"{threshold:.2f}      | "
            f"{pct(query['relevant_query_recall']):5s} "
            f"({query['relevant_queries_with_useful_chunk']}/{query['relevant_queries_total']})   | "
            f"{query['relevant_queries_losing_all_useful_chunks']:15d} | "
            f"{pct(query['unrelated_false_positive_rate']):5s} "
            f"({query['unrelated_queries_with_any_chunk']}/{query['unrelated_queries_total']}) | "
            f"{pct(rel_cand['retention_rate']):5s} "
            f"({rel_cand['retained_candidates']}/{rel_cand['total_candidates']}) | "
            f"{pct(unrel_cand['retention_rate']):5s} "
            f"({unrel_cand['retained_candidates']}/{unrel_cand['total_candidates']})"
        )

    for result in report["results"]:
        threshold = result["threshold"]
        query = result["query_level"]
        candidates = result["candidate_level"]
        rel_cand = candidates["relevant_queries"]
        unrel_cand = candidates["unrelated_queries"]
        lines.extend(
            [
                "",
                f"Threshold {threshold:.2f}",
                "  Query level:",
                f"    Relevant-query recall: {pct(query['relevant_query_recall'])} "
                f"({query['relevant_queries_with_useful_chunk']}/{query['relevant_queries_total']})",
                f"    Relevant queries losing all useful chunks: "
                f"{query['relevant_queries_losing_all_useful_chunks']}",
                f"    Relevant queries with expected answer retained: "
                f"{query['relevant_queries_with_answer_present']}/{query['relevant_queries_total']}",
                f"    Unrelated-query false-positive rate: "
                f"{pct(query['unrelated_false_positive_rate'])} "
                f"({query['unrelated_queries_with_any_chunk']}/{query['unrelated_queries_total']})",
                f"    Unrelated queries retaining any chunks: "
                f"{query['unrelated_queries_with_any_chunk']}/{query['unrelated_queries_total']}",
                "  Candidate level:",
                f"    Relevant-query candidates: {pct(rel_cand['retention_rate'])} retained "
                f"({rel_cand['retained_candidates']}/{rel_cand['total_candidates']})",
                f"    Unrelated-query candidates: {pct(unrel_cand['retention_rate'])} retained "
                f"({unrel_cand['retained_candidates']}/{unrel_cand['total_candidates']})",
                "  Per question:",
            ]
        )
        for item in result["per_question"]:
            if item["category"] == "relevant":
                lines.append(
                    f"    {item['question_id']} [relevant] retained "
                    f"{item['retained_count']}/{item['candidate_count']} "
                    f"useful_retained={item['useful_retained_count']}/"
                    f"{item['useful_candidate_count']} "
                    f"lose_all_useful={'yes' if item['lose_all_useful_chunks'] else 'no'} "
                    f"answer_retained={'yes' if item['answer_present_retained'] else 'no'}"
                )
            else:
                lines.append(
                    f"    {item['question_id']} [unrelated] retained "
                    f"{item['retained_count']}/{item['candidate_count']} "
                    f"any_retained={'yes' if item['any_retained'] else 'no'} "
                    f"false_positive={'yes' if item['false_positive'] else 'no'}"
                )
    return "\n".join(lines)


def run_threshold_sweep(
    settings: Settings,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    *,
    top_k: int | None = None,
    thresholds: tuple[float, ...] | list[float] | None = None,
    embedder: QueryEmbedder | None = None,
    store: VectorSearcher | None = None,
) -> dict[str, Any]:
    """Run the threshold sweep against the configured Pinecone index.

    Only reads from Pinecone. Each question is embedded and queried once.
    ``top_k`` changes only this report, not the application settings.
    """
    questions = load_dataset(dataset_path)
    effective_top_k = settings.top_k if top_k is None else top_k
    effective_thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds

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
        return evaluate_threshold_sweep(
            questions,
            embedder,
            store,
            top_k=effective_top_k,
            thresholds=effective_thresholds,
        )
    finally:
        close = getattr(embedder, "close", None)
        if owns_embedder and callable(close):
            close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval metrics across several similarity thresholds."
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
        "--thresholds",
        default=",".join(f"{value:.2f}" for value in DEFAULT_THRESHOLDS),
        help="Comma-separated thresholds between 0 and 1.",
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
        thresholds = parse_thresholds(args.thresholds)
        settings = load_settings()
        report = run_threshold_sweep(
            settings,
            args.dataset,
            top_k=args.top_k,
            thresholds=thresholds,
        )
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # show a clear message instead of a traceback
        logger.debug("Threshold sweep failed", exc_info=True)
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_sweep_report(report))
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
