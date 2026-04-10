"""Evaluation runner — routes all eval queries and computes metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import settings
from src.evaluation.error_analysis import generate_error_report, summarize_errors_by_type
from src.evaluation.metrics import compute_metrics
from src.ingest.load_eval import EvalQuery, load_eval_queries
from src.models.routing_result import RoutingResult
from src.routing.router import ApiRouter
from src.utils.logging import get_logger

logger = get_logger(__name__)


def evaluate_single(
    router: ApiRouter, eq: EvalQuery
) -> dict[str, Any]:
    """Run one eval query and return structured result."""
    result: RoutingResult = router.route_query(eq.query)

    predicted_api = result.selected_ai_name
    predicted_domain = result.selected_domain
    predicted_clarification = result.needs_clarification

    if eq.expects_clarification:
        api_correct = False
        domain_correct = False
        clarification_correct = predicted_clarification
    else:
        api_correct = (predicted_api == eq.expected_api) and not predicted_clarification
        domain_correct = (predicted_domain == eq.expected_domain)
        clarification_correct = not predicted_clarification

    return {
        "query_id": eq.id,
        "query": eq.query,
        "difficulty": eq.difficulty,
        "problem_types": eq.problem_types,
        "expected_api": eq.expected_api,
        "expected_domain": eq.expected_domain,
        "expects_clarification": eq.expects_clarification,
        "predicted_api": predicted_api,
        "predicted_domain": predicted_domain,
        "predicted_clarification": predicted_clarification,
        "clarification_question": result.clarification_question,
        "confidence": result.confidence,
        "reasoning": result.reasoning_summary,
        "api_correct": api_correct,
        "domain_correct": domain_correct,
        "clarification_correct": clarification_correct,
    }


def run_eval(
    router: ApiRouter | None = None,
    eval_path: Path | None = None,
) -> dict[str, Any]:
    """Run full evaluation and return metrics + per-query results."""
    if router is None:
        router = ApiRouter()
        router.initialize()

    eval_queries = load_eval_queries(eval_path or settings.EVAL_PATH)

    per_query: list[dict[str, Any]] = []
    for i, eq in enumerate(eval_queries, start=1):
        logger.info("Eval [%d/%d] %s: %r", i, len(eval_queries), eq.id, eq.query)
        row = evaluate_single(router, eq)
        status = "CORRECT" if (
            row["clarification_correct"] if row["expects_clarification"] else row["api_correct"]
        ) else "WRONG"
        logger.info(
            "  → %s | predicted=%s/%s clarify=%s conf=%.2f",
            status,
            row["predicted_api"],
            row["predicted_domain"],
            row["predicted_clarification"],
            row["confidence"],
        )
        per_query.append(row)

    metrics = compute_metrics(per_query)
    errors = generate_error_report(per_query)
    error_summary = summarize_errors_by_type(errors)

    report = {
        "metrics": metrics,
        "error_summary_by_problem_type": error_summary,
        "errors": errors,
        "examples": per_query,
    }

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(json.dumps(metrics, indent=2))
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for e in errors:
            print(f"  {e['query_id']}: {e['query']!r}")
            print(f"    expected={e['expected_api']}/{e['expected_domain']} clarify={e['expects_clarification']}")
            print(f"    got     ={e['predicted_api']}/{e['predicted_domain']} clarify={e['predicted_clarification']}")
    print("=" * 60)

    return report


def main() -> None:
    report = run_eval()
    out_path = settings.PROJECT_ROOT / "eval_results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("Full results written to %s", out_path)


if __name__ == "__main__":
    main()
