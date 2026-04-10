"""Error analysis utilities for evaluation results."""

from __future__ import annotations

from typing import Any


def generate_error_report(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the incorrect results with diagnostic info."""
    errors: list[dict[str, Any]] = []
    for r in results:
        correct = (
            r["clarification_correct"]
            if r["expects_clarification"]
            else r["api_correct"]
        )
        if not correct:
            errors.append(
                {
                    "query_id": r["query_id"],
                    "query": r["query"],
                    "difficulty": r.get("difficulty", ""),
                    "problem_types": r.get("problem_types", []),
                    "expected_api": r["expected_api"],
                    "expected_domain": r["expected_domain"],
                    "expects_clarification": r["expects_clarification"],
                    "predicted_api": r["predicted_api"],
                    "predicted_domain": r["predicted_domain"],
                    "predicted_clarification": r["predicted_clarification"],
                    "confidence": r.get("confidence", 0),
                    "reasoning": r.get("reasoning", ""),
                }
            )
    return errors


def summarize_errors_by_type(errors: list[dict[str, Any]]) -> dict[str, int]:
    """Count errors by problem type."""
    counts: dict[str, int] = {}
    for e in errors:
        for pt in e.get("problem_types", []):
            counts[pt] = counts.get(pt, 0) + 1
    return counts
