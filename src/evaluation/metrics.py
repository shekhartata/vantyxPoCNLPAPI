"""Evaluation metrics for the API routing system."""

from __future__ import annotations

from typing import Any


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute aggregate metrics from per-query evaluation results.

    Each result dict must contain:
        query_id, query, expected_api, expected_domain, expects_clarification,
        predicted_api, predicted_domain, predicted_clarification,
        api_correct, domain_correct, clarification_correct
    """
    total = len(results)
    if total == 0:
        return {"total_queries": 0}

    # Separate clarification-expected from API-expected
    clarify_cases = [r for r in results if r["expects_clarification"]]
    api_cases = [r for r in results if not r["expects_clarification"]]

    # API accuracy (only on cases where a specific API is expected)
    api_correct = sum(1 for r in api_cases if r["api_correct"])
    api_accuracy = api_correct / len(api_cases) if api_cases else 0.0

    # Domain accuracy (only on cases where a specific domain is expected)
    domain_cases = [r for r in api_cases if r["expected_domain"]]
    domain_correct = sum(1 for r in domain_cases if r["domain_correct"])
    domain_accuracy = domain_correct / len(domain_cases) if domain_cases else 0.0

    # Clarification correctness: system asked for clarification when it should have
    clarify_correct = sum(1 for r in clarify_cases if r["clarification_correct"])
    clarification_accuracy = clarify_correct / len(clarify_cases) if clarify_cases else 0.0

    # Forced-error rate: system picked an API when it should have clarified
    forced_errors = sum(
        1 for r in clarify_cases if not r["predicted_clarification"]
    )
    forced_error_rate = forced_errors / len(clarify_cases) if clarify_cases else 0.0

    # Ambiguity recall: of all clarification-expected, how many did the system clarify?
    ambiguity_recall = clarification_accuracy

    # Ambiguity precision: of all system clarifications, how many were correct?
    all_predicted_clarifications = [r for r in results if r["predicted_clarification"]]
    true_positive_clarifications = sum(
        1 for r in all_predicted_clarifications if r["expects_clarification"]
    )
    ambiguity_precision = (
        true_positive_clarifications / len(all_predicted_clarifications)
        if all_predicted_clarifications
        else 0.0
    )

    return {
        "total_queries": total,
        "api_cases": len(api_cases),
        "clarify_cases": len(clarify_cases),
        "api_accuracy": round(api_accuracy, 4),
        "domain_accuracy": round(domain_accuracy, 4),
        "clarification_accuracy": round(clarification_accuracy, 4),
        "forced_error_rate": round(forced_error_rate, 4),
        "ambiguity_recall": round(ambiguity_recall, 4),
        "ambiguity_precision": round(ambiguity_precision, 4),
    }
