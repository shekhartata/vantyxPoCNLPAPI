"""Ambiguity detection and clarification logic."""

from __future__ import annotations

from typing import Any

from src.routing.thresholds import RoutingThresholds
from src.utils.logging import get_logger
from src.utils.text import count_tokens

logger = get_logger(__name__)


def check_ambiguity(
    query: str,
    reranker_output: dict[str, Any],
    thresholds: RoutingThresholds,
) -> dict[str, Any]:
    """
    Apply post-reranker ambiguity rules.

    Returns a dict with ``needs_clarification``, ``clarification_question``,
    and ``reason`` (for logging).  If the reranker already flagged clarification,
    that decision is preserved.
    """
    # If the reranker already says clarify, respect it
    if reranker_output.get("needs_clarification"):
        return {
            "needs_clarification": True,
            "clarification_question": reranker_output.get("clarification_question"),
            "reason": "reranker_flagged",
        }

    confidence = float(reranker_output.get("confidence", 0.0))
    candidate_scores = reranker_output.get("candidate_scores", [])

    # Rule 1: confidence below hard minimum
    if confidence < thresholds.min_accept_confidence:
        return {
            "needs_clarification": True,
            "clarification_question": reranker_output.get(
                "clarification_question",
                "Puoi essere più specifico nella tua richiesta?",
            ),
            "reason": f"confidence {confidence:.2f} < min {thresholds.min_accept_confidence}",
        }

    # Rule 2: top-2 gap too small
    if len(candidate_scores) >= 2:
        sorted_scores = sorted(
            candidate_scores, key=lambda c: float(c.get("score", 0)), reverse=True
        )
        top1 = float(sorted_scores[0].get("score", 0))
        top2 = float(sorted_scores[1].get("score", 0))
        gap = top1 - top2
        if gap < thresholds.clarify_if_top_gap_below:
            # check if different domains or intents
            return {
                "needs_clarification": True,
                "clarification_question": reranker_output.get(
                    "clarification_question",
                    "Ci sono più opzioni possibili. Puoi fornire più dettagli?",
                ),
                "reason": f"top gap {gap:.3f} < {thresholds.clarify_if_top_gap_below}",
            }

    # Rule 3: ultra-short query with moderate confidence
    token_count = count_tokens(query)
    if (
        token_count <= thresholds.short_query_token_threshold
        and confidence < thresholds.short_query_confidence_threshold
    ):
        return {
            "needs_clarification": True,
            "clarification_question": reranker_output.get(
                "clarification_question",
                "La richiesta è molto breve. Puoi specificare cosa intendi?",
            ),
            "reason": (
                f"short query ({token_count} tokens) "
                f"with confidence {confidence:.2f} < {thresholds.short_query_confidence_threshold}"
            ),
        }

    # No ambiguity detected
    return {
        "needs_clarification": False,
        "clarification_question": None,
        "reason": "accepted",
    }
