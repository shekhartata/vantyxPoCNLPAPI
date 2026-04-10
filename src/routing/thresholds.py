"""Configurable decision thresholds for the routing layer."""

from __future__ import annotations

from src.config import settings


class RoutingThresholds:
    """Encapsulates all tunable thresholds for the decision engine."""

    def __init__(
        self,
        min_accept_confidence: float | None = None,
        clarify_if_top_gap_below: float | None = None,
        short_query_token_threshold: int | None = None,
        short_query_confidence_threshold: float | None = None,
    ):
        self.min_accept_confidence = min_accept_confidence or settings.MIN_ACCEPT_CONFIDENCE
        self.clarify_if_top_gap_below = clarify_if_top_gap_below or settings.CLARIFY_IF_TOP_GAP_BELOW
        self.short_query_token_threshold = short_query_token_threshold or settings.SHORT_QUERY_TOKEN_THRESHOLD
        self.short_query_confidence_threshold = (
            short_query_confidence_threshold or settings.SHORT_QUERY_CONFIDENCE_THRESHOLD
        )
