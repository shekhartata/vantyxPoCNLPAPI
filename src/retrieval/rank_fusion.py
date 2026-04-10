"""Weighted Reciprocal Rank Fusion across the three retrieval branches."""

from __future__ import annotations

from src.config import settings
from src.models.routing_result import RetrievalHit
from src.utils.logging import get_logger

logger = get_logger(__name__)


def reciprocal_rank_fusion(
    branches: dict[str, list[RetrievalHit]],
    weights: dict[str, float] | None = None,
    k: int | None = None,
    top_n: int | None = None,
) -> list[dict]:
    """
    Fuse results from multiple branches using weighted RRF.

    Returns a list of dicts:
        [{"api_tool_id": ..., "ai_name": ..., "domain": ..., "fused_score": ...}, ...]
    sorted by descending fused_score, truncated to *top_n*.
    """
    k = k or settings.RRF_K
    top_n = top_n or settings.FUSED_TOP_N
    weights = weights or {
        "intent": settings.W_INTENT,
        "examples": settings.W_EXAMPLES,
        "lexical": settings.W_LEXICAL,
    }

    scores: dict[str, float] = {}
    meta: dict[str, dict] = {}

    for branch_name, hits in branches.items():
        w = weights.get(branch_name, 0.0)
        for hit in hits:
            rrf_contribution = w * (1.0 / (k + hit.rank))
            key = hit.api_tool_id
            scores[key] = scores.get(key, 0.0) + rrf_contribution
            if key not in meta:
                meta[key] = {"ai_name": hit.ai_name, "domain": hit.domain}

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]

    results = []
    for api_tool_id, fused_score in ranked:
        results.append(
            {
                "api_tool_id": api_tool_id,
                "ai_name": meta[api_tool_id]["ai_name"],
                "domain": meta[api_tool_id]["domain"],
                "fused_score": round(fused_score, 6),
            }
        )

    logger.debug("RRF top-%d: %s", top_n, [(r["ai_name"], r["domain"], r["fused_score"]) for r in results])
    return results
