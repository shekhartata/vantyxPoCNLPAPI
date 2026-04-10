"""LLM-based structured reranker — the decisive layer."""

from __future__ import annotations

import json
from typing import Any

from openai import OpenAI

from src.config import settings
from src.models.api_schema import EnrichedApiDoc
from src.rerank.prompts import RERANKER_SYSTEM_PROMPT, build_reranker_user_prompt
from src.utils.logging import get_logger

logger = get_logger(__name__)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _client


_RERANKER_FIELDS = [
    "api_tool_id", "ai_name", "domain", "function_name", "user_intents",
    "intent_text", "usage_text", "examples_text", "negative_text",
    "disambiguation_notes", "clarification_hint", "fused_score",
]


def _enrich_candidates(
    fused: list[dict], doc_map: dict[str, EnrichedApiDoc]
) -> list[dict]:
    """Merge fused candidates with enriched doc fields for the reranker prompt.

    When the fused candidates already carry enriched fields (MongoDB backend)
    those are used directly.  Otherwise fields are looked up from doc_map
    (in-memory backend).
    """
    enriched: list[dict] = []
    for item in fused:
        # If the fused dict already has enriched fields (MongoDB path), use them
        if "intent_text" in item:
            enriched.append({k: item.get(k, "") for k in _RERANKER_FIELDS})
            continue

        # Otherwise look up from the in-memory doc_map
        doc = doc_map.get(item.get("api_tool_id", ""))
        if doc is None:
            continue
        entry: dict = {
            "fused_score": item.get("fused_score", 0.0),
        }
        for field in _RERANKER_FIELDS:
            if field == "fused_score":
                continue
            entry[field] = getattr(doc, field, "")
        enriched.append(entry)
    return enriched


def rerank_candidates(
    query: str,
    fused_candidates: list[dict],
    doc_map: dict[str, EnrichedApiDoc],
) -> dict[str, Any]:
    """
    Call the LLM to rerank candidates and return a structured decision.

    Returns the parsed JSON dict from the model, or a fallback on failure.
    """
    enriched = _enrich_candidates(fused_candidates, doc_map)
    if not enriched:
        return _fallback_result("No candidates to rerank.")

    user_prompt = build_reranker_user_prompt(query, enriched)

    client = _get_client()
    try:
        resp = client.chat.completions.create(
            model=settings.RERANK_MODEL,
            temperature=0.0,
            messages=[
                {"role": "system", "content": RERANKER_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content or "{}"
        result = json.loads(raw)
        logger.debug("Reranker raw output: %s", raw[:500])
        return result
    except Exception as exc:
        logger.error("Reranker LLM call failed: %s", exc)
        return _fallback_result(str(exc))


def _fallback_result(reason: str) -> dict[str, Any]:
    return {
        "best_api_tool_id": None,
        "best_ai_name": None,
        "best_domain": None,
        "confidence": 0.0,
        "needs_clarification": True,
        "clarification_question": "Non sono riuscito a determinare l'API corretta. Puoi riformulare la richiesta?",
        "reasoning_summary": f"Fallback: {reason}",
        "candidate_scores": [],
    }
