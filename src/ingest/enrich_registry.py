"""Schema enrichment — generate derived semantic fields from raw API docs."""

from __future__ import annotations

import re

from src.models.api_schema import ApiDoc, EnrichedApiDoc
from src.utils.logging import get_logger
from src.utils.text import extract_entities, extract_verbs

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Family detection heuristic
# ---------------------------------------------------------------------------
_FAMILY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("commesse", re.compile(r"commess[aei]", re.IGNORECASE)),
    ("ore", re.compile(r"\bore\b", re.IGNORECASE)),
    ("users", re.compile(r"(utent[ei]|user[s]?|dipendent[ei])", re.IGNORECASE)),
    ("clienti", re.compile(r"client[ei]", re.IGNORECASE)),
    ("fatture", re.compile(r"fattur[aei]", re.IGNORECASE)),
    ("ferie", re.compile(r"feri[ae]|permess[oi]", re.IGNORECASE)),
    ("progetti", re.compile(r"proget[ti]", re.IGNORECASE)),
    ("assenze", re.compile(r"assenz[ae]|presenz[ae]", re.IGNORECASE)),
]


def _detect_family(doc: ApiDoc) -> str:
    blob = f"{doc.ai_name} {doc.ai_description} {' '.join(doc.positive_examples)}"
    for family, pattern in _FAMILY_PATTERNS:
        if pattern.search(blob):
            return family
    return doc.ai_name.split("_")[-1] if "_" in doc.ai_name else ""


# ---------------------------------------------------------------------------
# Per-field builders
# ---------------------------------------------------------------------------

def _build_intent_text(doc: ApiDoc) -> str:
    parts = [doc.ai_name.replace("_", " "), doc.ai_description]
    if doc.user_intents:
        parts.append("Intents: " + ", ".join(doc.user_intents))
    if doc.business_goal:
        parts.append(doc.business_goal)
    if doc.disambiguation_notes:
        parts.append(doc.disambiguation_notes)
    parts.append(f"Domain: {doc.domain}")
    return ". ".join(p for p in parts if p).strip()


def _build_usage_text(doc: ApiDoc) -> str:
    parts: list[str] = []
    if doc.positive_examples:
        parts.append("Example queries: " + " | ".join(doc.positive_examples))
    if doc.business_goal:
        parts.append("Goal: " + doc.business_goal)
    return " ".join(parts).strip()


def _build_parameter_text(doc: ApiDoc) -> str:
    if not doc.parameter_mappings:
        return "No parameters."
    items = [f"{k}: {v.ai_description}" for k, v in doc.parameter_mappings.items() if v.ai_description]
    return "Parameters: " + ", ".join(items) if items else "No parameters."


def _build_examples_text(doc: ApiDoc) -> str:
    return " | ".join(doc.positive_examples) if doc.positive_examples else ""


def _build_negative_text(doc: ApiDoc) -> str:
    return " | ".join(doc.negative_examples) if doc.negative_examples else ""


def _build_clarification_hint(doc: ApiDoc, family: str) -> str:
    if not doc.disambiguation_notes:
        return ""
    domain = doc.domain
    name = doc.ai_name
    return (
        f"When the query mentions '{family or name}' without enough context, "
        f"clarify whether the user means the {domain} version of {name} or another domain."
    )


# ---------------------------------------------------------------------------
# Main enrichment
# ---------------------------------------------------------------------------

def enrich_api_doc(doc: ApiDoc) -> EnrichedApiDoc:
    """Generate all derived fields for a single API doc."""
    family = _detect_family(doc)

    text_sources = [
        doc.ai_name, doc.ai_description,
        *doc.positive_examples, *doc.negative_examples,
        doc.business_goal, doc.disambiguation_notes,
        " ".join(doc.user_intents),
    ]
    verbs = extract_verbs(text_sources)
    entities = extract_entities(text_sources)

    return EnrichedApiDoc(
        # pass-through originals
        api_tool_id=doc.api_tool_id,
        domain=doc.domain,
        enabled=doc.enabled,
        ai_name=doc.ai_name,
        ai_description=doc.ai_description,
        function_name=doc.function_name,
        parameter_mappings=doc.parameter_mappings,
        search_text=doc.search_text,
        positive_examples=doc.positive_examples,
        negative_examples=doc.negative_examples,
        user_intents=doc.user_intents,
        business_goal=doc.business_goal,
        disambiguation_notes=doc.disambiguation_notes,
        # derived
        intent_text=_build_intent_text(doc),
        usage_text=_build_usage_text(doc),
        parameter_text=_build_parameter_text(doc),
        examples_text=_build_examples_text(doc),
        negative_text=_build_negative_text(doc),
        verbs=verbs,
        entities=entities,
        clarification_hint=_build_clarification_hint(doc, family),
        api_family=family,
    )


def enrich_registry(docs: list[ApiDoc]) -> list[EnrichedApiDoc]:
    enriched = [enrich_api_doc(d) for d in docs]
    logger.info("Enriched %d API docs", len(enriched))
    return enriched
