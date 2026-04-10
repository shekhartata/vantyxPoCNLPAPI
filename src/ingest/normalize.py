"""Normalize raw API docs — fix nulls, whitespace, casing, arrays."""

from __future__ import annotations

from src.models.api_schema import ApiDoc
from src.utils.text import normalize_whitespace


def normalize_doc(doc: ApiDoc) -> ApiDoc:
    """Return a cleaned copy of the API doc."""
    data = doc.model_dump()

    data["ai_description"] = normalize_whitespace(data.get("ai_description") or "")
    data["business_goal"] = normalize_whitespace(data.get("business_goal") or "")
    data["disambiguation_notes"] = normalize_whitespace(data.get("disambiguation_notes") or "")
    data["search_text"] = normalize_whitespace(data.get("search_text") or "")
    data["domain"] = (data.get("domain") or "").strip().upper()

    data["positive_examples"] = [
        normalize_whitespace(e) for e in (data.get("positive_examples") or []) if e and e.strip()
    ]
    data["negative_examples"] = [
        normalize_whitespace(e) for e in (data.get("negative_examples") or []) if e and e.strip()
    ]
    data["user_intents"] = [
        i.strip().upper() for i in (data.get("user_intents") or []) if i and i.strip()
    ]

    return ApiDoc.model_validate(data)


def normalize_registry(docs: list[ApiDoc]) -> list[ApiDoc]:
    return [normalize_doc(d) for d in docs]
