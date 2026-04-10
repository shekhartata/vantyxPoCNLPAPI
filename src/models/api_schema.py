"""Pydantic models for the API registry — raw and enriched."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class ParameterMapping(BaseModel):
    ai_name: str
    ai_description: str = ""
    default: Optional[str] = None
    resolve_via: Optional[str] = None
    resolve_collection: Optional[str] = None


class ApiDoc(BaseModel):
    """Raw API document as loaded from *synthetic_api_registry.json*."""

    api_tool_id: str
    domain: str
    enabled: bool = True
    ai_name: str
    ai_description: str = ""
    function_name: str = ""
    parameter_mappings: dict[str, ParameterMapping] = Field(default_factory=dict)
    search_text: str = ""
    search_text_len: int = 0
    positive_examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)
    user_intents: list[str] = Field(default_factory=list)
    business_goal: str = ""
    disambiguation_notes: str = ""


class EnrichedApiDoc(BaseModel):
    """Enriched representation with derived semantic fields."""

    # --- original identity ---
    api_tool_id: str
    domain: str
    enabled: bool = True
    ai_name: str
    ai_description: str = ""
    function_name: str = ""
    parameter_mappings: dict[str, ParameterMapping] = Field(default_factory=dict)
    search_text: str = ""
    positive_examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)
    user_intents: list[str] = Field(default_factory=list)
    business_goal: str = ""
    disambiguation_notes: str = ""

    # --- derived fields ---
    intent_text: str = ""
    usage_text: str = ""
    parameter_text: str = ""
    examples_text: str = ""
    negative_text: str = ""
    verbs: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    clarification_hint: str = ""
    api_family: str = ""

    # --- embeddings (populated later) ---
    embedding_intent: list[float] = Field(default_factory=list)
    embedding_examples: list[float] = Field(default_factory=list)
