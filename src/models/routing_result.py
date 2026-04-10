"""Pydantic models for routing output."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class CandidateScore(BaseModel):
    api_tool_id: str
    ai_name: str
    domain: str
    fused_score: float = 0.0
    rerank_score: float = 0.0
    why: str = ""


class RoutingResult(BaseModel):
    """Final output of the API router."""

    selected_api_tool_id: Optional[str] = None
    selected_ai_name: Optional[str] = None
    selected_function_name: Optional[str] = None
    selected_domain: Optional[str] = None
    confidence: float = 0.0
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    top_candidates: list[CandidateScore] = Field(default_factory=list)
    reasoning_summary: str = ""


class RetrievalHit(BaseModel):
    api_tool_id: str
    ai_name: str
    domain: str
    score: float = 0.0
    rank: int = 0
