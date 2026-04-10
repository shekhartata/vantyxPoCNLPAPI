"""Load and validate evaluation queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from src.utils.logging import get_logger

logger = get_logger(__name__)


class EvalQuery(BaseModel):
    id: str
    query: str
    expected_api: Optional[str] = None
    expected_domain: Optional[str] = None
    expected_parameters: dict = Field(default_factory=dict)
    problem_types: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    notes: str = ""

    @property
    def expects_clarification(self) -> bool:
        return self.expected_api is None


def load_eval_queries(path: Path) -> list[EvalQuery]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    queries: list[EvalQuery] = []
    for idx, item in enumerate(raw):
        try:
            queries.append(EvalQuery.model_validate(item))
        except Exception as exc:
            logger.warning("Skipping malformed eval query %d: %s", idx, exc)
    logger.info("Loaded %d eval queries from %s", len(queries), path.name)
    return queries
