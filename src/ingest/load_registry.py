"""Load and validate the API registry from JSON."""

from __future__ import annotations

import json
from pathlib import Path

from src.models.api_schema import ApiDoc
from src.utils.logging import get_logger

logger = get_logger(__name__)


def load_registry(path: Path) -> list[ApiDoc]:
    """Load API registry, validate each doc, and return only enabled entries."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON array in {path}")

    docs: list[ApiDoc] = []
    for idx, item in enumerate(raw):
        try:
            doc = ApiDoc.model_validate(item)
            if not doc.enabled:
                logger.info("Skipping disabled API: %s (%s)", doc.ai_name, doc.domain)
                continue
            docs.append(doc)
        except Exception as exc:
            logger.warning("Skipping malformed registry row %d: %s", idx, exc)

    logger.info("Loaded %d enabled API docs from %s", len(docs), path.name)
    return docs
