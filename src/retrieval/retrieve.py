"""Orchestrate three-branch retrieval: intent, examples, lexical."""

from __future__ import annotations

from src.config import settings
from src.models.api_schema import EnrichedApiDoc
from src.models.routing_result import RetrievalHit
from src.retrieval.embedder import embed_text
from src.retrieval.lexical_index import LexicalIndex
from src.retrieval.vector_index import VectorIndex
from src.utils.logging import get_logger

logger = get_logger(__name__)


class Retriever:
    """Manages all three retrieval branches and provides a unified interface."""

    def __init__(self, docs: list[EnrichedApiDoc]):
        self._docs = docs
        self._intent_index = VectorIndex(docs, field="intent_text")
        self._examples_index = VectorIndex(docs, field="examples_text")
        self._lexical_index = LexicalIndex(docs)

    def build(self) -> None:
        logger.info("Building retrieval indices …")
        self._intent_index.build()
        self._examples_index.build()
        self._lexical_index.build()
        logger.info("All retrieval indices ready.")

    def retrieve(self, query: str) -> dict[str, list[RetrievalHit]]:
        """Run all three branches and return results keyed by branch name."""
        query_vec = embed_text(query)

        intent_hits = self._intent_index.search(query_vec, top_k=settings.TOP_K_INTENT)
        examples_hits = self._examples_index.search(query_vec, top_k=settings.TOP_K_EXAMPLES)
        lexical_hits = self._lexical_index.search(query, top_k=settings.TOP_K_LEXICAL)

        logger.debug(
            "Retrieval results — intent: %d, examples: %d, lexical: %d",
            len(intent_hits), len(examples_hits), len(lexical_hits),
        )
        return {
            "intent": intent_hits,
            "examples": examples_hits,
            "lexical": lexical_hits,
        }
