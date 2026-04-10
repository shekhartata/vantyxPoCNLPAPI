"""BM25-based lexical retrieval index."""

from __future__ import annotations

from rank_bm25 import BM25Okapi

from src.models.api_schema import EnrichedApiDoc
from src.models.routing_result import RetrievalHit
from src.utils.logging import get_logger
from src.utils.text import tokenize_simple

logger = get_logger(__name__)


class LexicalIndex:
    """BM25 index over enriched API doc fields."""

    def __init__(self, docs: list[EnrichedApiDoc]):
        self._docs = docs
        self._bm25: BM25Okapi | None = None

    def _doc_to_tokens(self, doc: EnrichedApiDoc) -> list[str]:
        """Combine multiple fields into a single token stream for indexing."""
        parts = [
            doc.ai_name.replace("_", " "),
            doc.search_text,
            doc.intent_text,
            doc.usage_text,
            " ".join(doc.verbs),
            " ".join(doc.entities),
            doc.domain,
        ]
        blob = " ".join(parts)
        return tokenize_simple(blob)

    def build(self) -> None:
        corpus = [self._doc_to_tokens(d) for d in self._docs]
        self._bm25 = BM25Okapi(corpus)
        logger.info("LexicalIndex: built BM25 over %d docs", len(self._docs))

    def search(self, query: str, top_k: int = 10) -> list[RetrievalHit]:
        if self._bm25 is None:
            raise RuntimeError("Index not built — call build() first")

        tokens = tokenize_simple(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]

        hits: list[RetrievalHit] = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            doc = self._docs[idx]
            hits.append(
                RetrievalHit(
                    api_tool_id=doc.api_tool_id,
                    ai_name=doc.ai_name,
                    domain=doc.domain,
                    score=float(score),
                    rank=rank,
                )
            )
        return hits
