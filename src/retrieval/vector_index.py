"""In-memory vector index using numpy cosine similarity.

Sufficient for catalogs of up to a few thousand entries.
"""

from __future__ import annotations

import numpy as np

from src.models.api_schema import EnrichedApiDoc
from src.models.routing_result import RetrievalHit
from src.retrieval.embedder import cosine_similarity, embed_batch
from src.utils.logging import get_logger

logger = get_logger(__name__)


class VectorIndex:
    """Holds one embedding matrix and supports top-k retrieval."""

    def __init__(self, docs: list[EnrichedApiDoc], field: str):
        self._docs = docs
        self._field = field
        self._matrix: np.ndarray | None = None

    def build(self) -> None:
        """Build the index by generating (or loading cached) embeddings."""
        texts = [getattr(d, self._field) for d in self._docs]
        empty_count = sum(1 for t in texts if not t.strip())
        if empty_count:
            logger.warning("VectorIndex(%s): %d docs have empty text", self._field, empty_count)

        texts = [t if t.strip() else "empty" for t in texts]
        vectors = embed_batch(texts)

        for doc, vec in zip(self._docs, vectors):
            if self._field == "intent_text":
                doc.embedding_intent = vec
            elif self._field == "examples_text":
                doc.embedding_examples = vec

        self._matrix = np.array(vectors, dtype=np.float32)
        logger.info("VectorIndex(%s): built with %d vectors", self._field, len(self._docs))

    def search(self, query_vec: list[float], top_k: int = 10) -> list[RetrievalHit]:
        if self._matrix is None:
            raise RuntimeError("Index not built — call build() first")

        q = np.array(query_vec, dtype=np.float32)
        scores = [cosine_similarity(q, self._matrix[i]) for i in range(len(self._docs))]

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        hits: list[RetrievalHit] = []
        for rank, (idx, score) in enumerate(ranked, start=1):
            doc = self._docs[idx]
            hits.append(
                RetrievalHit(
                    api_tool_id=doc.api_tool_id,
                    ai_name=doc.ai_name,
                    domain=doc.domain,
                    score=score,
                    rank=rank,
                )
            )
        return hits
