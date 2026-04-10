"""MongoDB Atlas retriever using $vectorSearch, $search, and $rankFusion.

Runs a single aggregation pipeline that:
  1. $vectorSearch on embedding_intent  (semantic intent branch)
  2. $vectorSearch on embedding_examples (semantic examples branch)
  3. $search on full-text fields          (lexical branch)
  4. $rankFusion to merge all three with weighted RRF

Returns top-N fused candidates with all enriched fields needed by the reranker.
"""

from __future__ import annotations

from typing import Any

from pymongo import MongoClient

from src.config import settings
from src.retrieval.embedder import embed_text
from src.utils.logging import get_logger

logger = get_logger(__name__)

_client: MongoClient | None = None


def _get_collection():
    global _client
    if _client is None:
        _client = MongoClient(settings.MONGODB_URI)
    db = _client[settings.MONGODB_DATABASE]
    return db[settings.MONGODB_COLLECTION]


# Fields the reranker and router need from each candidate document
_PROJECTION = {
    "_id": 0,
    "api_tool_id": 1,
    "ai_name": 1,
    "domain": 1,
    "function_name": 1,
    "enabled": 1,
    "user_intents": 1,
    "intent_text": 1,
    "usage_text": 1,
    "examples_text": 1,
    "negative_text": 1,
    "disambiguation_notes": 1,
    "clarification_hint": 1,
    "api_family": 1,
    "positive_examples": 1,
    "negative_examples": 1,
    "business_goal": 1,
    "parameter_mappings": 1,
    "search_text": 1,
    "verbs": 1,
    "entities": 1,
    "score": {"$meta": "score"},
}


class MongoRetriever:
    """Atlas-native retriever — all search + fusion happens server-side."""

    def __init__(self) -> None:
        self._coll = _get_collection()
        doc_count = self._coll.count_documents({"enabled": True})
        logger.info(
            "MongoRetriever connected to %s.%s (%d enabled docs)",
            settings.MONGODB_DATABASE, settings.MONGODB_COLLECTION, doc_count,
        )

    # ------------------------------------------------------------------
    # Main entry point — $rankFusion pipeline
    # ------------------------------------------------------------------

    def retrieve_and_fuse(self, query: str) -> list[dict[str, Any]]:
        """Run $rankFusion pipeline combining 3 branches. Returns top-N docs."""
        query_vec = embed_text(query)

        pipeline = self._build_rank_fusion_pipeline(query, query_vec)

        logger.debug("Executing $rankFusion pipeline on Atlas …")
        results = list(self._coll.aggregate(pipeline))
        logger.info(
            "$rankFusion returned %d candidates for query %r",
            len(results), query[:60],
        )

        # Normalize output to match what the router / reranker expects
        fused: list[dict[str, Any]] = []
        for doc in results:
            doc["fused_score"] = round(float(doc.pop("score", 0.0)), 6)
            fused.append(doc)

        return fused

    # ------------------------------------------------------------------
    # Pipeline builder
    # ------------------------------------------------------------------

    def _build_rank_fusion_pipeline(
        self, query: str, query_vec: list[float]
    ) -> list[dict]:
        """Build the full $rankFusion aggregation pipeline."""

        top_k_intent = settings.TOP_K_INTENT
        top_k_examples = settings.TOP_K_EXAMPLES
        top_k_lexical = settings.TOP_K_LEXICAL
        num_candidates = settings.VECTOR_NUM_CANDIDATES
        top_n = settings.FUSED_TOP_N

        return [
            {
                "$rankFusion": {
                    "input": {
                        "pipelines": {
                            # --- Branch A: semantic intent via $vectorSearch ---
                            "intent_search": [
                                {
                                    "$vectorSearch": {
                                        "index": settings.MONGO_VECTOR_INTENT_INDEX,
                                        "path": "embedding_intent",
                                        "queryVector": query_vec,
                                        "numCandidates": num_candidates,
                                        "limit": top_k_intent,
                                        "filter": {"enabled": True},
                                    }
                                }
                            ],
                            # --- Branch B: semantic examples via $vectorSearch ---
                            "examples_search": [
                                {
                                    "$vectorSearch": {
                                        "index": settings.MONGO_VECTOR_EXAMPLES_INDEX,
                                        "path": "embedding_examples",
                                        "queryVector": query_vec,
                                        "numCandidates": num_candidates,
                                        "limit": top_k_examples,
                                        "filter": {"enabled": True},
                                    }
                                }
                            ],
                            # --- Branch C: lexical via Atlas $search ---
                            "text_search": [
                                {
                                    "$search": {
                                        "index": settings.MONGO_FULLTEXT_INDEX,
                                        "compound": {
                                            "should": [
                                                {
                                                    "text": {
                                                        "query": query,
                                                        "path": [
                                                            "search_text",
                                                            "intent_text",
                                                            "usage_text",
                                                            "examples_text",
                                                        ],
                                                    }
                                                },
                                                {
                                                    "text": {
                                                        "query": query,
                                                        "path": [
                                                            "ai_name",
                                                            "verbs",
                                                            "entities",
                                                        ],
                                                        "score": {"boost": {"value": 1.5}},
                                                    }
                                                },
                                            ],
                                            "filter": [
                                                {"equals": {"path": "enabled", "value": True}}
                                            ],
                                        },
                                    }
                                },
                                {"$limit": top_k_lexical},
                            ],
                        }
                    },
                    "combination": {
                        "weights": {
                            "intent_search": settings.W_INTENT,
                            "examples_search": settings.W_EXAMPLES,
                            "text_search": settings.W_LEXICAL,
                        }
                    },
                }
            },
            {"$limit": top_n},
            {"$project": _PROJECTION},
        ]

    # ------------------------------------------------------------------
    # Debug helpers — run branches individually
    # ------------------------------------------------------------------

    def search_intent(self, query_vec: list[float], top_k: int = 10) -> list[dict]:
        """Run only the $vectorSearch intent branch."""
        pipeline = [
            {
                "$vectorSearch": {
                    "index": settings.MONGO_VECTOR_INTENT_INDEX,
                    "path": "embedding_intent",
                    "queryVector": query_vec,
                    "numCandidates": settings.VECTOR_NUM_CANDIDATES,
                    "limit": top_k,
                    "filter": {"enabled": True},
                }
            },
            {"$project": {**_PROJECTION}},
        ]
        return list(self._coll.aggregate(pipeline))

    def search_examples(self, query_vec: list[float], top_k: int = 10) -> list[dict]:
        """Run only the $vectorSearch examples branch."""
        pipeline = [
            {
                "$vectorSearch": {
                    "index": settings.MONGO_VECTOR_EXAMPLES_INDEX,
                    "path": "embedding_examples",
                    "queryVector": query_vec,
                    "numCandidates": settings.VECTOR_NUM_CANDIDATES,
                    "limit": top_k,
                    "filter": {"enabled": True},
                }
            },
            {"$project": {**_PROJECTION}},
        ]
        return list(self._coll.aggregate(pipeline))

    def search_text(self, query: str, top_k: int = 10) -> list[dict]:
        """Run only the Atlas $search full-text branch."""
        pipeline = [
            {
                "$search": {
                    "index": settings.MONGO_FULLTEXT_INDEX,
                    "compound": {
                        "should": [
                            {
                                "text": {
                                    "query": query,
                                    "path": [
                                        "search_text", "intent_text",
                                        "usage_text", "examples_text",
                                    ],
                                }
                            },
                            {
                                "text": {
                                    "query": query,
                                    "path": ["ai_name", "verbs", "entities"],
                                    "score": {"boost": {"value": 1.5}},
                                }
                            },
                        ],
                        "filter": [
                            {"equals": {"path": "enabled", "value": True}}
                        ],
                    },
                }
            },
            {"$limit": top_k},
            {
                "$project": {
                    **{k: v for k, v in _PROJECTION.items() if k != "score"},
                    "score": {"$meta": "searchScore"},
                }
            },
        ]
        return list(self._coll.aggregate(pipeline))
