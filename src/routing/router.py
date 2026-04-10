"""Main router entrypoint — orchestrates the full routing pipeline.

Two retrieval backends:
  • MongoDB Atlas  ($vectorSearch + $search + $rankFusion)  — used when MONGODB_URI is set
  • In-memory      (numpy cosine + BM25 + client-side RRF)  — fallback for local dev
"""

from __future__ import annotations

from typing import Any

from src.config import settings
from src.models.api_schema import EnrichedApiDoc
from src.models.routing_result import CandidateScore, RoutingResult
from src.rerank.reranker import rerank_candidates
from src.routing.ambiguity import check_ambiguity
from src.routing.thresholds import RoutingThresholds
from src.utils.logging import get_logger, log_routing_trace

logger = get_logger(__name__)


class ApiRouter:
    """Full pipeline: load → enrich → index → retrieve → fuse → rerank → decide."""

    def __init__(self, thresholds: RoutingThresholds | None = None):
        self._doc_map: dict[str, EnrichedApiDoc] = {}
        self._thresholds = thresholds or RoutingThresholds()
        self._ready = False

        # Backend-specific handles (only one will be set)
        self._mongo_retriever = None          # MongoRetriever
        self._inmem_retriever = None          # Retriever (in-memory)
        self._use_mongo: bool = False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Load, normalize, enrich, and set up the retrieval backend."""
        logger.info("=== Initializing API Router ===")

        if settings.USE_MONGODB_RETRIEVAL:
            self._init_mongo()
        else:
            self._init_inmemory()

        self._ready = True
        logger.info(
            "=== API Router ready  [backend=%s, %d APIs] ===",
            "MongoDB Atlas" if self._use_mongo else "in-memory",
            len(self._doc_map),
        )

    def _init_mongo(self) -> None:
        """Initialize with MongoDB Atlas as the retrieval backend."""
        from src.retrieval.mongo_retriever import MongoRetriever

        self._mongo_retriever = MongoRetriever()
        self._use_mongo = True

        # Build doc_map from MongoDB so the reranker can look up full docs.
        # The $rankFusion pipeline already returns enriched fields, but we
        # keep a local map for assembling the final RoutingResult on docs
        # that might be referenced by the reranker but weren't in the top-N.
        from pymongo import MongoClient
        client = MongoClient(settings.MONGODB_URI)
        coll = client[settings.MONGODB_DATABASE][settings.MONGODB_COLLECTION]
        for doc_dict in coll.find({"enabled": True}, {"_id": 0, "embedding_intent": 0, "embedding_examples": 0}):
            edoc = EnrichedApiDoc.model_validate(doc_dict)
            self._doc_map[edoc.api_tool_id] = edoc
        logger.info("Loaded %d enriched docs from MongoDB into doc_map", len(self._doc_map))

    def _init_inmemory(self) -> None:
        """Initialize with in-memory numpy + BM25 retrieval (local dev)."""
        from src.ingest.enrich_registry import enrich_registry
        from src.ingest.load_registry import load_registry
        from src.ingest.normalize import normalize_registry
        from src.retrieval.retrieve import Retriever

        raw_docs = load_registry(settings.REGISTRY_PATH)
        norm_docs = normalize_registry(raw_docs)
        docs = enrich_registry(norm_docs)
        self._doc_map = {d.api_tool_id: d for d in docs}

        self._inmem_retriever = Retriever(docs)
        self._inmem_retriever.build()

    # ------------------------------------------------------------------
    # Query routing
    # ------------------------------------------------------------------

    def route_query(self, query: str) -> RoutingResult:
        """Route a natural-language query to the best API or clarification."""
        if not self._ready:
            raise RuntimeError("Router not initialized — call initialize() first")

        logger.info("Routing query: %r  [backend=%s]", query, "mongo" if self._use_mongo else "inmem")

        # Step 1+2: Retrieve + fuse
        if self._use_mongo:
            fused = self._retrieve_mongo(query)
            branch_trace = {}  # individual branch hits not available from $rankFusion
        else:
            fused, branch_trace = self._retrieve_inmemory(query)

        # Step 3: LLM reranking
        reranker_output = rerank_candidates(query, fused, self._doc_map)

        # Step 4: ambiguity check
        ambiguity = check_ambiguity(query, reranker_output, self._thresholds)

        # Step 5: assemble result
        result = self._assemble_result(fused, reranker_output, ambiguity)

        # Trace logging
        log_routing_trace(logger, {
            "query": query,
            "backend": "mongo" if self._use_mongo else "inmem",
            **branch_trace,
            "fused": fused,
            "reranker": reranker_output,
            "ambiguity": ambiguity,
            "final": result.model_dump(),
        })

        return result

    # ------------------------------------------------------------------
    # Retrieval backends
    # ------------------------------------------------------------------

    def _retrieve_mongo(self, query: str) -> list[dict]:
        """Server-side: $vectorSearch + $search + $rankFusion on Atlas."""
        return self._mongo_retriever.retrieve_and_fuse(query)

    def _retrieve_inmemory(self, query: str) -> tuple[list[dict], dict]:
        """Client-side: numpy + BM25 + Python RRF."""
        from src.retrieval.rank_fusion import reciprocal_rank_fusion

        branch_hits = self._inmem_retriever.retrieve(query)
        fused = reciprocal_rank_fusion(branch_hits)

        trace = {
            "intent_hits": [h.model_dump() for h in branch_hits["intent"][:5]],
            "example_hits": [h.model_dump() for h in branch_hits["examples"][:5]],
            "lexical_hits": [h.model_dump() for h in branch_hits["lexical"][:5]],
        }
        return fused, trace

    # ------------------------------------------------------------------
    # Result assembly
    # ------------------------------------------------------------------

    def _assemble_result(
        self,
        fused: list[dict],
        reranker_output: dict[str, Any],
        ambiguity: dict[str, Any],
    ) -> RoutingResult:
        top_candidates: list[CandidateScore] = []
        for cs in reranker_output.get("candidate_scores", []):
            tid = cs.get("api_tool_id", "")
            fused_score = next(
                (f["fused_score"] for f in fused if f["api_tool_id"] == tid), 0.0
            )
            doc = self._doc_map.get(tid)
            top_candidates.append(
                CandidateScore(
                    api_tool_id=tid,
                    ai_name=doc.ai_name if doc else "",
                    domain=doc.domain if doc else "",
                    fused_score=fused_score,
                    rerank_score=float(cs.get("score", 0)),
                    why=cs.get("why", ""),
                )
            )

        if ambiguity["needs_clarification"]:
            return RoutingResult(
                needs_clarification=True,
                clarification_question=ambiguity.get("clarification_question"),
                confidence=float(reranker_output.get("confidence", 0.0)),
                top_candidates=top_candidates,
                reasoning_summary=reranker_output.get("reasoning_summary", "")
                + f" [ambiguity: {ambiguity.get('reason', '')}]",
            )

        best_id = reranker_output.get("best_api_tool_id")
        best_doc = self._doc_map.get(best_id) if best_id else None

        return RoutingResult(
            selected_api_tool_id=best_id,
            selected_ai_name=best_doc.ai_name if best_doc else reranker_output.get("best_ai_name"),
            selected_function_name=best_doc.function_name if best_doc else None,
            selected_domain=best_doc.domain if best_doc else reranker_output.get("best_domain"),
            confidence=float(reranker_output.get("confidence", 0.0)),
            needs_clarification=False,
            top_candidates=top_candidates,
            reasoning_summary=reranker_output.get("reasoning_summary", ""),
        )
