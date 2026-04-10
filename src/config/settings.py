"""Central configuration for the API routing system."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Compute project root FIRST so we can point load_dotenv at the right file.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Explicitly load the .env that lives alongside main.py / requirements.txt.
# override=True ensures the project .env always wins over stale shell exports.
load_dotenv(PROJECT_ROOT / ".env", override=True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
REGISTRY_PATH = DATA_DIR / "synthetic_api_registry.json"
EVAL_PATH = DATA_DIR / "synthetic_eval_queries.json"
COMMESSE_PATH = DATA_DIR / "synthetic_commesse.json"
CACHE_DIR = PROJECT_ROOT / ".cache"

# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSIONS: int = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
RERANK_MODEL: str = os.getenv("RERANK_MODEL", "gpt-4o-mini")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
TOP_K_INTENT: int = 10
TOP_K_EXAMPLES: int = 10
TOP_K_LEXICAL: int = 10

# ---------------------------------------------------------------------------
# Rank Fusion (Reciprocal Rank Fusion)
# ---------------------------------------------------------------------------
RRF_K: int = 60
W_INTENT: float = 0.40
W_EXAMPLES: float = 0.35
W_LEXICAL: float = 0.25
FUSED_TOP_N: int = 5

# ---------------------------------------------------------------------------
# Ambiguity / Decision Thresholds
# ---------------------------------------------------------------------------
MIN_ACCEPT_CONFIDENCE: float = 0.72
CLARIFY_IF_TOP_GAP_BELOW: float = 0.12
SHORT_QUERY_TOKEN_THRESHOLD: int = 2
SHORT_QUERY_CONFIDENCE_THRESHOLD: float = 0.82

# ---------------------------------------------------------------------------
# MongoDB Atlas — retrieval backend + persistence
# ---------------------------------------------------------------------------
MONGODB_URI: str = os.getenv("MONGODB_URI", "")
MONGODB_DATABASE: str = os.getenv("MONGODB_DATABASE", "api_router")
MONGODB_COLLECTION: str = os.getenv("MONGODB_COLLECTION", "api_registry_enriched")

# When MONGODB_URI is set the router uses Atlas $vectorSearch + $search +
# $rankFusion for retrieval.  When empty it falls back to in-memory indexes.
USE_MONGODB_RETRIEVAL: bool = bool(os.getenv("MONGODB_URI", ""))

# Atlas index names (must match those created by upload_to_mongo.py)
MONGO_VECTOR_INTENT_INDEX: str = "vector_intent"
MONGO_VECTOR_EXAMPLES_INDEX: str = "vector_examples"
MONGO_FULLTEXT_INDEX: str = "fulltext_search"

# $vectorSearch numCandidates — oversample factor for ANN recall
VECTOR_NUM_CANDIDATES: int = 100

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
