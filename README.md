# Natural Language API Router

A production-structured Python system that routes natural-language user queries (Italian/English) to the correct API in a multi-domain catalog. The system uses **hybrid retrieval** (dual-embedding semantic search + BM25 lexical search), **weighted reciprocal rank fusion**, and an **LLM-based structured reranker** with mandatory **ambiguity detection**.

## Architecture

```
User Query (natural language)
       │
       ▼
┌──────────────────────────────────────────────────┐
│  Layer 1 — Schema Loader & Normalizer            │
│  Load API registry → validate → normalize        │
├──────────────────────────────────────────────────┤
│  Layer 2 — Schema Enricher                       │
│  Generate: intent_text, usage_text, examples_text│
│  verbs, entities, api_family, clarification_hint │
├──────────────────────────────────────────────────┤
│  Layer 3 — Hybrid Retrieval (3 branches)         │
│  A) $vectorSearch on embedding_intent            │
│  B) $vectorSearch on embedding_examples          │
│  C) $search (Atlas full-text, Italian analyzer)  │
├──────────────────────────────────────────────────┤
│  Layer 4 — $rankFusion (server-side weighted RRF)│
│  w_intent=0.40  w_examples=0.35  w_text=0.25    │
├──────────────────────────────────────────────────┤
│  Layer 5 — LLM Structured Reranker + Ambiguity   │
│  Rerank top-5 → confidence → clarify or select   │
└──────────────────────────────────────────────────┘
       │
       ▼
{ selected_api | needs_clarification }
```

The retrieval layer supports two backends:

| Backend | When | How |
|---------|------|-----|
| **MongoDB Atlas** (production) | `MONGODB_URI` is set in `.env` | `$vectorSearch` + `$search` + `$rankFusion` in a single aggregation pipeline |
| **In-memory** (local dev) | `MONGODB_URI` is empty | numpy cosine similarity + BM25 + client-side RRF |

## Setup

### 1. Prerequisites

- Python 3.10+
- An OpenAI API key
- A MongoDB Atlas cluster (M10+ recommended for vector search)

### 2. Create a virtual environment and install dependencies

```bash
cd vantyxPoCNLPAPI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

## Usage

### Interactive mode

```bash
python main.py
```

Type queries at the `>>>` prompt. Examples:

```
>>> segna 8 ore sulla commessa del gateway
>>> lista commesse
>>> fattura le ore della commessa gateway di marzo
>>> chi sono io?
```

### Single query

```bash
python main.py "segna 8 ore sulla commessa del gateway"
```

### Upload enriched registry to MongoDB Atlas

This uploads all enriched documents **and** programmatically creates every index
(standard, Atlas Search full-text, and vector search). No manual Atlas UI steps needed.

```bash
# Full pipeline: enrich → embed → upload docs → create all indexes → wait for READY
python -m src.ingest.upload_to_mongo

# Dry run — enrich + embed, preview a sample doc, skip upload
python -m src.ingest.upload_to_mongo --dry-run

# Upload docs only, skip index creation
python -m src.ingest.upload_to_mongo --docs-only
```

Set these in your `.env`:

```
MONGODB_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/?retryWrites=true&w=majority
MONGODB_DATABASE=api_router
MONGODB_COLLECTION=api_registry_enriched
```

Indexes created automatically:

| Index | Type | Fields |
|-------|------|--------|
| `idx_api_tool_id` | Standard (unique) | `api_tool_id` |
| `idx_domain` | Standard | `domain` |
| `idx_ai_name` | Standard | `ai_name` |
| `idx_api_family` | Standard | `api_family` |
| `idx_enabled` | Standard | `enabled` |
| `vector_intent` | vectorSearch | `embedding_intent` (1536-dim, cosine) |
| `vector_examples` | vectorSearch | `embedding_examples` (1536-dim, cosine) |
| `fulltext_search` | Atlas Search | `search_text`, `intent_text`, `usage_text`, `examples_text` (Italian), `ai_name`, `domain`, `verbs`, `entities`, `api_family`, `enabled` |

### Run evaluation

```bash
python -m src.evaluation.run_eval
```

This routes all 30 queries from `data/synthetic_eval_queries.json` and prints metrics:

- **API accuracy** — top-1 API match rate
- **Domain accuracy** — correct domain rate
- **Clarification accuracy** — system clarifies when it should
- **Forced-error rate** — system picks an API when it should have clarified
- **Ambiguity recall / precision** — clarification quality

Results are saved to `eval_results.json`.

## Project Structure

```
vantyxPoCNLPAPI/
├── data/
│   ├── synthetic_api_registry.json   # API catalog (source of truth)
│   ├── synthetic_eval_queries.json   # Labeled evaluation queries
│   └── synthetic_commesse.json       # Project reference data (future use)
├── src/
│   ├── config/
│   │   └── settings.py               # Central configuration
│   ├── models/
│   │   ├── api_schema.py             # Raw + enriched API doc models
│   │   └── routing_result.py         # Routing output models
│   ├── ingest/
│   │   ├── load_registry.py          # JSON loader + validation
│   │   ├── load_eval.py              # Eval query loader
│   │   ├── normalize.py              # Field normalization
│   │   ├── enrich_registry.py        # Schema enrichment pipeline
│   │   └── upload_to_mongo.py        # Upload enriched docs to MongoDB Atlas
│   ├── retrieval/
│   │   ├── embedder.py               # OpenAI embedding generation + cache
│   │   ├── mongo_retriever.py        # MongoDB Atlas: $vectorSearch + $search + $rankFusion
│   │   ├── vector_index.py           # In-memory cosine similarity (fallback)
│   │   ├── lexical_index.py          # In-memory BM25 index (fallback)
│   │   ├── retrieve.py               # In-memory 3-branch orchestrator (fallback)
│   │   └── rank_fusion.py            # Client-side RRF (fallback)
│   ├── rerank/
│   │   ├── prompts.py                # Reranker prompt templates
│   │   └── reranker.py               # LLM-based structured reranker
│   ├── routing/
│   │   ├── router.py                 # Main router entrypoint
│   │   ├── ambiguity.py              # Ambiguity detection logic
│   │   └── thresholds.py             # Configurable decision thresholds
│   ├── evaluation/
│   │   ├── run_eval.py               # Evaluation runner
│   │   ├── metrics.py                # Metric computation
│   │   └── error_analysis.py         # Error analysis utilities
│   └── utils/
│       ├── logging.py                # Structured logging
│       └── text.py                   # Text normalization + extraction
├── main.py                           # CLI entrypoint
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration

All tunable parameters are in `src/config/settings.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `RERANK_MODEL` | `gpt-4o-mini` | LLM for structured reranking |
| `W_INTENT` | `0.40` | RRF weight for semantic intent branch |
| `W_EXAMPLES` | `0.35` | RRF weight for semantic examples branch |
| `W_LEXICAL` | `0.25` | RRF weight for lexical branch |
| `RRF_K` | `60` | RRF smoothing constant |
| `MIN_ACCEPT_CONFIDENCE` | `0.72` | Minimum confidence to accept a selection |
| `CLARIFY_IF_TOP_GAP_BELOW` | `0.12` | Clarify if top-2 gap is below this |
| `MONGODB_URI` | *(empty)* | MongoDB Atlas connection string |
| `MONGODB_DATABASE` | `api_router` | Target database name |
| `MONGODB_COLLECTION` | `api_registry_enriched` | Target collection name |

## Design Decisions

1. **MongoDB Atlas as the retrieval backend**: Retrieval uses `$vectorSearch` for both semantic branches and `$search` for full-text. All three are fused server-side via `$rankFusion` in a single aggregation pipeline — one round-trip for the full hybrid search.

2. **Positive examples as first-class features**: The `embedding_examples` branch treats positive examples as realistic query phrasings for high-recall semantic retrieval via a dedicated vector search index.

3. **Three-signal weighted fusion**: Intent, examples, and lexical signals are fused via `$rankFusion` with configurable weights (0.40 / 0.35 / 0.25) — no single modality dominates.

4. **LLM reranker as arbiter**: The reranker sees disambiguation_notes and negative_examples to make the final call, avoiding false positives from vector-only scoring.

5. **Mandatory ambiguity handling**: Queries like "lista commesse" or "ore" correctly trigger clarification instead of forced routing.

6. **No Bayesian log-odds**: Scores are rank-based, not probability-calibrated. The LLM reranker provides the calibrated confidence signal.

7. **Dual-backend retrieval**: MongoDB Atlas for production, in-memory (numpy + BM25) for local dev. Controlled automatically by whether `MONGODB_URI` is set.

---

## Schema enrichment: what we derive and how

Enrichment **does not replace** your catalog. It **adds derived fields** so hybrid search and the final reranker see a consistent, routing-oriented view of each API. All inputs come from fields you already maintain in the registry JSON.

**Principle:** enrichment is **deterministic** — we concatenate, normalize, and lightly classify existing data. We do not invent business facts from outside the catalog.

| Derived field | How it is built |
|----------------|-----------------|
| **`intent_text`** | Joins readable `ai_name`, `ai_description`, `user_intents`, `business_goal`, `disambiguation_notes`, and `domain` into one prose-style string. |
| **`usage_text`** | Prefixes **positive examples** as example queries and adds `business_goal` as the stated goal. |
| **`parameter_text`** | Lists parameter names and descriptions from `parameter_mappings` (light routing context only). |
| **`examples_text`** | All **positive examples** joined with ` \| `. Used for the dedicated “user phrasing” embedding branch. |
| **`negative_text`** | All **negative examples** joined with ` \| `. Used in **reranking** (see below), not as a primary retrieval vector in this design. |
| **`verbs` / `entities`** | Heuristic extraction from names, descriptions, examples, intents, and notes (`src/utils/text.py`). |
| **`api_family`** | Pattern-based grouping (e.g. commesse, ore, users) from name + description + examples. |
| **`clarification_hint`** | Short template derived from `disambiguation_notes` and detected family — supports ambiguity and reranker prompts. |

Implementation: `src/ingest/enrich_registry.py`.

**One-line summary for stakeholders:** *We derive routing-specific text and tags from the existing API catalog so retrieval can recall candidates and the LLM can discriminate using the same enriched view.*

---

## Negative examples and reranking: why and how

| Question | Answer |
|----------|--------|
| **Why use negatives?** | Vector and keyword retrieval are tuned for **recall** — they surface APIs that *might* match. Many queries overlap in wording (e.g. “commesse”, “ore”). **Negative examples** are phrases your team already labeled as *confusing* or *wrong for this API*. They help the **decision** step avoid false positives. |
| **How are they used here?** | **`negative_text` is passed into the LLM reranker** together with `disambiguation_notes`, positives, and fused scores. The reranker prompt instructs the model: if the user query is **close to an API’s negative examples**, that candidate is likely **wrong**; prefer APIs whose **positive examples** match the query. |
| **What we do not do** | In this codebase, negative text is **not** fused as a separate embedding index for “subtraction.” Negatives sharpen **final ranking and clarification**, not broad recall. |

Reranker rules live in `src/rerank/prompts.py`; candidate payloads are built in `src/rerank/reranker.py`.

## Scope Boundaries

This system implements routing **up to final API selection only**. It does NOT implement:
- Parameter extraction
- Parameter resolution (e.g., resolving "gateway" → `COS-GW-001`)
- Downstream API invocation
- Multi-step workflow composition
