"""Upload enriched API registry to MongoDB Atlas and create ALL indexes.

End-to-end pipeline:
  1. Load → normalize → enrich the API registry
  2. Generate both embedding vectors (intent + examples) via OpenAI
  3. Upsert every enriched doc into a MongoDB Atlas collection
  4. Create standard indexes  (api_tool_id unique, domain)
  5. Create Atlas Search index (Lucene full-text on Italian fields)
  6. Create vector search indexes (embedding_intent, embedding_examples)

Everything is automated — no manual Atlas UI steps required.

Usage:
    python -m src.ingest.upload_to_mongo             # full pipeline
    python -m src.ingest.upload_to_mongo --dry-run    # enrich + embed, preview, skip upload
    python -m src.ingest.upload_to_mongo --docs-only  # upload docs, skip index creation
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import settings
from src.ingest.enrich_registry import enrich_registry
from src.ingest.load_registry import load_registry
from src.ingest.normalize import normalize_registry
from src.models.api_schema import EnrichedApiDoc
from src.retrieval.embedder import embed_batch
from src.utils.logging import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Embedding generation
# ---------------------------------------------------------------------------

def _generate_embeddings(docs: list[EnrichedApiDoc]) -> list[EnrichedApiDoc]:
    """Fill in the two embedding vectors for every enriched doc."""
    intent_texts = [d.intent_text or "empty" for d in docs]
    example_texts = [d.examples_text or "empty" for d in docs]

    logger.info("Generating intent embeddings for %d docs …", len(docs))
    intent_vecs = embed_batch(intent_texts)

    logger.info("Generating examples embeddings for %d docs …", len(docs))
    example_vecs = embed_batch(example_texts)

    for doc, iv, ev in zip(docs, intent_vecs, example_vecs):
        doc.embedding_intent = iv
        doc.embedding_examples = ev

    return docs


# ---------------------------------------------------------------------------
# MongoDB connection
# ---------------------------------------------------------------------------

def _get_mongo_collection():
    """Return (client, db, collection) tuple."""
    try:
        from pymongo import MongoClient
    except ImportError:
        raise RuntimeError(
            "pymongo is required.  Install with:  pip install 'pymongo[srv]'"
        )
    if not settings.MONGODB_URI:
        raise RuntimeError(
            "MONGODB_URI is not set.  Add it to your .env file.\n"
            "  MONGODB_URI=mongodb+srv://<user>:<pass>@<cluster>.mongodb.net/..."
        )
    client = MongoClient(settings.MONGODB_URI)
    db = client[settings.MONGODB_DATABASE]
    coll = db[settings.MONGODB_COLLECTION]
    return client, db, coll


# ---------------------------------------------------------------------------
# Document upload
# ---------------------------------------------------------------------------

def upload_documents(docs: list[EnrichedApiDoc]) -> int:
    """Upsert enriched docs into MongoDB. Returns count of upserted docs."""
    _, _, coll = _get_mongo_collection()

    upserted = 0
    for doc in docs:
        data = doc.model_dump()
        result = coll.replace_one(
            {"api_tool_id": doc.api_tool_id},
            data,
            upsert=True,
        )
        if result.upserted_id or result.modified_count:
            upserted += 1

    logger.info(
        "Upserted %d / %d docs into %s.%s",
        upserted, len(docs), settings.MONGODB_DATABASE, settings.MONGODB_COLLECTION,
    )
    return upserted


# ---------------------------------------------------------------------------
# Standard indexes  (pymongo create_index)
# ---------------------------------------------------------------------------

def create_standard_indexes() -> None:
    """Create regular MongoDB indexes (unique key, domain filter)."""
    _, _, coll = _get_mongo_collection()

    coll.create_index("api_tool_id", unique=True, name="idx_api_tool_id")
    coll.create_index("domain", name="idx_domain")
    coll.create_index("ai_name", name="idx_ai_name")
    coll.create_index("api_family", name="idx_api_family")
    coll.create_index("enabled", name="idx_enabled")

    logger.info("Standard indexes created ✓")


# ---------------------------------------------------------------------------
# Atlas Search + Vector Search indexes  (pymongo SearchIndexModel)
# ---------------------------------------------------------------------------

def _get_existing_search_index_names() -> set[str]:
    """List names of existing Atlas Search / vectorSearch indexes."""
    _, _, coll = _get_mongo_collection()
    try:
        return {idx["name"] for idx in coll.list_search_indexes()}
    except Exception as exc:
        logger.warning("Could not list search indexes: %s", exc)
        return set()


def drop_search_indexes() -> None:
    """Drop all existing Atlas Search / vectorSearch indexes on the collection."""
    _, _, coll = _get_mongo_collection()
    existing = _get_existing_search_index_names()
    for name in existing:
        try:
            coll.drop_search_index(name)
            logger.info("  Dropped search index '%s'", name)
        except Exception as exc:
            logger.warning("  Could not drop index '%s': %s", name, exc)
    if existing:
        logger.info("Waiting for index drops to propagate …")
        import time
        time.sleep(5)


def _create_search_index_safe(
    name: str,
    index_type: str,
    definition: dict[str, Any],
    existing: set[str],
) -> bool:
    """Create one Atlas Search / vectorSearch index if it doesn't exist yet.

    Returns True if created, False if already exists or failed.
    """
    from pymongo.operations import SearchIndexModel

    if name in existing:
        logger.info("  Index '%s' already exists — skipping", name)
        return False

    _, _, coll = _get_mongo_collection()
    model = SearchIndexModel(
        definition=definition,
        name=name,
        type=index_type,
    )

    try:
        result = coll.create_search_index(model)
        logger.info("  Created %s index '%s' → %s", index_type, name, result)
        return True
    except Exception as exc:
        logger.error("  Failed to create index '%s': %s", name, exc)
        return False


def create_all_search_indexes() -> dict[str, bool]:
    """Create all Atlas Search and vector search indexes programmatically.

    Returns a dict mapping index name → created (True/False).
    """
    dims = settings.EMBEDDING_DIMENSIONS
    existing = _get_existing_search_index_names()

    indexes_to_create: list[tuple[str, str, dict]] = [
        # --- Vector search on embedding_intent ---
        (
            "vector_intent",
            "vectorSearch",
            {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding_intent",
                        "numDimensions": dims,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "enabled",
                    },
                    {
                        "type": "filter",
                        "path": "domain",
                    },
                ]
            },
        ),
        # --- Vector search on embedding_examples ---
        (
            "vector_examples",
            "vectorSearch",
            {
                "fields": [
                    {
                        "type": "vector",
                        "path": "embedding_examples",
                        "numDimensions": dims,
                        "similarity": "cosine",
                    },
                    {
                        "type": "filter",
                        "path": "enabled",
                    },
                    {
                        "type": "filter",
                        "path": "domain",
                    },
                ]
            },
        ),
        # --- Atlas Search (Lucene) full-text index ---
        (
            "fulltext_search",
            "search",
            {
                "mappings": {
                    "dynamic": False,
                    "fields": {
                        "search_text": {"type": "string", "analyzer": "lucene.italian"},
                        "intent_text": {"type": "string", "analyzer": "lucene.italian"},
                        "usage_text": {"type": "string", "analyzer": "lucene.italian"},
                        "examples_text": {"type": "string", "analyzer": "lucene.italian"},
                        "ai_name": {"type": "string", "analyzer": "lucene.standard"},
                        "domain": {"type": "string", "analyzer": "lucene.keyword"},
                        "verbs": {
                            "type": "string",
                            "analyzer": "lucene.standard",
                        },
                        "entities": {
                            "type": "string",
                            "analyzer": "lucene.standard",
                        },
                        "api_family": {"type": "string", "analyzer": "lucene.keyword"},
                        "enabled": {"type": "boolean"},
                    },
                }
            },
        ),
    ]

    logger.info(
        "Creating Atlas Search / vectorSearch indexes on %s.%s …",
        settings.MONGODB_DATABASE, settings.MONGODB_COLLECTION,
    )

    results: dict[str, bool] = {}
    for name, idx_type, definition in indexes_to_create:
        results[name] = _create_search_index_safe(name, idx_type, definition, existing)

    return results


def wait_for_indexes_ready(timeout: int = 120) -> None:
    """Poll until all Atlas Search indexes reach READY status."""
    _, _, coll = _get_mongo_collection()
    start = time.time()

    while time.time() - start < timeout:
        try:
            statuses = {
                idx["name"]: idx.get("status", "UNKNOWN")
                for idx in coll.list_search_indexes()
            }
        except Exception:
            statuses = {}

        not_ready = {n: s for n, s in statuses.items() if s != "READY"}
        if not not_ready:
            logger.info("All search indexes are READY ✓")
            return

        logger.info(
            "Waiting for indexes: %s  (%.0fs elapsed)",
            {n: s for n, s in not_ready.items()},
            time.time() - start,
        )
        time.sleep(5)

    logger.warning("Timed out after %ds waiting for indexes. They may still be building.", timeout)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_full_upload(skip_indexes: bool = False, rebuild_indexes: bool = False) -> None:
    """Execute the complete upload pipeline."""

    # --- 1. Load → normalize → enrich → embed ---
    raw = load_registry(settings.REGISTRY_PATH)
    norm = normalize_registry(raw)
    enriched = enrich_registry(norm)
    enriched = _generate_embeddings(enriched)
    logger.info(
        "Pipeline complete: %d enriched docs with %d-dim embeddings",
        len(enriched), settings.EMBEDDING_DIMENSIONS,
    )

    # --- 2. Upload documents ---
    count = upload_documents(enriched)

    if skip_indexes:
        logger.info("Skipping index creation (--docs-only)")
        return

    # --- 2b. Drop existing search indexes if rebuilding ---
    if rebuild_indexes:
        logger.info("Dropping existing search indexes for rebuild …")
        drop_search_indexes()

    # --- 3. Standard indexes ---
    create_standard_indexes()

    # --- 4. Atlas Search + vectorSearch indexes ---
    idx_results = create_all_search_indexes()

    # --- 5. Wait for Atlas indexes to become READY ---
    created_any = any(idx_results.values())
    if created_any:
        logger.info("Waiting for newly created search indexes to become READY …")
        wait_for_indexes_ready(timeout=180)

    # --- Summary ---
    print(f"\n{'='*60}")
    print("UPLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"  Database:   {settings.MONGODB_DATABASE}")
    print(f"  Collection: {settings.MONGODB_COLLECTION}")
    print(f"  Documents:  {count} upserted")
    print(f"\n  Standard indexes:")
    print(f"    idx_api_tool_id (unique)  ✓")
    print(f"    idx_domain               ✓")
    print(f"    idx_ai_name              ✓")
    print(f"    idx_api_family           ✓")
    print(f"    idx_enabled              ✓")
    print(f"\n  Atlas Search / vectorSearch indexes:")
    for name, created in idx_results.items():
        status = "created ✓" if created else "already exists"
        print(f"    {name:25s} {status}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Upload enriched API registry to MongoDB Atlas with all indexes"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Enrich + embed, print a sample doc, skip upload",
    )
    parser.add_argument(
        "--docs-only", action="store_true",
        help="Upload documents but skip index creation",
    )
    parser.add_argument(
        "--rebuild-indexes", action="store_true",
        help="Drop and recreate all search/vector indexes (use after index definition changes)",
    )
    args = parser.parse_args()

    if args.dry_run:
        raw = load_registry(settings.REGISTRY_PATH)
        norm = normalize_registry(raw)
        enriched = enrich_registry(norm)
        enriched = _generate_embeddings(enriched)

        print(f"\n[DRY RUN] {len(enriched)} enriched docs ready. Sample:\n")
        sample = enriched[0]
        preview = sample.model_dump()
        preview["embedding_intent"] = f"[{len(preview['embedding_intent'])} floats]"
        preview["embedding_examples"] = f"[{len(preview['embedding_examples'])} floats]"
        print(json.dumps(preview, indent=2, ensure_ascii=False))
        print(f"\nTo upload, run without --dry-run.\n")
        return

    run_full_upload(skip_indexes=args.docs_only, rebuild_indexes=args.rebuild_indexes)


if __name__ == "__main__":
    main()
