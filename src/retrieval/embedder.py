"""Embedding generation using OpenAI text-embedding-3-small."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from openai import OpenAI

from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.OPENAI_API_KEY)
    return _client


def _cache_path(text: str) -> Path:
    settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(text.encode()).hexdigest()[:24]
    return settings.CACHE_DIR / f"emb_{digest}.json"


def embed_text(text: str) -> list[float]:
    """Embed a single text string. Results are cached to disk."""
    cached = _cache_path(text)
    if cached.exists():
        return json.loads(cached.read_text())

    client = _get_client()
    resp = client.embeddings.create(
        input=[text],
        model=settings.EMBEDDING_MODEL,
        dimensions=settings.EMBEDDING_DIMENSIONS,
    )
    vec = resp.data[0].embedding
    cached.write_text(json.dumps(vec))
    return vec


def embed_batch(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    """Embed a list of texts, using cache where available."""
    results: list[list[float]] = []
    uncached_indices: list[int] = []
    uncached_texts: list[str] = []

    for i, t in enumerate(texts):
        cached = _cache_path(t)
        if cached.exists():
            results.append(json.loads(cached.read_text()))
        else:
            results.append([])
            uncached_indices.append(i)
            uncached_texts.append(t)

    if uncached_texts:
        logger.info("Embedding %d uncached texts (of %d total)", len(uncached_texts), len(texts))
        client = _get_client()
        for start in range(0, len(uncached_texts), batch_size):
            batch = uncached_texts[start : start + batch_size]
            resp = client.embeddings.create(
                input=batch,
                model=settings.EMBEDDING_MODEL,
                dimensions=settings.EMBEDDING_DIMENSIONS,
            )
            for j, item in enumerate(resp.data):
                global_idx = uncached_indices[start + j]
                results[global_idx] = item.embedding
                _cache_path(uncached_texts[start + j]).write_text(json.dumps(item.embedding))

    return results


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = float(np.dot(a, b))
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    return dot / norm if norm > 0 else 0.0
