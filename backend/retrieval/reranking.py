"""Lazy-loaded Cross-Encoder reranker that preserves chunk IDs and metadata."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sentence_transformers import CrossEncoder

from backend import config
from backend.models import RetrievedChunk


@lru_cache(maxsize=1)
def get_reranker_model(model_name: str | None = None) -> CrossEncoder:
    """Return the cached CrossEncoder model instance."""
    resolved_name = model_name or config.RERANKER_MODEL
    return CrossEncoder(resolved_name)


def rerank_chunks(
    query: str,
    candidates: Sequence[RetrievedChunk],
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Score and sort `RetrievedChunk` objects without losing IDs or metadata."""
    if not candidates or not (query or "").strip():
        return []

    model = get_reranker_model()
    pairs = [[query, item.text] for item in candidates]
    scores = model.predict(pairs)

    scored: list[RetrievedChunk] = []
    for item, score in zip(candidates, scores):
        item.rerank_score = float(score)
        scored.append(item)

    scored.sort(key=lambda c: c.rerank_score if c.rerank_score is not None else float("-inf"), reverse=True)
    return scored[:top_k] if top_k is not None else scored


def rerank_texts(query: str, chunks: Sequence[str]) -> list[tuple[float, str]]:
    """Backward-compatible helper returning `(score, text)` pairs."""
    if not chunks or not (query or "").strip():
        return []

    model = get_reranker_model()
    pairs = [[query, chunk] for chunk in chunks]
    scores = model.predict(pairs)

    return sorted(
        ((float(score), chunk) for score, chunk in zip(scores, chunks)),
        key=lambda pair: pair[0],
        reverse=True,
    )
