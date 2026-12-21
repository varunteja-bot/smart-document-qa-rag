"""Backward-compatible wrapper around `backend.retrieval.reranking`.

Preserves `rerank(query, chunks)` returning sorted `(score, chunk)` pairs for
existing evaluation and experiment scripts.
"""

from __future__ import annotations

from typing import Sequence

from backend.retrieval.reranking import rerank_chunks, rerank_texts


def rerank(query: str, chunks: Sequence[str]) -> list[tuple[float, str]]:
    """Score and sort plain text chunks against `query` using the Cross-Encoder."""
    return rerank_texts(query, chunks)


__all__ = ["rerank", "rerank_chunks"]
