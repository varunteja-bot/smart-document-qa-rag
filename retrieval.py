"""Backward-compatible wrapper around `backend.retrieval.vector_search`.

Preserves `retrieve(query, n_results=3, distance_threshold=1.5)` returning
`(chunks, metadatas, distances)` while adding optional `document_ids` filtering.
"""

from __future__ import annotations

from typing import Sequence

from backend.retrieval.vector_search import vector_search


def retrieve(
    query: str,
    n_results: int = 3,
    distance_threshold: float = 1.5,
    document_ids: Sequence[str] | None = None,
) -> tuple[list[str], list[dict], list[float]]:
    """Retrieve semantically similar chunks from ChromaDB."""
    results = vector_search(
        query=query,
        top_k=n_results,
        distance_threshold=distance_threshold,
        document_ids=document_ids,
    )
    chunks = [item.text for item in results]
    metadatas = [item.metadata for item in results]
    distances = [item.distance if item.distance is not None else 0.0 for item in results]
    return chunks, metadatas, distances
