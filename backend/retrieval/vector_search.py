"""Semantic vector retrieval from ChromaDB with document-level filtering."""

from __future__ import annotations

from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import (
    build_where_filter,
    count_chunks,
    get_collection,
)
from backend.database.embeddings import embed_query
from backend.models import RetrievedChunk


def vector_search(
    query: str,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    document_ids: Sequence[str] | None = None,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-K semantically similar chunks matching optional filters."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    k = top_k if top_k is not None else config.DEFAULT_TOP_K
    if k <= 0:
        return []

    threshold = (
        distance_threshold
        if distance_threshold is not None
        else config.DISTANCE_THRESHOLD
    )
    col = collection or get_collection()
    available = count_chunks(document_ids=document_ids, collection=col)
    if available == 0:
        return []

    query_embedding = embed_query(cleaned_query)
    where = build_where_filter(document_ids)
    query_kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": min(k, available),
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    results = col.query(**query_kwargs)

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    retrieved: list[RetrievedChunk] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        if distance is not None and distance > threshold:
            continue
        meta = dict(metadata) if metadata else {}
        # Backward compatibility: fill chunk_id if absent on older ChromaDB entries.
        meta.setdefault("chunk_id", chunk_id)
        retrieved.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=text or "",
                metadata=meta,
                distance=float(distance) if distance is not None else None,
            )
        )

    return retrieved
