"""Semantic vector retrieval from ChromaDB with document and owner ACL filtering."""

from __future__ import annotations

from typing import Any, Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import (
    build_where_filter,
    count_chunks,
    get_collection,
    is_chunk_accessible,
)
from backend.database.embeddings import embed_query
from backend.models import RetrievedChunk


def _query_raw(
    col: Collection,
    query_embedding: list[float],
    n_results: int,
    where: dict[str, Any] | None,
    threshold: float,
    owner_id: str | None,
    include_public: bool,
) -> list[RetrievedChunk]:
    if n_results <= 0:
        return []
    query_kwargs: dict[str, Any] = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
        "include": ["documents", "metadatas", "distances"],
    }
    if where is not None:
        query_kwargs["where"] = where

    results = col.query(**query_kwargs)
    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    items: list[RetrievedChunk] = []
    for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
        if distance is not None and distance > threshold:
            continue
        meta = dict(metadata) if metadata else {}
        if not is_chunk_accessible(meta, owner_id=owner_id, include_public=include_public):
            continue
        meta.setdefault("chunk_id", chunk_id)
        items.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                text=text or "",
                metadata=meta,
                distance=float(distance) if distance is not None else None,
            )
        )
    return items


def vector_search(
    query: str,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-K semantically similar chunks scoped to authorized documents."""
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
    available = count_chunks(
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=col,
    )
    if available == 0:
        return []

    query_embedding = embed_query(cleaned_query)

    # Strict single-owner or unauthenticated path: push filter directly to ChromaDB.
    if owner_id is None or not include_public:
        where = build_where_filter(document_ids, owner_id=owner_id)
        return _query_raw(
            col=col,
            query_embedding=query_embedding,
            n_results=min(k, available),
            where=where,
            threshold=threshold,
            owner_id=owner_id,
            include_public=include_public,
        )

    # Authenticated + include_public=True: query owner chunks & public chunks separately,
    # then merge by distance so another user's chunks can never crowd out or leak.
    merged: dict[str, RetrievedChunk] = {}

    owned_count = count_chunks(
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=False,
        collection=col,
    )
    if owned_count > 0:
        for item in _query_raw(
            col=col,
            query_embedding=query_embedding,
            n_results=min(k, owned_count),
            where=build_where_filter(document_ids, owner_id=owner_id),
            threshold=threshold,
            owner_id=owner_id,
            include_public=False,
        ):
            merged[item.chunk_id] = item

    total_col = col.count()
    if total_col > 0:
        for item in _query_raw(
            col=col,
            query_embedding=query_embedding,
            n_results=min(k * 3, total_col),
            where=build_where_filter(document_ids, owner_id=None),
            threshold=threshold,
            owner_id=owner_id,
            include_public=True,
        ):
            merged.setdefault(item.chunk_id, item)

    ordered = sorted(
        merged.values(),
        key=lambda c: c.distance if c.distance is not None else float("inf"),
    )
    return ordered[:k]
