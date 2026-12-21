"""Hybrid retrieval combining semantic vector search, BM25, and RRF fusion.

Reciprocal Rank Fusion (RRF) formula:
    RRF_score(d) = sum_i  1 / (k + rank_i(d))
where `rank_i(d)` is the 1-indexed rank of chunk `d` in retriever `i`.

Why `k = 60` (Cormack et al., 2009)?
- A small `k` (e.g., 1) gives rank #1 hugely disproportionate weight over rank #2.
- A moderate `k = 60` smooths scores so a chunk appearing high across BOTH vector
  and BM25 rankings beats a chunk that scored #1 on only one signal.
"""

from __future__ import annotations

from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.models import RetrievedChunk
from backend.retrieval.keyword_search import bm25_search
from backend.retrieval.vector_search import vector_search


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedChunk]],
    k: int | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Fuse multiple ranked `RetrievedChunk` lists using Reciprocal Rank Fusion."""
    smoothing_k = k if k is not None else config.RRF_K
    if smoothing_k < 0:
        raise ValueError("RRF smoothing constant `k` must be non-negative.")

    fused: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        seen_in_list: set[str] = set()
        rank = 1
        for item in ranked:
            # Guard against duplicate chunk IDs inside a single list.
            if item.chunk_id in seen_in_list:
                continue
            seen_in_list.add(item.chunk_id)

            contribution = 1.0 / (smoothing_k + rank)
            if item.chunk_id not in fused:
                fused[item.chunk_id] = RetrievedChunk(
                    chunk_id=item.chunk_id,
                    text=item.text,
                    metadata=dict(item.metadata),
                    distance=item.distance,
                    bm25_score=item.bm25_score,
                    rrf_score=contribution,
                    rerank_score=item.rerank_score,
                )
            else:
                existing = fused[item.chunk_id]
                existing.rrf_score = (existing.rrf_score or 0.0) + contribution
                if existing.distance is None and item.distance is not None:
                    existing.distance = item.distance
                if existing.bm25_score is None and item.bm25_score is not None:
                    existing.bm25_score = item.bm25_score
                if existing.rerank_score is None and item.rerank_score is not None:
                    existing.rerank_score = item.rerank_score
            rank += 1

    ordered = sorted(
        fused.values(),
        key=lambda c: (-(c.rrf_score or 0.0), c.chunk_id),
    )
    return ordered[:top_k] if top_k is not None else ordered


def hybrid_union_search(
    query: str,
    top_k: int | None = None,
    vector_top_k: int | None = None,
    bm25_top_k: int | None = None,
    distance_threshold: float | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Combine vector and BM25 candidates by simple ID-based union (no RRF).

    Provided so evaluations can benchmark plain union vs. Reciprocal Rank Fusion.
    """
    v_k = vector_top_k if vector_top_k is not None else config.DEFAULT_TOP_K
    b_k = bm25_top_k if bm25_top_k is not None else config.DEFAULT_TOP_K

    vector_results = vector_search(
        query=query,
        top_k=v_k,
        distance_threshold=distance_threshold,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=collection,
    )
    bm25_results = bm25_search(
        query=query,
        top_k=b_k,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=collection,
    )

    combined: dict[str, RetrievedChunk] = {}
    for item in vector_results:
        combined[item.chunk_id] = RetrievedChunk(
            chunk_id=item.chunk_id,
            text=item.text,
            metadata=dict(item.metadata),
            distance=item.distance,
        )
    for item in bm25_results:
        if item.chunk_id in combined:
            combined[item.chunk_id].bm25_score = item.bm25_score
        else:
            combined[item.chunk_id] = RetrievedChunk(
                chunk_id=item.chunk_id,
                text=item.text,
                metadata=dict(item.metadata),
                bm25_score=item.bm25_score,
            )

    results = list(combined.values())
    return results[:top_k] if top_k is not None else results


def hybrid_rrf_search(
    query: str,
    top_k: int | None = None,
    vector_top_k: int | None = None,
    bm25_top_k: int | None = None,
    distance_threshold: float | None = None,
    rrf_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> list[RetrievedChunk]:
    """Retrieve candidates with vector + BM25 and fuse them using RRF."""
    v_k = vector_top_k if vector_top_k is not None else config.DEFAULT_TOP_K
    b_k = bm25_top_k if bm25_top_k is not None else config.BM25_TOP_K
    final_k = top_k if top_k is not None else config.DEFAULT_TOP_K

    vector_results = vector_search(
        query=query,
        top_k=v_k,
        distance_threshold=distance_threshold,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=collection,
    )
    bm25_results = bm25_search(
        query=query,
        top_k=b_k,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=collection,
    )

    if not vector_results and not bm25_results:
        return []

    return reciprocal_rank_fusion(
        [vector_results, bm25_results],
        k=rrf_k,
        top_k=final_k,
    )
