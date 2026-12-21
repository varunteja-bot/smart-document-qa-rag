"""Unified retrieval pipeline dispatcher with latency timing and ACL support."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.models import RetrievedChunk
from backend.retrieval.hybrid_search import hybrid_rrf_search, hybrid_union_search
from backend.retrieval.keyword_search import bm25_search
from backend.retrieval.query_expansion import expanded_query_search, multi_query_search
from backend.retrieval.reranking import rerank_chunks
from backend.retrieval.vector_search import vector_search

RETRIEVAL_MODES: dict[str, str] = {
    "hybrid_rrf": "Hybrid + RRF (Recommended)",
    "vector": "Vector Only",
    "bm25": "BM25 Keyword",
    "hybrid_union": "Hybrid Union (No RRF)",
    "multi_query": "Multi-Query + RRF",
    "query_expansion": "Query Expansion + RRF",
}


@dataclass
class RetrievalOutput:
    """Structured retrieval result including timing and executed queries."""

    chunks: list[RetrievedChunk]
    mode: str
    latency_ms: float
    queries_used: list[str] = field(default_factory=list)
    reranked: bool = False


def retrieve_documents(
    query: str,
    mode: str | None = None,
    top_k: int | None = None,
    final_k: int | None = None,
    use_reranker: bool = True,
    distance_threshold: float | None = None,
    rrf_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> RetrievalOutput:
    """Run the selected retrieval strategy with optional Cross-Encoder reranking."""
    selected_mode = (mode or config.DEFAULT_RETRIEVAL_MODE).strip().lower()
    if selected_mode not in RETRIEVAL_MODES:
        allowed = ", ".join(RETRIEVAL_MODES)
        raise ValueError(f"Unknown retrieval mode '{selected_mode}'. Allowed: {allowed}")

    candidate_k = top_k if top_k is not None else config.DEFAULT_TOP_K
    out_k = final_k if final_k is not None else config.DEFAULT_FINAL_K
    queries_used = [query.strip()] if query and query.strip() else []

    start = time.perf_counter()

    if selected_mode == "vector":
        candidates = vector_search(
            query=query,
            top_k=candidate_k,
            distance_threshold=distance_threshold,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
    elif selected_mode == "bm25":
        candidates = bm25_search(
            query=query,
            top_k=candidate_k,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
    elif selected_mode == "hybrid_union":
        candidates = hybrid_union_search(
            query=query,
            top_k=max(candidate_k * 2, out_k),
            vector_top_k=candidate_k,
            bm25_top_k=candidate_k,
            distance_threshold=distance_threshold,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
    elif selected_mode == "hybrid_rrf":
        candidates = hybrid_rrf_search(
            query=query,
            top_k=candidate_k,
            distance_threshold=distance_threshold,
            rrf_k=rrf_k,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
    elif selected_mode == "multi_query":
        candidates, queries_used = multi_query_search(
            question=query,
            top_k=candidate_k,
            per_query_k=candidate_k,
            distance_threshold=distance_threshold,
            rrf_k=rrf_k,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
    else:  # "query_expansion"
        candidates, expanded = expanded_query_search(
            question=query,
            top_k=candidate_k,
            distance_threshold=distance_threshold,
            rrf_k=rrf_k,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
        queries_used = [expanded] if expanded else []

    did_rerank = False
    if use_reranker and candidates:
        final_chunks = rerank_chunks(query=query, candidates=candidates, top_k=out_k)
        did_rerank = True
    else:
        final_chunks = candidates[:out_k]

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return RetrievalOutput(
        chunks=final_chunks,
        mode=selected_mode,
        latency_ms=elapsed_ms,
        queries_used=queries_used,
        reranked=did_rerank,
    )
