"""Multi-query retrieval and standalone query expansion modules.

These are implemented separately so evaluations can measure their distinct
accuracy vs. latency/API-cost trade-offs:
- Multi-Query Retrieval: generates N alternative phrasings, runs retrieval for
  each (+ original query), deduplicates by stable `chunk_id`, and fuses via RRF.
- Query Expansion: enriches a single query with relevant synonyms/keywords and
  runs one retrieval pass (lower latency and cost than multi-query).
"""

from __future__ import annotations

import re
from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.generation.llm import LLMServiceError, generate_text
from backend.models import RetrievedChunk
from backend.retrieval.hybrid_search import hybrid_rrf_search, reciprocal_rank_fusion

_PREFIX_CLEAN_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def _parse_generated_queries(raw_text: str, max_count: int) -> list[str]:
    """Strip bullet/number prefixes and clean generated query lines."""
    queries: list[str] = []
    for line in (raw_text or "").splitlines():
        cleaned = _PREFIX_CLEAN_RE.sub("", line).strip().strip('"').strip("'")
        if cleaned:
            queries.append(cleaned)
    return queries[:max_count]


def generate_alternative_queries(
    question: str,
    count: int | None = None,
    model: str | None = None,
) -> list[str]:
    """Return `[original_question, alt_1, ...]` with safe fallback on LLM error."""
    cleaned = (question or "").strip()
    if not cleaned:
        return []

    target = max(1, count if count is not None else config.MULTI_QUERY_COUNT)
    prompt = (
        f"Generate {target} different search queries to retrieve relevant passages "
        "for the user's question.\n"
        "Rules:\n"
        "- Preserve the same intent using varied wording and technical synonyms.\n"
        "- Do not answer the question.\n"
        f"- Return exactly {target} queries, one per line, without numbering or bullets.\n\n"
        f"Original question: {cleaned}\n\n"
        "Queries:"
    )

    try:
        response_text = generate_text(prompt, model=model)
    except (LLMServiceError, ConnectionError):
        return [cleaned]

    generated = _parse_generated_queries(response_text, max_count=target)

    # Always keep the original question first, deduplicating case-insensitively.
    combined: list[str] = [cleaned]
    seen = {cleaned.lower()}
    for q in generated:
        key = q.lower()
        if key not in seen:
            combined.append(q)
            seen.add(key)
    return combined


def expand_query(
    question: str,
    model: str | None = None,
) -> str:
    """Expand a single query with concise domain synonyms and related keywords."""
    cleaned = (question or "").strip()
    if not cleaned:
        return ""

    prompt = (
        "Expand the following search query by adding 3 to 6 closely related keywords, "
        "acronyms, or technical synonyms to improve document search recall.\n"
        "Rules:\n"
        "- Keep all important original terms.\n"
        "- Do not answer the question.\n"
        "- Return only a single short expanded query line with no preamble or bullets.\n\n"
        f"Query: {cleaned}\n\n"
        "Expanded query:"
    )

    try:
        expanded = generate_text(prompt, model=model)
    except (LLMServiceError, ConnectionError):
        return cleaned

    first_line = expanded.splitlines()[0].strip().strip('"').strip("'") if expanded else ""
    return first_line or cleaned


def multi_query_search(
    question: str,
    top_k: int | None = None,
    per_query_k: int | None = None,
    query_count: int | None = None,
    distance_threshold: float | None = None,
    rrf_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
    precomputed_queries: Sequence[str] | None = None,
) -> tuple[list[RetrievedChunk], list[str]]:
    """Run hybrid RRF retrieval across multiple query variants and fuse via RRF."""
    cleaned = (question or "").strip()
    if not cleaned:
        return [], []

    final_k = top_k if top_k is not None else config.DEFAULT_TOP_K
    each_k = per_query_k if per_query_k is not None else config.DEFAULT_TOP_K

    queries = (
        list(precomputed_queries)
        if precomputed_queries is not None
        else generate_alternative_queries(cleaned, count=query_count)
    )
    if not queries:
        return [], []

    ranked_lists: list[list[RetrievedChunk]] = []
    for q in queries:
        hits = hybrid_rrf_search(
            query=q,
            top_k=each_k,
            distance_threshold=distance_threshold,
            rrf_k=rrf_k,
            document_ids=document_ids,
            owner_id=owner_id,
            include_public=include_public,
            collection=collection,
        )
        if hits:
            ranked_lists.append(hits)

    if not ranked_lists:
        return [], queries

    fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k, top_k=final_k)
    return fused, queries


def expanded_query_search(
    question: str,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    rrf_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
    precomputed_expansion: str | None = None,
) -> tuple[list[RetrievedChunk], str]:
    """Expand the query once and run hybrid RRF retrieval."""
    cleaned = (question or "").strip()
    if not cleaned:
        return [], ""

    expanded = (
        precomputed_expansion
        if precomputed_expansion is not None
        else expand_query(cleaned)
    )
    results = hybrid_rrf_search(
        query=expanded,
        top_k=top_k,
        distance_threshold=distance_threshold,
        rrf_k=rrf_k,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=collection,
    )
    return results, expanded
