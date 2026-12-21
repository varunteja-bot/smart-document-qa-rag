"""Improved BM25 keyword retrieval with technical-term tokenization and ACL filtering."""

from __future__ import annotations

import re
from typing import Any, Sequence

from chromadb.api.models.Collection import Collection
from rank_bm25 import BM25Okapi

from backend import config
from backend.database.chroma_client import (
    build_where_filter,
    get_collection,
    is_chunk_accessible,
)
from backend.models import RetrievedChunk

# Preserves acronyms, hyphenated terms, dotted names, and tokens like c++, c#, f1, l2.
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+\-#.][a-z0-9]+|[+#]+)*")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "its", "of", "on", "or",
        "that", "the", "their", "this", "to", "was", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would",
    }
)


def tokenize_text(text: str, remove_stopwords: bool = True) -> list[str]:
    """Lowercase and tokenize text while keeping technical terms intact."""
    if not text:
        return []
    tokens = [tok.strip(".") for tok in _TOKEN_RE.findall(text.lower())]
    tokens = [tok for tok in tokens if tok]
    if not remove_stopwords:
        return tokens
    filtered = [tok for tok in tokens if tok not in _STOPWORDS]
    return filtered if filtered else tokens


def bm25_search(
    query: str,
    top_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
    include_zero_scores: bool = False,
) -> list[RetrievedChunk]:
    """Retrieve keyword-matched chunks using BM25Okapi scoped to authorized docs."""
    query_tokens = tokenize_text(query)
    if not query_tokens:
        return []

    k = top_k if top_k is not None else config.BM25_TOP_K
    if k <= 0:
        return []

    col = collection or get_collection()
    where_owner = owner_id if (owner_id is not None and not include_public) else None
    where = build_where_filter(document_ids, owner_id=where_owner)
    get_kwargs: dict[str, Any] = {"include": ["documents", "metadatas"]}
    if where is not None:
        get_kwargs["where"] = where

    data = col.get(**get_kwargs)
    raw_ids = data.get("ids") or []
    raw_docs = data.get("documents") or []
    raw_metas = data.get("metadatas") or []

    # Enforce backend ACL before scoring so unauthorized chunks never enter BM25 IDF stats.
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for cid, doc, meta in zip(raw_ids, raw_docs, raw_metas):
        if is_chunk_accessible(meta, owner_id=owner_id, include_public=include_public):
            ids.append(str(cid))
            documents.append(doc or "")
            metadatas.append(dict(meta) if meta else {})

    if not ids:
        return []

    corpus_tokens = [tokenize_text(doc) for doc in documents]
    bm25 = BM25Okapi(corpus_tokens)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)

    # Pair each chunk with an effective score. On tiny filtered corpora (e.g. a
    # 1- or 2-chunk document), BM25Okapi's IDF becomes negative when a query term
    # appears in >=50% of chunks; keep overlapping chunks with a small positive
    # tie-breaker so exact keyword matches are never dropped.
    scored_indices: list[tuple[float, int]] = []
    for idx, doc_tokens in enumerate(corpus_tokens):
        overlap = len(query_token_set.intersection(doc_tokens))
        raw_score = float(scores[idx])
        if overlap == 0 and not include_zero_scores:
            continue
        effective_score = raw_score if raw_score > 0.0 else (overlap / len(query_token_set)) * 1e-4
        scored_indices.append((effective_score, idx))

    scored_indices.sort(key=lambda pair: (pair[0], -pair[1]), reverse=True)

    results: list[RetrievedChunk] = []
    for score, idx in scored_indices[:k]:
        chunk_id = ids[idx]
        meta = metadatas[idx]
        meta.setdefault("chunk_id", chunk_id)
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=documents[idx],
                metadata=meta,
                bm25_score=score,
            )
        )

    return results
