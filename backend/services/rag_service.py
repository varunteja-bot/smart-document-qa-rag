"""Business-logic orchestration shared by FastAPI routes and Streamlit UI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import (
    check_document_access,
    count_chunks,
    delete_document,
    get_collection,
    list_documents,
    list_documents_paginated,
)
from backend.generation.context import (
    build_context,
    filter_by_relevance,
    format_source_location,
)
from backend.generation.llm import generate_answer_result
from backend.generation.prompts import REFUSAL_MESSAGE
from backend.generation.query_rewriting import rewrite_query
from backend.ingestion.processor import save_and_ingest_upload
from backend.models import DocumentInfo, IngestResult, RetrievedChunk
from backend.observability.logging_config import get_logger, log_event
from backend.retrieval.pipeline import RETRIEVAL_MODES, retrieve_documents
from backend.services.cache import QUERY_CACHE

_LOGGER = get_logger("rag_service")


@dataclass
class CitationItem:
    source_index: int
    chunk_id: str
    document_id: str
    file_type: str
    source: str
    section: str
    page: int
    location: str
    text: str
    distance: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass
class AnswerOutcome:
    question: str
    rewritten_query: str
    answer: str
    refused: bool
    mode: str
    reranked: bool
    queries_used: list[str]
    retrieval_latency_ms: float
    llm_latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached: bool = False
    citations: list[CitationItem] = field(default_factory=list)


def _cache_prefix(owner_id: str | None) -> str:
    return f"{owner_id or '__anon__'}:"


def _build_cache_key(
    owner_id: str | None,
    include_public: bool,
    question: str,
    document_ids: Sequence[str] | None,
    mode: str,
    top_k: int,
    final_k: int,
    use_reranker: bool,
    distance_threshold: float | None,
    min_rerank_score: float | None,
    collection_name: str,
) -> str:
    payload = {
        "col": collection_name,
        "public": include_public,
        "q": question.strip().lower(),
        "docs": sorted(set(document_ids)) if document_ids else None,
        "mode": mode,
        "top_k": top_k,
        "final_k": final_k,
        "rerank": use_reranker,
        "dist": distance_threshold,
        "min_rr": min_rerank_score,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"{_cache_prefix(owner_id)}{digest}"


def get_health_status(collection: Collection | None = None) -> dict:
    """Return vector database and configuration readiness summary."""
    col = collection or get_collection()
    docs = list_documents(collection=col)
    chunks = count_chunks(collection=col)
    return {
        "status": "ok",
        "chroma_connected": True,
        "collection": col.name,
        "document_count": len(docs),
        "chunk_count": chunks,
        "embedding_model": config.EMBEDDING_MODEL,
        "reranker_model": config.RERANKER_MODEL,
        "gemini_model": config.GEMINI_MODEL,
        "supported_formats": list(config.SUPPORTED_EXTENSIONS),
    }


def list_stored_documents(
    collection: Collection | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
) -> list[DocumentInfo]:
    """List all indexed documents visible to `owner_id`."""
    return list_documents(
        collection=collection,
        owner_id=owner_id,
        include_public=include_public,
    )


def list_stored_documents_paginated(
    collection: Collection | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[DocumentInfo], int]:
    """List paginated documents visible to `owner_id`."""
    return list_documents_paginated(
        collection=collection,
        owner_id=owner_id,
        include_public=include_public,
        limit=limit,
        offset=offset,
    )


def upload_document_bytes(
    filename: str,
    data_bytes: bytes,
    replace: bool = False,
    owner_id: str | None = None,
    collection: Collection | None = None,
) -> IngestResult:
    """Validate, persist, and index an uploaded document scoped to `owner_id`."""
    result = save_and_ingest_upload(
        filename=filename,
        data_bytes=data_bytes,
        replace=replace,
        owner_id=owner_id,
        collection=collection,
    )
    if result.status in {"ingested", "replaced"}:
        QUERY_CACHE.invalidate_prefix(_cache_prefix(owner_id))
        log_event(
            _LOGGER,
            "document_ingested",
            owner_id=owner_id or "anonymous",
            document_id=result.document_id,
            status=result.status,
            chunk_count=result.chunk_count,
        )
    return result


def remove_document(
    document_id: str,
    owner_id: str | None = None,
    delete_file: bool = True,
    collection: Collection | None = None,
) -> int:
    """Delete a document and its chunks (enforcing ownership when `owner_id` is set)."""
    deleted = delete_document(
        document_id=document_id,
        owner_id=owner_id,
        delete_file=delete_file,
        collection=collection,
    )
    if deleted > 0:
        QUERY_CACHE.invalidate_prefix(_cache_prefix(owner_id))
        log_event(
            _LOGGER,
            "document_deleted",
            owner_id=owner_id or "anonymous",
            document_id=document_id,
            deleted_chunks=deleted,
        )
    return deleted


def _to_citations(chunks: Sequence[RetrievedChunk]) -> list[CitationItem]:
    citations: list[CitationItem] = []
    for idx, item in enumerate(chunks, start=1):
        meta = item.metadata
        citations.append(
            CitationItem(
                source_index=idx,
                chunk_id=item.chunk_id,
                document_id=str(meta.get("document_id", "Unknown")),
                file_type=str(meta.get("file_type", "pdf")).lower(),
                source=str(meta.get("source", "")),
                section=str(meta.get("section", "General")),
                page=int(meta.get("page", 1)),
                location=format_source_location(meta),
                text=item.text,
                distance=item.distance,
                bm25_score=item.bm25_score,
                rrf_score=item.rrf_score,
                rerank_score=item.rerank_score,
            )
        )
    return citations


def answer_question(
    question: str,
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    mode: str | None = None,
    top_k: int | None = None,
    final_k: int | None = None,
    use_reranker: bool = True,
    distance_threshold: float | None = None,
    min_rerank_score: float | None = None,
    chat_history: Sequence[dict[str, str]] | None = None,
    use_cache: bool = True,
    collection: Collection | None = None,
) -> AnswerOutcome:
    """Execute the full RAG pipeline with backend ACL enforcement and safe caching."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    selected_mode = (mode or config.DEFAULT_RETRIEVAL_MODE).strip().lower()
    if selected_mode not in RETRIEVAL_MODES:
        allowed = ", ".join(RETRIEVAL_MODES)
        raise ValueError(f"Unsupported retrieval mode '{selected_mode}'. Allowed: {allowed}")

    col = collection or get_collection()
    check_document_access(
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=col,
    )

    if count_chunks(
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=col,
    ) == 0:
        raise FileNotFoundError("No indexed chunks found for the authorized documents.")

    resolved_top_k = top_k if top_k is not None else config.DEFAULT_TOP_K
    resolved_final_k = final_k if final_k is not None else config.DEFAULT_FINAL_K

    cache_key: str | None = None
    if use_cache and not chat_history:
        cache_key = _build_cache_key(
            owner_id=owner_id,
            include_public=include_public,
            question=cleaned_question,
            document_ids=document_ids,
            mode=selected_mode,
            top_k=resolved_top_k,
            final_k=resolved_final_k,
            use_reranker=use_reranker,
            distance_threshold=distance_threshold,
            min_rerank_score=min_rerank_score,
            collection_name=col.name,
        )
        cached_hit = QUERY_CACHE.get(cache_key)
        if cached_hit is not None:
            log_event(
                _LOGGER,
                "rag_query_cache_hit",
                owner_id=owner_id or "anonymous",
                mode=selected_mode,
            )
            return AnswerOutcome(**{**cached_hit.__dict__, "cached": True})

    rewritten = rewrite_query(cleaned_question, chat_history)

    retrieval_output = retrieve_documents(
        query=rewritten,
        mode=selected_mode,
        top_k=resolved_top_k,
        final_k=resolved_final_k,
        use_reranker=use_reranker,
        distance_threshold=distance_threshold,
        document_ids=document_ids,
        owner_id=owner_id,
        include_public=include_public,
        collection=col,
    )

    filtered = filter_by_relevance(
        retrieval_output.chunks,
        min_rerank_score=min_rerank_score,
    )
    context, included = build_context(
        filtered,
        max_chars=config.MAX_CONTEXT_CHARS,
        include_source_tags=True,
    )

    if not included or not context:
        outcome = AnswerOutcome(
            question=cleaned_question,
            rewritten_query=rewritten,
            answer=REFUSAL_MESSAGE,
            refused=True,
            mode=retrieval_output.mode,
            reranked=retrieval_output.reranked,
            queries_used=retrieval_output.queries_used,
            retrieval_latency_ms=round(retrieval_output.latency_ms, 2),
            llm_latency_ms=0.0,
            citations=[],
        )
        log_event(
            _LOGGER,
            "rag_query_completed",
            owner_id=owner_id or "anonymous",
            mode=outcome.mode,
            refused=True,
            retrieval_latency_ms=outcome.retrieval_latency_ms,
            llm_latency_ms=0.0,
            citations=0,
        )
        return outcome

    llm_response = generate_answer_result(
        question=cleaned_question,
        context=context,
        chat_history=chat_history,
    )
    outcome = AnswerOutcome(
        question=cleaned_question,
        rewritten_query=rewritten,
        answer=llm_response.text,
        refused=llm_response.refused,
        mode=retrieval_output.mode,
        reranked=retrieval_output.reranked,
        queries_used=retrieval_output.queries_used,
        retrieval_latency_ms=round(retrieval_output.latency_ms, 2),
        llm_latency_ms=round(llm_response.latency_ms, 2),
        prompt_tokens=llm_response.prompt_tokens,
        completion_tokens=llm_response.completion_tokens,
        total_tokens=llm_response.total_tokens,
        cached=False,
        citations=_to_citations(included),
    )

    if cache_key is not None:
        QUERY_CACHE.set(cache_key, outcome)

    log_event(
        _LOGGER,
        "rag_query_completed",
        owner_id=owner_id or "anonymous",
        mode=outcome.mode,
        refused=outcome.refused,
        retrieval_latency_ms=outcome.retrieval_latency_ms,
        llm_latency_ms=outcome.llm_latency_ms,
        total_tokens=outcome.total_tokens,
        citations=len(outcome.citations),
    )
    return outcome
