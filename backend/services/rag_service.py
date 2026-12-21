"""Business-logic orchestration shared by FastAPI routes and Streamlit UI.

Keeping RAG workflow orchestration out of HTTP route handlers ensures clean
separation of concerns, unit-testable functions, and zero duplicated logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import (
    count_chunks,
    delete_document,
    get_collection,
    list_documents,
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
from backend.retrieval.pipeline import RETRIEVAL_MODES, retrieve_documents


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
    citations: list[CitationItem] = field(default_factory=list)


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


def list_stored_documents(collection: Collection | None = None) -> list[DocumentInfo]:
    """List all indexed documents in ChromaDB."""
    return list_documents(collection=collection)


def upload_document_bytes(
    filename: str,
    data_bytes: bytes,
    replace: bool = False,
    collection: Collection | None = None,
) -> IngestResult:
    """Validate, persist, and index an uploaded document."""
    return save_and_ingest_upload(
        filename=filename,
        data_bytes=data_bytes,
        replace=replace,
        collection=collection,
    )


def remove_document(
    document_id: str,
    delete_file: bool = True,
    collection: Collection | None = None,
) -> int:
    """Delete a document and its chunks; returns count of deleted chunks."""
    return delete_document(
        document_id=document_id,
        delete_file=delete_file,
        collection=collection,
    )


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
    mode: str | None = None,
    top_k: int | None = None,
    final_k: int | None = None,
    use_reranker: bool = True,
    distance_threshold: float | None = None,
    min_rerank_score: float | None = None,
    chat_history: Sequence[dict[str, str]] | None = None,
    collection: Collection | None = None,
) -> AnswerOutcome:
    """Execute the full RAG pipeline: rewrite -> retrieve -> filter -> build context -> generate."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    selected_mode = (mode or config.DEFAULT_RETRIEVAL_MODE).strip().lower()
    if selected_mode not in RETRIEVAL_MODES:
        allowed = ", ".join(RETRIEVAL_MODES)
        raise ValueError(f"Unsupported retrieval mode '{selected_mode}'. Allowed: {allowed}")

    col = collection or get_collection()
    if count_chunks(document_ids=document_ids, collection=col) == 0:
        raise FileNotFoundError("No indexed chunks found for the selected documents.")

    rewritten = rewrite_query(cleaned_question, chat_history)

    retrieval_output = retrieve_documents(
        query=rewritten,
        mode=selected_mode,
        top_k=top_k if top_k is not None else config.DEFAULT_TOP_K,
        final_k=final_k if final_k is not None else config.DEFAULT_FINAL_K,
        use_reranker=use_reranker,
        distance_threshold=distance_threshold,
        document_ids=document_ids,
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
        return AnswerOutcome(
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

    llm_response = generate_answer_result(
        question=cleaned_question,
        context=context,
        chat_history=chat_history,
    )
    return AnswerOutcome(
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
        citations=_to_citations(included),
    )
