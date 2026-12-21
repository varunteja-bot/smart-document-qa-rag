"""FastAPI application exposing document management, RAG query, and health APIs."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from chromadb.api.models.Collection import Collection
from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from backend import config
from backend.api.dependencies import get_active_collection
from backend.api.schemas import (
    DeleteDocumentResponse,
    DocumentItem,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
    UploadResponse,
)
from backend.generation.llm import LLMServiceError
from backend.services.rag_service import (
    answer_question,
    get_health_status,
    list_stored_documents,
    remove_document,
    upload_document_bytes,
)

app = FastAPI(
    title="Smart Document Q&A RAG API",
    version="0.7.0",
    description=(
        "Enterprise-oriented Retrieval-Augmented Generation API supporting "
        "multi-format document ingestion, Hybrid RRF retrieval, Cross-Encoder "
        "reranking, grounded answers with citations, and health checks."
    ),
)


@app.exception_handler(ValueError)
async def value_error_handler(_, exc: ValueError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(FileNotFoundError)
async def not_found_handler(_, exc: FileNotFoundError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"detail": str(exc)},
    )


@app.exception_handler(LLMServiceError)
async def llm_error_handler(_, exc: LLMServiceError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Check application and vector DB health",
)
def health_check(
    collection: Collection = Depends(get_active_collection),
) -> HealthResponse:
    return HealthResponse(**get_health_status(collection=collection))


@app.get(
    "/documents",
    response_model=DocumentListResponse,
    tags=["Documents"],
    summary="List indexed documents",
)
def get_documents(
    collection: Collection = Depends(get_active_collection),
) -> DocumentListResponse:
    docs = list_stored_documents(collection=collection)
    items = [DocumentItem(**asdict(doc)) for doc in docs]
    return DocumentListResponse(total=len(items), documents=items)


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
    },
    tags=["Documents"],
    summary="Upload and index a document",
)
async def upload_document(
    file: UploadFile = File(...),
    replace: bool = Query(default=False, description="Overwrite if document_id exists"),
    collection: Collection = Depends(get_active_collection),
) -> UploadResponse:
    filename = file.filename or ""
    if not filename.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    suffix = Path(filename).suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {allowed}",
        )

    data_bytes = await file.read()
    if not data_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )
    if len(data_bytes) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum size of {config.MAX_UPLOAD_MB} MB.",
        )

    result = upload_document_bytes(
        filename=filename,
        data_bytes=data_bytes,
        replace=replace,
        collection=collection,
    )
    if result.status == "empty":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.message,
        )

    return UploadResponse(**asdict(result))


@app.delete(
    "/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["Documents"],
    summary="Delete a document and its chunks",
)
def delete_document_route(
    document_id: str,
    delete_file: bool = Query(default=True),
    collection: Collection = Depends(get_active_collection),
) -> DeleteDocumentResponse:
    deleted_chunks = remove_document(
        document_id=document_id,
        delete_file=delete_file,
        collection=collection,
    )
    if deleted_chunks == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found.",
        )
    return DeleteDocumentResponse(
        document_id=document_id,
        deleted_chunks=deleted_chunks,
        message=f"Deleted '{document_id}' ({deleted_chunks} chunks).",
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Q&A"],
    summary="Ask a question and receive a grounded answer with citations",
)
def query_documents(
    payload: QueryRequest,
    collection: Collection = Depends(get_active_collection),
) -> QueryResponse:
    history = [{"question": t.question, "answer": t.answer} for t in payload.chat_history]
    try:
        outcome = answer_question(
            question=payload.question,
            document_ids=payload.document_ids,
            mode=payload.mode,
            top_k=payload.top_k,
            final_k=payload.final_k,
            use_reranker=payload.use_reranker,
            distance_threshold=payload.distance_threshold,
            min_rerank_score=payload.min_rerank_score,
            chat_history=history,
            collection=collection,
        )
    except ConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return QueryResponse(
        question=outcome.question,
        rewritten_query=outcome.rewritten_query,
        answer=outcome.answer,
        refused=outcome.refused,
        mode=outcome.mode,
        reranked=outcome.reranked,
        queries_used=outcome.queries_used,
        retrieval_latency_ms=outcome.retrieval_latency_ms,
        llm_latency_ms=outcome.llm_latency_ms,
        prompt_tokens=outcome.prompt_tokens,
        completion_tokens=outcome.completion_tokens,
        total_tokens=outcome.total_tokens,
        citations=[SourceCitation(**asdict(c)) for c in outcome.citations],
    )
