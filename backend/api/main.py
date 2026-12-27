"""FastAPI application with authentication, owner ACL, request tracing, and pagination."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from chromadb.api.models.Collection import Collection
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import JSONResponse

from backend import config
from backend.api.dependencies import (
    get_active_collection,
    get_current_user,
    get_user_store,
)
from backend.api.schemas import (
    AuthTokenResponse,
    DeleteDocumentResponse,
    DocumentItem,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    LoginRequest,
    QueryRequest,
    QueryResponse,
    RegisterRequest,
    SourceCitation,
    UploadResponse,
    UserProfile,
)
from backend.database.postgres import DatabaseConnectionError, close_postgres_pool
from backend.generation.llm import LLMServiceError
from backend.observability.logging_config import (
    get_logger,
    log_event,
    reset_request_id,
    set_request_id,
)
from backend.security.auth import (
    AuthError,
    InvalidCredentialsError,
    UserRecord,
    UserStore,
    create_access_token,
)
from backend.services.rag_service import (
    answer_question,
    get_health_status,
    list_stored_documents_paginated,
    remove_document,
    upload_document_bytes,
)

_LOGGER = get_logger("rag_api")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    yield
    close_postgres_pool()


app = FastAPI(
    title="Smart Document Q&A RAG API",
    version="0.9.0",
    lifespan=_lifespan,
    description=(
        "Enterprise-oriented Retrieval-Augmented Generation API with user "
        "authentication, backend document ACL isolation, Hybrid RRF retrieval, "
        "Cross-Encoder reranking, structured request tracing, and citations."
    ),
)


@app.middleware("http")
async def request_tracing_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    token = set_request_id(request_id)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        log_event(
            _LOGGER,
            "http_request_error",
            method=request.method,
            path=request.url.path,
            duration_ms=elapsed_ms,
        )
        reset_request_id(token)
        raise

    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = str(elapsed_ms)
    log_event(
        _LOGGER,
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=elapsed_ms,
    )
    reset_request_id(token)
    return response


@app.exception_handler(InvalidCredentialsError)
async def invalid_creds_handler(_, exc: InvalidCredentialsError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_401_UNAUTHORIZED,
        content={"detail": str(exc)},
    )


@app.exception_handler(AuthError)
async def auth_error_handler(_, exc: AuthError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)},
    )


@app.exception_handler(PermissionError)
async def permission_error_handler(_, exc: PermissionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content={"detail": str(exc)},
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


@app.exception_handler(DatabaseConnectionError)
async def db_error_handler(_, exc: DatabaseConnectionError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": str(exc)},
    )


# ==================================================
# SYSTEM
# ==================================================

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


# ==================================================
# AUTHENTICATION
# ==================================================

@app.post(
    "/auth/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}},
    tags=["Auth"],
    summary="Register a new user account",
)
def register(
    payload: RegisterRequest,
    user_store: UserStore = Depends(get_user_store),
) -> AuthTokenResponse:
    user = user_store.register_user(
        username=payload.username,
        email=payload.email,
        password=payload.password,
    )
    token = create_access_token(user)
    return AuthTokenResponse(
        access_token=token,
        expires_in_seconds=config.AUTH_TOKEN_TTL_SECONDS,
        user=UserProfile(**asdict(user)),
    )


@app.post(
    "/auth/login",
    response_model=AuthTokenResponse,
    responses={401: {"model": ErrorResponse}},
    tags=["Auth"],
    summary="Authenticate and issue a Bearer access token",
)
def login(
    payload: LoginRequest,
    user_store: UserStore = Depends(get_user_store),
) -> AuthTokenResponse:
    user = user_store.authenticate_user(
        username_or_email=payload.username_or_email,
        password=payload.password,
    )
    token = create_access_token(user)
    return AuthTokenResponse(
        access_token=token,
        expires_in_seconds=config.AUTH_TOKEN_TTL_SECONDS,
        user=UserProfile(**asdict(user)),
    )


@app.get(
    "/auth/me",
    response_model=UserProfile,
    responses={401: {"model": ErrorResponse}},
    tags=["Auth"],
    summary="Return the authenticated user's profile",
)
def me(current_user: UserRecord = Depends(get_current_user)) -> UserProfile:
    return UserProfile(**asdict(current_user))


# ==================================================
# DOCUMENTS (ACL PROTECTED)
# ==================================================

@app.get(
    "/documents",
    response_model=DocumentListResponse,
    responses={401: {"model": ErrorResponse}},
    tags=["Documents"],
    summary="List authorized documents with pagination",
)
def get_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    include_public: bool = Query(default=False),
    current_user: UserRecord = Depends(get_current_user),
    collection: Collection = Depends(get_active_collection),
) -> DocumentListResponse:
    docs, total = list_stored_documents_paginated(
        collection=collection,
        owner_id=current_user.user_id,
        include_public=include_public,
        limit=limit,
        offset=offset,
    )
    items = [DocumentItem(**asdict(doc)) for doc in docs]
    return DocumentListResponse(total=total, limit=limit, offset=offset, documents=items)


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
    },
    tags=["Documents"],
    summary="Upload and index a document owned by the current user",
)
async def upload_document(
    file: UploadFile = File(...),
    replace: bool = Query(default=False, description="Overwrite if document_id exists"),
    current_user: UserRecord = Depends(get_current_user),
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
        owner_id=current_user.user_id,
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
    responses={
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
    tags=["Documents"],
    summary="Delete a document owned by the current user",
)
def delete_document_route(
    document_id: str,
    delete_file: bool = Query(default=True),
    current_user: UserRecord = Depends(get_current_user),
    collection: Collection = Depends(get_active_collection),
) -> DeleteDocumentResponse:
    deleted_chunks = remove_document(
        document_id=document_id,
        owner_id=current_user.user_id,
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


# ==================================================
# Q&A (ACL PROTECTED)
# ==================================================

@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"model": ErrorResponse},
        401: {"model": ErrorResponse},
        403: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
    tags=["Q&A"],
    summary="Ask a question over authorized documents",
)
def query_documents(
    payload: QueryRequest,
    current_user: UserRecord = Depends(get_current_user),
    collection: Collection = Depends(get_active_collection),
) -> QueryResponse:
    history = [{"question": t.question, "answer": t.answer} for t in payload.chat_history]
    try:
        outcome = answer_question(
            question=payload.question,
            document_ids=payload.document_ids,
            owner_id=current_user.user_id,
            include_public=payload.include_public,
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
        cached=outcome.cached,
        citations=[SourceCitation(**asdict(c)) for c in outcome.citations],
    )
