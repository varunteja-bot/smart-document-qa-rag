"""Pydantic v2 request and response schemas for the FastAPI REST API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RetrievalModeLiteral = Literal[
    "hybrid_rrf",
    "vector",
    "bm25",
    "hybrid_union",
    "multi_query",
    "query_expansion",
]


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username_or_email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    user_id: str
    username: str
    email: str
    created_at: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    user: UserProfile


class HealthResponse(BaseModel):
    status: str
    chroma_connected: bool
    collection: str
    document_count: int
    chunk_count: int
    embedding_model: str
    reranker_model: str
    gemini_model: str
    supported_formats: list[str]


class DocumentItem(BaseModel):
    document_id: str
    chunk_count: int
    source: str = ""
    file_type: str = "pdf"
    content_hash: str = ""
    owner_id: str | None = None


class DocumentListResponse(BaseModel):
    total: int
    limit: int
    offset: int
    documents: list[DocumentItem]


class UploadResponse(BaseModel):
    document_id: str
    status: str
    chunk_count: int
    message: str
    content_hash: str = ""


class DeleteDocumentResponse(BaseModel):
    document_id: str
    deleted_chunks: int
    message: str


class ChatTurn(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=8000)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval. Omit or pass null to search all authorized documents.",
    )
    include_public: bool = Field(
        default=False,
        description="Include legacy pre-auth documents that have no owner_id.",
    )
    mode: RetrievalModeLiteral = Field(default="hybrid_rrf")
    top_k: int = Field(default=5, ge=1, le=25)
    final_k: int = Field(default=3, ge=1, le=10)
    use_reranker: bool = Field(default=True)
    distance_threshold: float = Field(default=1.5, ge=0.1, le=3.0)
    min_rerank_score: float | None = Field(default=None, ge=-20.0, le=20.0)
    chat_history: list[ChatTurn] = Field(default_factory=list)


class SourceCitation(BaseModel):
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


class QueryResponse(BaseModel):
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
    citations: list[SourceCitation]


class ErrorResponse(BaseModel):
    detail: str
