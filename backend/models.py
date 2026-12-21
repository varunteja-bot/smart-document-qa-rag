"""Shared data structures used across ingestion, retrieval, and generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ExtractedUnit:
    """Common representation of one extracted unit (e.g., PDF page, slide, sheet)."""

    text: str
    page: int = 1
    section: str = ""
    file_type: str = "pdf"
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk prepared for embedding and storage in ChromaDB."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class RetrievedChunk:
    """A retrieved chunk that preserves its stable ID and metadata end-to-end."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


@dataclass(frozen=True)
class DocumentInfo:
    """Summary information about a document stored in ChromaDB."""

    document_id: str
    chunk_count: int
    source: str = ""
    file_type: str = "pdf"
    content_hash: str = ""
    owner_id: str | None = None


@dataclass(frozen=True)
class IngestResult:
    """Structured outcome returned by the ingestion pipeline."""

    document_id: str
    status: str  # "ingested" | "skipped_duplicate" | "empty" | "replaced"
    chunk_count: int
    message: str
    content_hash: str = ""


@dataclass(frozen=True)
class LLMResponse:
    """Structured generation output with latency, token usage, and refusal flag."""

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    refused: bool = False
