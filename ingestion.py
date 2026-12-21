"""Backward-compatible wrapper around `backend.ingestion.processor`.

Preserves `ingest_pdf(pdf_path)` for existing scripts while delegating all
extraction, chunking, validation, and ChromaDB storage to one unified pipeline.
"""

from __future__ import annotations

from backend.ingestion.processor import ingest_file


def ingest_pdf(pdf_path: str, replace: bool = False) -> int:
    """Ingest a PDF file into ChromaDB and return its stored chunk count."""
    print(f"\nProcessing: {pdf_path}")
    result = ingest_file(pdf_path, replace=replace)
    print(result.message)
    return result.chunk_count
