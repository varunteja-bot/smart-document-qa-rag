"""Single reusable document ingestion pipeline.

Replaces the duplicated ingestion logic previously split between `app.py` and
`ingestion.py`. Validates inputs, prevents duplicate uploads, cleans up stale
chunks when replacing a document, and persists embeddings to ChromaDB.
"""

from __future__ import annotations

from pathlib import Path

from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import (
    find_document_by_hash,
    get_collection,
    get_document_chunk_ids,
)
from backend.database.embeddings import embed_texts
from backend.ingestion.chunking import chunk_units
from backend.ingestion.extractors import (
    compute_bytes_hash,
    compute_file_hash,
    extract_document,
    sanitize_filename,
)
from backend.models import IngestResult


def _validate_extension(filename: str) -> None:
    suffix = Path(filename).suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise ValueError(f"Unsupported file type '{suffix}'. Allowed: {allowed}")


def _relative_source(file_path: Path) -> str:
    """Store source path relative to BASE_DIR when possible for portability."""
    try:
        return str(file_path.resolve().relative_to(config.BASE_DIR))
    except ValueError:
        return str(file_path)


def ingest_file(
    file_path: str | Path,
    document_id: str | None = None,
    replace: bool = False,
    collection: Collection | None = None,
) -> IngestResult:
    """Extract, chunk, embed, and store a document file in ChromaDB."""
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    _validate_extension(path.name)
    size_bytes = path.stat().st_size
    if size_bytes == 0:
        return IngestResult(
            document_id=document_id or path.name,
            status="empty",
            chunk_count=0,
            message="The uploaded file is empty (0 bytes).",
        )
    if size_bytes > config.MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the maximum allowed size of {config.MAX_UPLOAD_MB} MB."
        )

    doc_id = sanitize_filename(document_id or path.name)
    content_hash = compute_file_hash(path)
    col = collection or get_collection()

    existing_ids = get_document_chunk_ids(doc_id, collection=col)
    if existing_ids and not replace:
        return IngestResult(
            document_id=doc_id,
            status="skipped_duplicate",
            chunk_count=len(existing_ids),
            message=f"'{doc_id}' is already indexed ({len(existing_ids)} chunks).",
            content_hash=content_hash,
        )

    if not replace:
        hash_match = find_document_by_hash(content_hash, collection=col)
        if hash_match:
            return IngestResult(
                document_id=hash_match,
                status="skipped_duplicate",
                chunk_count=len(get_document_chunk_ids(hash_match, collection=col)),
                message=f"Identical content already indexed as '{hash_match}'.",
                content_hash=content_hash,
            )

    units = extract_document(path)
    if not units:
        return IngestResult(
            document_id=doc_id,
            status="empty",
            chunk_count=0,
            message=f"No readable text could be extracted from '{doc_id}'.",
            content_hash=content_hash,
        )

    chunks = chunk_units(
        units=units,
        document_id=doc_id,
        source=_relative_source(path),
        content_hash=content_hash,
    )
    if not chunks:
        return IngestResult(
            document_id=doc_id,
            status="empty",
            chunk_count=0,
            message=f"No chunks were generated from '{doc_id}'.",
            content_hash=content_hash,
        )

    embeddings = embed_texts([chunk.text for chunk in chunks])

    # Remove old chunks first when replacing so stale trailing IDs cannot linger.
    if existing_ids and replace:
        col.delete(ids=existing_ids)

    col.upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        embeddings=embeddings,
        metadatas=[chunk.metadata for chunk in chunks],
    )

    status = "replaced" if existing_ids else "ingested"
    return IngestResult(
        document_id=doc_id,
        status=status,
        chunk_count=len(chunks),
        message=f"Successfully {status} '{doc_id}' ({len(chunks)} chunks).",
        content_hash=content_hash,
    )


def save_and_ingest_upload(
    filename: str,
    data_bytes: bytes,
    replace: bool = False,
    collection: Collection | None = None,
) -> IngestResult:
    """Safely save uploaded bytes into DATA_DIR and run the ingestion pipeline."""
    safe_name = sanitize_filename(filename)
    _validate_extension(safe_name)

    if not data_bytes:
        return IngestResult(
            document_id=safe_name,
            status="empty",
            chunk_count=0,
            message="The uploaded file is empty (0 bytes).",
        )
    if len(data_bytes) > config.MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the maximum allowed size of {config.MAX_UPLOAD_MB} MB."
        )

    col = collection or get_collection()
    content_hash = compute_bytes_hash(data_bytes)

    # Check duplicates before writing to disk.
    existing_ids = get_document_chunk_ids(safe_name, collection=col)
    if existing_ids and not replace:
        return IngestResult(
            document_id=safe_name,
            status="skipped_duplicate",
            chunk_count=len(existing_ids),
            message=f"'{safe_name}' is already indexed ({len(existing_ids)} chunks).",
            content_hash=content_hash,
        )
    if not replace:
        hash_match = find_document_by_hash(content_hash, collection=col)
        if hash_match:
            return IngestResult(
                document_id=hash_match,
                status="skipped_duplicate",
                chunk_count=len(get_document_chunk_ids(hash_match, collection=col)),
                message=f"Identical content already indexed as '{hash_match}'.",
                content_hash=content_hash,
            )

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    destination = (config.DATA_DIR / safe_name).resolve()
    if destination.parent != config.DATA_DIR.resolve():
        raise ValueError("Invalid upload path.")

    destination.write_bytes(data_bytes)
    try:
        return ingest_file(
            destination,
            document_id=safe_name,
            replace=replace,
            collection=col,
        )
    except Exception:
        # Clean up newly written file only if it wasn't replacing an existing one.
        if not existing_ids and destination.is_file():
            destination.unlink()
        raise
