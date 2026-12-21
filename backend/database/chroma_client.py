"""Centralized ChromaDB persistent client and document-level helpers.

All database access goes through this module so collection names, paths,
filtering logic, and backward-compatible metadata lookups stay consistent.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.api.models.Collection import Collection

from backend import config
from backend.models import DocumentInfo


@lru_cache(maxsize=2)
def get_chroma_client(db_path: str | None = None) -> chromadb.PersistentClient:
    """Return a cached PersistentClient pointing to an absolute path."""
    resolved_path = str(Path(db_path).resolve()) if db_path else str(config.CHROMA_DB_DIR)
    Path(resolved_path).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=resolved_path)


def get_collection(
    name: str | None = None,
    db_path: str | None = None,
) -> Collection:
    """Get or create the target ChromaDB collection."""
    client = get_chroma_client(db_path=db_path)
    collection_name = name or config.CHROMA_COLLECTION
    return client.get_or_create_collection(name=collection_name)


def build_where_filter(document_ids: Sequence[str] | None) -> dict[str, Any] | None:
    """Build a ChromaDB `where` clause for 0, 1, or multiple document IDs."""
    if not document_ids:
        return None
    cleaned = [doc_id for doc_id in dict.fromkeys(document_ids) if doc_id]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"document_id": cleaned[0]}
    return {"document_id": {"$in": cleaned}}


def list_documents(collection: Collection | None = None) -> list[DocumentInfo]:
    """List all indexed documents without loading chunk text or embeddings."""
    col = collection or get_collection()
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    grouped: dict[str, dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        doc_id = meta.get("document_id")
        if not doc_id:
            continue
        entry = grouped.setdefault(
            doc_id,
            {
                "chunk_count": 0,
                "source": meta.get("source", ""),
                "file_type": meta.get("file_type", Path(doc_id).suffix.lstrip(".").lower() or "pdf"),
                "content_hash": meta.get("content_hash", ""),
            },
        )
        entry["chunk_count"] += 1

    return [
        DocumentInfo(
            document_id=doc_id,
            chunk_count=info["chunk_count"],
            source=info["source"],
            file_type=info["file_type"],
            content_hash=info["content_hash"],
        )
        for doc_id, info in sorted(grouped.items())
    ]


def get_document_chunk_ids(
    document_id: str,
    collection: Collection | None = None,
) -> list[str]:
    """Return all ChromaDB chunk IDs belonging to `document_id`."""
    col = collection or get_collection()
    result = col.get(where={"document_id": document_id}, include=[])
    return list(result.get("ids") or [])


def count_chunks(
    document_ids: Sequence[str] | None = None,
    collection: Collection | None = None,
) -> int:
    """Count total chunks, optionally scoped to specific `document_ids`."""
    col = collection or get_collection()
    where = build_where_filter(document_ids)
    if where is None:
        return col.count()
    result = col.get(where=where, include=[])
    return len(result.get("ids") or [])


def find_document_by_hash(
    content_hash: str,
    collection: Collection | None = None,
) -> str | None:
    """Return an existing document_id matching a SHA-256 content hash, if any."""
    if not content_hash:
        return None
    col = collection or get_collection()
    result = col.get(where={"content_hash": content_hash}, include=["metadatas"])
    metadatas = result.get("metadatas") or []
    for meta in metadatas:
        if meta and meta.get("document_id"):
            return str(meta["document_id"])
    return None


def delete_document(
    document_id: str,
    delete_file: bool = True,
    collection: Collection | None = None,
) -> int:
    """Delete all chunks for `document_id` and optionally remove its file in data/."""
    col = collection or get_collection()
    chunk_ids = get_document_chunk_ids(document_id, collection=col)
    if chunk_ids:
        col.delete(ids=chunk_ids)

    if delete_file:
        # Guard against path traversal: only remove files directly inside DATA_DIR.
        safe_name = Path(document_id).name
        candidate = (config.DATA_DIR / safe_name).resolve()
        if candidate.parent == config.DATA_DIR.resolve() and candidate.is_file():
            candidate.unlink()

    return len(chunk_ids)
