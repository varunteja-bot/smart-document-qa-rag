"""Centralized ChromaDB persistent client with owner-scoped ACL helpers."""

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


def build_where_filter(
    document_ids: Sequence[str] | None,
    owner_id: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB `where` clause for document IDs and optional `owner_id`."""
    clauses: list[dict[str, Any]] = []

    if owner_id is not None:
        clauses.append({"owner_id": owner_id})

    if document_ids:
        cleaned = [doc_id for doc_id in dict.fromkeys(document_ids) if doc_id]
        if len(cleaned) == 1:
            clauses.append({"document_id": cleaned[0]})
        elif len(cleaned) > 1:
            clauses.append({"document_id": {"$in": cleaned}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def is_chunk_accessible(
    metadata: dict[str, Any] | None,
    owner_id: str | None,
    include_public: bool = False,
) -> bool:
    """Return True if `metadata` is visible to `owner_id`."""
    if owner_id is None:
        return True
    meta = metadata or {}
    chunk_owner = meta.get("owner_id")
    if chunk_owner == owner_id:
        return True
    if include_public and not chunk_owner:
        return True
    return False


def list_documents(
    collection: Collection | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
) -> list[DocumentInfo]:
    """List indexed documents visible to `owner_id` without loading text/vectors."""
    col = collection or get_collection()
    data = col.get(include=["metadatas"])
    metadatas = data.get("metadatas") or []

    grouped: dict[tuple[str, str | None], dict[str, Any]] = {}
    for meta in metadatas:
        if not meta:
            continue
        doc_id = meta.get("document_id")
        if not doc_id:
            continue
        if not is_chunk_accessible(meta, owner_id=owner_id, include_public=include_public):
            continue

        chunk_owner = meta.get("owner_id")
        key = (str(doc_id), str(chunk_owner) if chunk_owner else None)
        entry = grouped.setdefault(
            key,
            {
                "chunk_count": 0,
                "source": meta.get("source", ""),
                "file_type": meta.get("file_type", Path(doc_id).suffix.lstrip(".").lower() or "pdf"),
                "content_hash": meta.get("content_hash", ""),
                "owner_id": str(chunk_owner) if chunk_owner else None,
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
            owner_id=info["owner_id"],
        )
        for (doc_id, _), info in sorted(grouped.items(), key=lambda kv: kv[0][0])
    ]


def list_documents_paginated(
    collection: Collection | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[DocumentInfo], int]:
    """Return `(page_items, total_count)` for paginated document listings."""
    all_docs = list_documents(
        collection=collection,
        owner_id=owner_id,
        include_public=include_public,
    )
    total = len(all_docs)
    safe_offset = max(0, offset)
    safe_limit = max(1, limit)
    return all_docs[safe_offset : safe_offset + safe_limit], total


def get_document_chunk_ids(
    document_id: str,
    owner_id: str | None = None,
    collection: Collection | None = None,
) -> list[str]:
    """Return all ChromaDB chunk IDs for `document_id` (optionally scoped to `owner_id`)."""
    col = collection or get_collection()
    if owner_id is None:
        result = col.get(where={"document_id": document_id}, include=["metadatas"])
        ids = result.get("ids") or []
        metas = result.get("metadatas") or []
        return [
            str(cid)
            for cid, meta in zip(ids, metas)
            if not (meta or {}).get("owner_id")
        ]
    where = build_where_filter([document_id], owner_id=owner_id)
    result = col.get(where=where, include=[])
    return [str(cid) for cid in (result.get("ids") or [])]


def count_chunks(
    document_ids: Sequence[str] | None = None,
    owner_id: str | None = None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> int:
    """Count chunks accessible to `owner_id` matching optional `document_ids`."""
    col = collection or get_collection()
    if owner_id is None and not document_ids:
        return col.count()
    if owner_id is not None and not include_public:
        where = build_where_filter(document_ids, owner_id=owner_id)
        result = col.get(where=where, include=[])
        return len(result.get("ids") or [])
    if owner_id is None:
        where = build_where_filter(document_ids)
        result = col.get(where=where, include=[])
        return len(result.get("ids") or [])

    # owner_id + include_public=True: filter metadata directly
    where = build_where_filter(document_ids)
    kwargs: dict[str, Any] = {"include": ["metadatas"]}
    if where is not None:
        kwargs["where"] = where
    result = col.get(**kwargs)
    return sum(
        1
        for meta in (result.get("metadatas") or [])
        if is_chunk_accessible(meta, owner_id=owner_id, include_public=True)
    )


def find_document_by_hash(
    content_hash: str,
    owner_id: str | None = None,
    collection: Collection | None = None,
) -> str | None:
    """Return an existing document_id matching `content_hash` within the owner scope."""
    if not content_hash:
        return None
    col = collection or get_collection()
    where: dict[str, Any]
    if owner_id is not None:
        where = {"$and": [{"content_hash": content_hash}, {"owner_id": owner_id}]}
    else:
        where = {"content_hash": content_hash}

    result = col.get(where=where, include=["metadatas"])
    for meta in result.get("metadatas") or []:
        if not meta:
            continue
        if owner_id is None and meta.get("owner_id"):
            continue
        if meta.get("document_id"):
            return str(meta["document_id"])
    return None


def check_document_access(
    document_ids: Sequence[str] | None,
    owner_id: str | None,
    include_public: bool = False,
    collection: Collection | None = None,
) -> None:
    """Raise `PermissionError` if `owner_id` requests a doc owned by someone else."""
    if owner_id is None or not document_ids:
        return

    col = collection or get_collection()
    data = col.get(include=["metadatas"])
    accessible: set[str] = set()
    forbidden: set[str] = set()

    for meta in data.get("metadatas") or []:
        if not meta or not meta.get("document_id"):
            continue
        doc_id = str(meta["document_id"])
        if is_chunk_accessible(meta, owner_id=owner_id, include_public=include_public):
            accessible.add(doc_id)
        else:
            forbidden.add(doc_id)

    for requested in document_ids:
        if requested not in accessible and requested in forbidden:
            raise PermissionError(
                f"Access denied: document '{requested}' belongs to another user or restricted scope."
            )


def delete_document(
    document_id: str,
    owner_id: str | None = None,
    delete_file: bool = True,
    collection: Collection | None = None,
) -> int:
    """Delete chunks for `document_id` (enforcing `owner_id` ownership when set)."""
    col = collection or get_collection()

    if owner_id is not None:
        # Check if document exists only under another owner/public so we return 403.
        all_for_doc = col.get(where={"document_id": document_id}, include=["metadatas"])
        all_ids = all_for_doc.get("ids") or []
        all_metas = all_for_doc.get("metadatas") or []
        if not all_ids:
            return 0
        owned_ids = [
            str(cid)
            for cid, meta in zip(all_ids, all_metas)
            if (meta or {}).get("owner_id") == owner_id
        ]
        if not owned_ids:
            raise PermissionError(
                f"Access denied: you do not own document '{document_id}'."
            )
        col.delete(ids=owned_ids)
        deleted_count = len(owned_ids)
    else:
        all_for_doc = col.get(where={"document_id": document_id}, include=[])
        chunk_ids = list(all_for_doc.get("ids") or [])
        if chunk_ids:
            col.delete(ids=chunk_ids)
        deleted_count = len(chunk_ids)

    if delete_file and deleted_count > 0:
        safe_name = Path(document_id).name
        base_dir = (
            (config.DATA_DIR / Path(owner_id).name).resolve()
            if owner_id is not None
            else config.DATA_DIR.resolve()
        )
        candidate = (base_dir / safe_name).resolve()
        if candidate.parent == base_dir and candidate.is_file():
            candidate.unlink()

    return deleted_count
