"""FastAPI dependency providers (overridable in tests)."""

from __future__ import annotations

from chromadb.api.models.Collection import Collection

from backend.database.chroma_client import get_collection


def get_active_collection() -> Collection:
    """Provide the active ChromaDB collection for request handlers."""
    return get_collection()
