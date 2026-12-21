"""Lazy-loaded singleton wrapper for the SentenceTransformer embedding model.

Loading the model once per process avoids slow startup and redundant RAM usage
across modules that previously each called SentenceTransformer(...) on import.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

from backend import config


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Return the cached SentenceTransformer model instance."""
    resolved_name = model_name or config.EMBEDDING_MODEL
    return SentenceTransformer(resolved_name)


def embed_texts(texts: Sequence[str], batch_size: int = 32) -> list[list[float]]:
    """Encode multiple texts into embedding vectors in batches."""
    if not texts:
        return []
    model = get_embedding_model()
    vectors = model.encode(list(texts), batch_size=batch_size, show_progress_bar=False)
    return vectors.tolist()


def embed_query(query: str) -> list[float]:
    """Encode a single search query into an embedding vector."""
    model = get_embedding_model()
    vector = model.encode(query, show_progress_bar=False)
    return vector.tolist()
