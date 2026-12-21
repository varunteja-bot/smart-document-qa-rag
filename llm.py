"""Backward-compatible wrapper around `backend.generation`.

Preserves `rewrite_query`, `generate_answer`, and lazy access to `client`
(used by existing scripts such as `test_multi_query.py`).
"""

from __future__ import annotations

from backend.generation.llm import LLMServiceError, generate_answer, get_gemini_client
from backend.generation.query_rewriting import rewrite_query


def __getattr__(name: str):
    """Lazily expose `client` without initializing Gemini at import time."""
    if name == "client":
        return get_gemini_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["LLMServiceError", "client", "generate_answer", "rewrite_query"]
