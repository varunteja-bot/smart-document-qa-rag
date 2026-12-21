"""Retrieval and reranking layer.

Kept intentionally lightweight so importing pure helpers (e.g., `keyword_search`
or `reciprocal_rank_fusion`) does not eagerly import PyTorch, Transformers, or
the Gemini SDK. Import from the specific submodule directly.
"""
