"""Conversation-aware query rewriting with empty-history fast path."""

from __future__ import annotations

from typing import Sequence

from backend import config
from backend.generation.llm import LLMServiceError, generate_text
from backend.generation.prompts import build_rewrite_prompt


def rewrite_query(
    question: str,
    chat_history: Sequence[dict[str, str]] | None = None,
    max_turns: int | None = None,
    model: str | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone search query.

    Skips the LLM call when `chat_history` is empty so the first question incurs
    no extra latency, cost, or unwanted distortion.
    """
    cleaned = (question or "").strip()
    if not cleaned or not chat_history:
        return cleaned

    turns = max_turns if max_turns is not None else config.MAX_CHAT_HISTORY_TURNS
    prompt = build_rewrite_prompt(
        question=cleaned,
        chat_history=chat_history,
        max_turns=turns,
    )
    try:
        rewritten = generate_text(prompt, model=model)
    except (LLMServiceError, ConnectionError):
        # Gracefully fall back to the original question rather than crashing search.
        return cleaned

    return rewritten.strip().strip('"').strip("'") or cleaned
