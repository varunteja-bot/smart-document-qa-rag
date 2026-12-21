"""Gemini LLM client wrapper with error handling, retries, and safety checks."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

from google import genai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backend import config
from backend.generation.prompts import REFUSAL_MESSAGE, build_grounded_answer_prompt


class LLMServiceError(RuntimeError):
    """Raised when the LLM backend fails or is misconfigured."""


def _is_transient_error(exc: Exception) -> bool:
    """Heuristic check for transient network/rate-limit errors worth retrying."""
    message = str(exc).lower()
    return any(
        token in message
        for token in ("timeout", "temporar", "rate limit", "429", "503", "500", "unavailable")
    )


@lru_cache(maxsize=1)
def get_gemini_client() -> genai.Client:
    """Lazily initialize and cache the Google GenAI client."""
    api_key = config.get_gemini_api_key()
    if not api_key:
        raise LLMServiceError(
            "GEMINI_API_KEY is not set. Add it to your .env file before asking questions."
        )
    return genai.Client(api_key=api_key)


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    retry=retry_if_exception_type(ConnectionError),
)
def _call_model(client: genai.Client, model_name: str, prompt: str) -> str:
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
    except Exception as exc:
        if _is_transient_error(exc):
            raise ConnectionError(f"Transient Gemini API error: {exc}") from exc
        raise LLMServiceError(f"Gemini API request failed: {exc}") from exc

    text = getattr(response, "text", None)
    if not text or not text.strip():
        return ""
    return text.strip()


def generate_text(prompt: str, model: str | None = None) -> str:
    """Send a prompt to Gemini and return trimmed text (empty string if blocked)."""
    client = get_gemini_client()
    model_name = model or config.GEMINI_MODEL
    return _call_model(client, model_name, prompt)


def generate_answer(
    question: str,
    context: str,
    chat_history: Sequence[dict[str, str]] | None = None,
    max_turns: int | None = None,
    model: str | None = None,
) -> str:
    """Generate a grounded answer from retrieved document context."""
    cleaned_question = (question or "").strip()
    cleaned_context = (context or "").strip()
    if not cleaned_question or not cleaned_context:
        return REFUSAL_MESSAGE

    # Enforce context length cap to avoid exceeding model budgets.
    if len(cleaned_context) > config.MAX_CONTEXT_CHARS:
        cleaned_context = cleaned_context[: config.MAX_CONTEXT_CHARS]

    turns = max_turns if max_turns is not None else config.MAX_CHAT_HISTORY_TURNS
    prompt = build_grounded_answer_prompt(
        question=cleaned_question,
        context=cleaned_context,
        chat_history=chat_history,
        max_turns=turns,
    )
    answer = generate_text(prompt, model=model)
    return answer if answer else REFUSAL_MESSAGE
