"""Gemini LLM client wrapper with retries, latency tracking, and token accounting."""

from __future__ import annotations

import time
from functools import lru_cache
from typing import Any, Sequence

from google import genai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backend import config
from backend.generation.prompts import REFUSAL_MESSAGE, build_grounded_answer_prompt
from backend.models import LLMResponse


class LLMServiceError(RuntimeError):
    """Raised when the LLM backend fails or is misconfigured."""


def _is_transient_error(exc: Exception) -> bool:
    """Heuristic check for transient network/rate-limit errors worth retrying."""
    message = str(exc).lower()
    return any(
        token in message
        for token in (
            "timeout",
            "temporar",
            "rate limit",
            "429",
            "503",
            "500",
            "unavailable",
            "connection",
        )
    )


def _extract_usage(response: Any) -> tuple[int | None, int | None, int | None]:
    """Safely extract prompt, candidate, and total token counts from Gemini metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None, None, None
    prompt_tokens = getattr(usage, "prompt_token_count", None)
    completion_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    return prompt_tokens, completion_tokens, total_tokens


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
def _call_model_raw(client: genai.Client, model_name: str, prompt: str) -> Any:
    try:
        return client.models.generate_content(
            model=model_name,
            contents=prompt,
        )
    except Exception as exc:
        if _is_transient_error(exc):
            raise ConnectionError(f"Transient Gemini API error: {exc}") from exc
        raise LLMServiceError(f"Gemini API request failed: {exc}") from exc


def generate_text_with_usage(prompt: str, model: str | None = None) -> LLMResponse:
    """Send a prompt to Gemini and return text, latency, and token metadata."""
    client = get_gemini_client()
    model_name = model or config.GEMINI_MODEL
    start = time.perf_counter()
    response = _call_model_raw(client, model_name, prompt)
    latency_ms = (time.perf_counter() - start) * 1000.0

    raw_text = getattr(response, "text", None)
    cleaned = raw_text.strip() if raw_text and raw_text.strip() else ""
    prompt_tok, completion_tok, total_tok = _extract_usage(response)

    return LLMResponse(
        text=cleaned,
        model=model_name,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tok,
        completion_tokens=completion_tok,
        total_tokens=total_tok,
        refused=(not cleaned),
    )


def generate_text(prompt: str, model: str | None = None) -> str:
    """Send a prompt to Gemini and return trimmed text (empty string if blocked)."""
    return generate_text_with_usage(prompt, model=model).text


def generate_answer_result(
    question: str,
    context: str,
    chat_history: Sequence[dict[str, str]] | None = None,
    max_turns: int | None = None,
    model: str | None = None,
) -> LLMResponse:
    """Generate a grounded answer with structured latency and token usage."""
    model_name = model or config.GEMINI_MODEL
    cleaned_question = (question or "").strip()
    cleaned_context = (context or "").strip()

    if not cleaned_question or not cleaned_context:
        return LLMResponse(
            text=REFUSAL_MESSAGE,
            model=model_name,
            latency_ms=0.0,
            refused=True,
        )

    if len(cleaned_context) > config.MAX_CONTEXT_CHARS:
        cleaned_context = cleaned_context[: config.MAX_CONTEXT_CHARS]

    turns = max_turns if max_turns is not None else config.MAX_CHAT_HISTORY_TURNS
    prompt = build_grounded_answer_prompt(
        question=cleaned_question,
        context=cleaned_context,
        chat_history=chat_history,
        max_turns=turns,
    )
    result = generate_text_with_usage(prompt, model=model_name)

    if not result.text:
        return LLMResponse(
            text=REFUSAL_MESSAGE,
            model=result.model,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            total_tokens=result.total_tokens,
            refused=True,
        )

    is_refusal = REFUSAL_MESSAGE.lower() in result.text.lower()
    return LLMResponse(
        text=result.text,
        model=result.model,
        latency_ms=result.latency_ms,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        total_tokens=result.total_tokens,
        refused=is_refusal,
    )


def generate_answer(
    question: str,
    context: str,
    chat_history: Sequence[dict[str, str]] | None = None,
    max_turns: int | None = None,
    model: str | None = None,
) -> str:
    """Backward-compatible wrapper returning only the grounded answer string."""
    return generate_answer_result(
        question=question,
        context=context,
        chat_history=chat_history,
        max_turns=max_turns,
        model=model,
    ).text
