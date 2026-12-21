"""Context deduplication, relevance filtering, source tagging, and budget control."""

from __future__ import annotations

import re
from typing import Sequence

from backend import config
from backend.models import RetrievedChunk

_WHITESPACE_RE = re.compile(r"\s+")
_CONTEXT_TAG_RE = re.compile(r"</?document_context>", re.IGNORECASE)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize XML delimiter tags inside untrusted document text."""
    if not text:
        return ""
    return _CONTEXT_TAG_RE.sub("[filtered-tag]", text)


def format_source_location(metadata: dict) -> str:
    """Format a concise human-readable location label from chunk metadata."""
    if not metadata:
        return "Page 1"
    file_type = str(metadata.get("file_type", "pdf")).upper()
    if "slide" in metadata:
        return f"Slide {metadata['slide']}"
    if "sheet" in metadata:
        row_start = metadata.get("row_start")
        row_end = metadata.get("row_end")
        if row_start is not None:
            return f"Sheet: {metadata['sheet']}, Rows {row_start}-{row_end or '?'}"
        return f"Sheet: {metadata['sheet']}"
    if file_type == "CSV" and "row_start" in metadata:
        return f"Rows {metadata['row_start']}-{metadata.get('row_end', '?')}"
    if file_type == "DOCX":
        return f"Section: {metadata.get('section', 'Document')}"
    return f"Page {metadata.get('page', '?')}"


def deduplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Remove duplicate chunks by `chunk_id` and normalized text content."""
    unique: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    seen_texts: set[str] = set()

    for item in chunks:
        if item.chunk_id in seen_ids:
            continue
        norm_text = _WHITESPACE_RE.sub(" ", (item.text or "").strip().lower())
        if not norm_text or norm_text in seen_texts:
            continue
        seen_ids.add(item.chunk_id)
        seen_texts.add(norm_text)
        unique.append(item)

    return unique


def filter_by_relevance(
    chunks: Sequence[RetrievedChunk],
    min_rerank_score: float | None = None,
    max_distance: float | None = None,
) -> list[RetrievedChunk]:
    """Filter out weak candidates based on optional reranker and distance bounds.

    Note: BM25-only chunks may have `distance=None`; they are kept unless a
    `min_rerank_score` is set and their `rerank_score` falls below it.
    """
    filtered: list[RetrievedChunk] = []
    for item in chunks:
        if max_distance is not None and item.distance is not None:
            if item.distance > max_distance:
                continue
        if min_rerank_score is not None and item.rerank_score is not None:
            if item.rerank_score < min_rerank_score:
                continue
        filtered.append(item)
    return filtered


def build_context(
    chunks: Sequence[RetrievedChunk],
    max_chars: int | None = None,
    include_source_tags: bool = True,
) -> tuple[str, list[RetrievedChunk]]:
    """Deduplicate chunks and build a length-bounded, source-tagged context block.

    Stops on whole-chunk boundaries so chunks are not truncated mid-sentence
    (unless the very first chunk alone exceeds `max_chars`).
    Returns `(context_string, included_chunks)` so UI citations match LLM input.
    """
    budget = max_chars if max_chars is not None else config.MAX_CONTEXT_CHARS
    deduped = deduplicate_chunks(chunks)
    if not deduped or budget <= 0:
        return "", []

    blocks: list[str] = []
    included: list[RetrievedChunk] = []
    used_chars = 0

    for item in deduped:
        safe_text = sanitize_untrusted_text((item.text or "").strip())
        if not safe_text:
            continue

        if include_source_tags:
            idx = len(included) + 1
            doc_id = item.metadata.get("document_id", "Unknown")
            location = format_source_location(item.metadata)
            section = str(item.metadata.get("section", "")).strip()
            section_part = f" | {section}" if section and section not in location else ""
            header = f"[Source {idx} | {doc_id} | {location}{section_part}]"
            block = f"{header}\n{safe_text}"
        else:
            block = safe_text

        separator_len = 2 if blocks else 0
        if used_chars + separator_len + len(block) <= budget:
            blocks.append(block)
            included.append(item)
            used_chars += separator_len + len(block)
        elif not blocks:
            # Ensure at least one chunk fits if a single chunk exceeds budget.
            blocks.append(block[:budget].rstrip())
            included.append(item)
            break
        else:
            break

    return "\n\n".join(blocks), included
