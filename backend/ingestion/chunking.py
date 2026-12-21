"""Section-aware and sentence-overlapping chunking with accurate page tracking.

Fixes bugs found during Phase 1 audit:
- Tracks exact character offsets so multi-page sections cite the chunk's real page.
- Prevents oversized sentences (> chunk_size) from being duplicated as overlap.
- Splits numbered sections only at line starts to avoid false splits mid-sentence.
- Produces a single consistent metadata schema across all ingestion entry points.
"""

from __future__ import annotations

import re
from typing import Sequence

from backend import config
from backend.models import DocumentChunk, ExtractedUnit

# Match numbered headings at the start of text or after a newline (e.g., "1. Overview", "2.1 Methods").
_SECTION_HEADING_RE = re.compile(r"(?:^|\n)(?=\d+(?:\.\d+)*\.\s+[A-Z])")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_NUMBER_PREFIX_RE = re.compile(r"^\d+(?:\.\d+)*\.$")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without stranding heading numbers like '1.'."""
    raw = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    merged: list[str] = []
    idx = 0
    while idx < len(raw):
        token = raw[idx]
        if _NUMBER_PREFIX_RE.fullmatch(token) and idx + 1 < len(raw):
            merged.append(f"{token} {raw[idx + 1]}")
            idx += 2
        else:
            merged.append(token)
            idx += 1
    return merged


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Break a sentence exceeding `max_chars` along word boundaries."""
    words = sentence.split()
    if not words:
        return []
    parts: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        projected = current_len + len(word) + (1 if current else 0)
        if projected <= max_chars or not current:
            current.append(word)
            current_len = projected
        else:
            parts.append(" ".join(current))
            current = [word]
            current_len = len(word)

    if current:
        parts.append(" ".join(current))
    return parts


def _build_full_text_and_page_spans(
    units: Sequence[ExtractedUnit],
) -> tuple[str, list[tuple[int, int, int]]]:
    """Concatenate units while recording `(start, end, page)` spans."""
    parts: list[str] = []
    page_spans: list[tuple[int, int, int]] = []
    cursor = 0

    for unit in units:
        if not unit.text:
            continue
        start = cursor
        end = cursor + len(unit.text)
        parts.append(unit.text)
        page_spans.append((start, end, unit.page))
        cursor = end + 1  # account for joining "\n"

    return "\n".join(parts), page_spans


def _page_for_offset(offset: int, page_spans: list[tuple[int, int, int]]) -> int:
    """Return the page number corresponding to a character offset in full_text."""
    for start, end, page in page_spans:
        if start <= offset <= end:
            return page
    return page_spans[-1][2] if page_spans else 1


def _split_into_sections_with_offsets(full_text: str) -> list[tuple[int, str]]:
    """Return `(start_offset, section_text)` pairs for each detected section."""
    if not full_text.strip():
        return []

    boundaries = [match.start() for match in _SECTION_HEADING_RE.finditer(full_text)]
    if not boundaries:
        return [(0, full_text)]

    # Include any preamble before the first heading.
    if boundaries[0] > 0:
        boundaries.insert(0, 0)

    sections: list[tuple[int, str]] = []
    for idx, start in enumerate(boundaries):
        end = boundaries[idx + 1] if idx + 1 < len(boundaries) else len(full_text)
        raw_slice = full_text[start:end]
        leading_ws = len(raw_slice) - len(raw_slice.lstrip())
        stripped = raw_slice.strip()
        if stripped:
            sections.append((start + leading_ws, stripped))
    return sections


def _clean_section_title(section_text: str, fallback: str = "") -> str:
    """Extract a concise section title from the first non-empty line."""
    first_line = section_text.split("\n", 1)[0].strip()
    title = first_line or fallback or "General"
    return title[:200]


def chunk_units(
    units: Sequence[ExtractedUnit],
    document_id: str,
    source: str,
    content_hash: str = "",
    chunk_size: int | None = None,
    overlap_sentences: int | None = None,
) -> list[DocumentChunk]:
    """Chunk extracted document units into ChromaDB-ready `DocumentChunk` objects."""
    if not units:
        return []

    max_chars = chunk_size if chunk_size is not None else config.CHUNK_SIZE
    overlap_n = (
        overlap_sentences
        if overlap_sentences is not None
        else config.CHUNK_OVERLAP_SENTENCES
    )
    file_type = units[0].file_type

    full_text, page_spans = _build_full_text_and_page_spans(units)
    sections = _split_into_sections_with_offsets(full_text)

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    def _append_chunk(text: str, section_title: str, char_offset: int) -> None:
        nonlocal chunk_index
        cleaned = text.strip()
        if not cleaned:
            return
        chunk_id = f"{document_id}_{chunk_index}"
        page_num = _page_for_offset(char_offset, page_spans)
        metadata = {
            "document_id": document_id,
            "source": source,
            "section": section_title,
            "page": int(page_num),
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "file_type": file_type,
        }
        if content_hash:
            metadata["content_hash"] = content_hash
        chunks.append(DocumentChunk(chunk_id=chunk_id, text=cleaned, metadata=metadata))
        chunk_index += 1

    for section_offset, section_text in sections:
        section_title = _clean_section_title(section_text)

        if len(section_text) <= max_chars:
            _append_chunk(section_text, section_title, section_offset)
            continue

        # Split into sentences and safely break any single oversized sentence.
        raw_sentences = _split_sentences(section_text)
        sentences: list[str] = []
        for s in raw_sentences:
            if len(s) > max_chars:
                sentences.extend(_split_long_sentence(s, max_chars))
            else:
                sentences.append(s)

        current_sentences: list[tuple[int, str]] = []  # (offset, text)
        current_len = 0
        search_cursor = 0

        for sentence in sentences:
            # Find sentence offset inside section_text for accurate page lookup.
            local_pos = section_text.find(sentence, search_cursor)
            if local_pos == -1:
                local_pos = search_cursor
            else:
                search_cursor = local_pos + len(sentence)
            abs_offset = section_offset + local_pos

            projected = current_len + len(sentence) + (1 if current_sentences else 0)
            if projected <= max_chars or not current_sentences:
                current_sentences.append((abs_offset, sentence))
                current_len = projected
            else:
                first_offset = current_sentences[0][0]
                _append_chunk(
                    " ".join(s for _, s in current_sentences),
                    section_title,
                    first_offset,
                )

                # Carry overlap only when it stays well below chunk_size.
                overlap: list[tuple[int, str]] = []
                if overlap_n > 0:
                    candidate = current_sentences[-overlap_n:]
                    overlap_len = sum(len(s) for _, s in candidate) + max(
                        0, len(candidate) - 1
                    )
                    if overlap_len < max_chars // 2:
                        overlap = candidate

                current_sentences = overlap + [(abs_offset, sentence)]
                current_len = sum(len(s) for _, s in current_sentences) + max(
                    0, len(current_sentences) - 1
                )

        if current_sentences:
            _append_chunk(
                " ".join(s for _, s in current_sentences),
                section_title,
                current_sentences[0][0],
            )

    return chunks
