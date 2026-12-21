"""Section-aware and sentence-overlapping chunking for all supported formats.

- PDFs (and unstructured multi-page text) use character-offset tracking so
  sections spanning multiple pages attribute each chunk to its real page.
- Structured formats (DOCX headings, PPTX slides, XLSX sheets, CSV row groups)
  are chunked within their own unit boundaries so `sheet`, `slide`, `row_start`,
  `row_end`, and heading metadata are always preserved accurately.
- Fixes oversized-sentence duplication and stray heading-number chunks (`1.`).
"""

from __future__ import annotations

import re
from typing import Any, Sequence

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


def _sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure every metadata value matches ChromaDB's allowed scalar types."""
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[key] = value
        else:
            cleaned[key] = str(value)
    return cleaned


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


def _chunk_text_block(
    text: str,
    max_chars: int,
    overlap_n: int,
) -> list[tuple[int, str]]:
    """Split a single text block into `(local_offset, chunk_text)` pairs."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [(0, stripped)]

    raw_sentences = _split_sentences(stripped)
    sentences: list[str] = []
    for s in raw_sentences:
        if len(s) > max_chars:
            sentences.extend(_split_long_sentence(s, max_chars))
        else:
            sentences.append(s)

    results: list[tuple[int, str]] = []
    current_sentences: list[tuple[int, str]] = []
    current_len = 0
    search_cursor = 0

    for sentence in sentences:
        local_pos = stripped.find(sentence, search_cursor)
        if local_pos == -1:
            local_pos = search_cursor
        else:
            search_cursor = local_pos + len(sentence)

        projected = current_len + len(sentence) + (1 if current_sentences else 0)
        if projected <= max_chars or not current_sentences:
            current_sentences.append((local_pos, sentence))
            current_len = projected
        else:
            results.append(
                (current_sentences[0][0], " ".join(s for _, s in current_sentences))
            )

            overlap: list[tuple[int, str]] = []
            if overlap_n > 0:
                candidate = current_sentences[-overlap_n:]
                overlap_len = sum(len(s) for _, s in candidate) + max(
                    0, len(candidate) - 1
                )
                if overlap_len < max_chars // 2:
                    overlap = candidate

            current_sentences = overlap + [(local_pos, sentence)]
            current_len = sum(len(s) for _, s in current_sentences) + max(
                0, len(current_sentences) - 1
            )

    if current_sentences:
        results.append(
            (current_sentences[0][0], " ".join(s for _, s in current_sentences))
        )

    return results


def _chunk_tabular_unit(
    text: str,
    max_chars: int,
) -> list[str]:
    """Chunk tabular row-group text on newline boundaries while repeating headers."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(text) <= max_chars or len(lines) <= 2:
        return [text.strip()] if text.strip() else []

    # Preserve "Sheet: ..." / "Columns: ..." header lines at the top of each split chunk.
    header_lines: list[str] = []
    body_lines: list[str] = []
    for line in lines:
        if not body_lines and (line.startswith("Sheet:") or line.startswith("Columns:")):
            header_lines.append(line)
        else:
            body_lines.append(line)

    header_block = "\n".join(header_lines)
    chunks: list[str] = []
    current: list[str] = []
    current_len = len(header_block)

    for line in body_lines:
        projected = current_len + len(line) + 1
        if projected <= max_chars or not current:
            current.append(line)
            current_len = projected
        else:
            block = f"{header_block}\n" + "\n".join(current) if header_block else "\n".join(current)
            chunks.append(block.strip())
            current = [line]
            current_len = len(header_block) + len(line) + 1

    if current:
        block = f"{header_block}\n" + "\n".join(current) if header_block else "\n".join(current)
        chunks.append(block.strip())

    return chunks


def chunk_units(
    units: Sequence[ExtractedUnit],
    document_id: str,
    source: str,
    content_hash: str = "",
    chunk_size: int | None = None,
    overlap_sentences: int | None = None,
    owner_id: str | None = None,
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

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    def _append_chunk(
        text: str,
        section_title: str,
        page_num: int,
        unit_file_type: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        nonlocal chunk_index
        cleaned = text.strip()
        if not cleaned:
            return
        # Namespace chunk_id by owner_id when present so users never collide on filenames.
        chunk_id = (
            f"{owner_id}__{document_id}_{chunk_index}"
            if owner_id
            else f"{document_id}_{chunk_index}"
        )
        metadata: dict[str, Any] = {
            "document_id": document_id,
            "source": source,
            "section": section_title[:200] if section_title else "General",
            "page": int(page_num),
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "file_type": unit_file_type,
        }
        if owner_id:
            metadata["owner_id"] = owner_id
        if content_hash:
            metadata["content_hash"] = content_hash
        if extra:
            metadata.update(extra)
        chunks.append(
            DocumentChunk(
                chunk_id=chunk_id,
                text=cleaned,
                metadata=_sanitize_metadata(metadata),
            )
        )
        chunk_index += 1

    # Structured units (DOCX, PPTX, XLSX, CSV) stay strictly inside unit boundaries.
    if file_type in {"docx", "pptx", "xlsx", "csv"}:
        for unit in units:
            if not unit.text or not unit.text.strip():
                continue
            if unit.file_type in {"csv", "xlsx"}:
                parts = _chunk_tabular_unit(unit.text, max_chars)
                for part in parts:
                    _append_chunk(
                        part,
                        unit.section or "Table",
                        unit.page,
                        unit.file_type,
                        unit.extra_metadata,
                    )
            else:
                for _, part in _chunk_text_block(unit.text, max_chars, overlap_n):
                    _append_chunk(
                        part,
                        unit.section or _clean_section_title(part),
                        unit.page,
                        unit.file_type,
                        unit.extra_metadata,
                    )
        return chunks

    # PDF and TXT use offset-tracked section-aware splitting across pages.
    full_text, page_spans = _build_full_text_and_page_spans(units)
    sections = _split_into_sections_with_offsets(full_text)
    for section_offset, section_text in sections:
        section_title = _clean_section_title(section_text)
        for local_offset, part in _chunk_text_block(section_text, max_chars, overlap_n):
            page_num = _page_for_offset(section_offset + local_offset, page_spans)
            _append_chunk(part, section_title, page_num, file_type)

    return chunks


def fixed_size_chunk_units(
    units: Sequence[ExtractedUnit],
    document_id: str,
    source: str,
    content_hash: str = "",
    chunk_size: int | None = None,
    overlap_chars: int = 50,
) -> list[DocumentChunk]:
    """Fixed character-window chunking baseline for evaluation comparisons."""
    if not units:
        return []
    max_chars = max(50, chunk_size if chunk_size is not None else config.CHUNK_SIZE)
    step = max(1, max_chars - max(0, min(overlap_chars, max_chars // 2)))
    file_type = units[0].file_type
    full_text, page_spans = _build_full_text_and_page_spans(units)

    chunks: list[DocumentChunk] = []
    chunk_index = 0
    for start in range(0, len(full_text), step):
        piece = full_text[start : start + max_chars].strip()
        if not piece:
            continue
        chunk_id = f"{document_id}_{chunk_index}"
        meta: dict[str, Any] = {
            "document_id": document_id,
            "source": source,
            "section": "Fixed Window",
            "page": int(_page_for_offset(start, page_spans)),
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "file_type": file_type,
        }
        if content_hash:
            meta["content_hash"] = content_hash
        chunks.append(
            DocumentChunk(chunk_id=chunk_id, text=piece, metadata=_sanitize_metadata(meta))
        )
        chunk_index += 1
        if start + max_chars >= len(full_text):
            break
    return chunks


def sentence_aware_chunk_units(
    units: Sequence[ExtractedUnit],
    document_id: str,
    source: str,
    content_hash: str = "",
    chunk_size: int | None = None,
    overlap_sentences: int | None = None,
) -> list[DocumentChunk]:
    """Sentence-aware overlapping chunking (without section splitting) for evaluation."""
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

    chunks: list[DocumentChunk] = []
    for chunk_index, (offset, part) in enumerate(
        _chunk_text_block(full_text, max_chars, overlap_n)
    ):
        chunk_id = f"{document_id}_{chunk_index}"
        meta: dict[str, Any] = {
            "document_id": document_id,
            "source": source,
            "section": "Sentence Block",
            "page": int(_page_for_offset(offset, page_spans)),
            "chunk_id": chunk_id,
            "chunk_index": chunk_index,
            "file_type": file_type,
        }
        if content_hash:
            meta["content_hash"] = content_hash
        chunks.append(
            DocumentChunk(chunk_id=chunk_id, text=part, metadata=_sanitize_metadata(meta))
        )
    return chunks
