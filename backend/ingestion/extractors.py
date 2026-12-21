"""Document text extractors and file safety helpers.

Phase 2 implements PDF extraction using a common `ExtractedUnit` format so
Phase 3 can plug in DOCX, TXT, CSV, XLSX, and PPTX without rewriting chunking.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from pypdf import PdfReader

from backend.models import ExtractedUnit

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")


def sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    base = Path(filename).name.strip()
    if not base or base in {".", ".."}:
        raise ValueError("Invalid filename.")
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(". ")
    if not cleaned:
        raise ValueError("Filename contains no valid characters.")
    return cleaned


def compute_file_hash(file_path: Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def compute_bytes_hash(data: bytes) -> str:
    """Compute the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def extract_pdf(file_path: Path) -> list[ExtractedUnit]:
    """Extract text page-by-page from a PDF file."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{file_path.name}': {exc}") from exc

    units: list[ExtractedUnit] = []
    for page_number, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = raw_text.strip()
        if not text:
            continue
        units.append(
            ExtractedUnit(
                text=text,
                page=page_number,
                section="",
                file_type="pdf",
            )
        )
    return units


def extract_document(file_path: Path) -> list[ExtractedUnit]:
    """Dispatch extraction based on file extension."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(file_path)
    raise ValueError(
        f"Unsupported file format '{suffix or 'unknown'}'. "
        "Currently supported: .pdf (additional formats added in Phase 3)."
    )
