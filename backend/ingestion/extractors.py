"""Multi-format document text extractors and file safety helpers.

Supports:
- PDF  (.pdf)  — page-by-page extraction via PyPDF
- DOCX (.docx) — paragraphs, headings, and tables in reading order via python-docx
- TXT  (.txt)  — encoding-safe plain text extraction split into logical sections
- CSV  (.csv)  — header-preserving row groups via pandas
- XLSX (.xlsx) — multi-sheet header-preserving row groups via pandas + openpyxl
- PPTX (.pptx) — slide titles, shapes, tables, and speaker notes via python-pptx

Every extractor returns `list[ExtractedUnit]` so downstream chunking, embedding,
and retrieval stay format-agnostic while preserving rich structural metadata.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd
from pypdf import PdfReader

from backend import config
from backend.models import ExtractedUnit

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")
_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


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


def _read_text_with_fallback(file_path: Path) -> str:
    raw = file_path.read_bytes()
    for enc in _TEXT_ENCODINGS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _format_table_rows(rows: list[list[str]]) -> str:
    """Format table rows cleanly as pipe-delimited text."""
    lines: list[str] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", cell).strip() for cell in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _dataframe_to_units(
    df: pd.DataFrame,
    file_type: str,
    sheet_name: str | None = None,
    page_number: int = 1,
    rows_per_unit: int | None = None,
) -> list[ExtractedUnit]:
    """Convert a DataFrame into self-contained row-group `ExtractedUnit` objects.

    Repeating column headers in every unit keeps each chunk meaningful when
    embedded and retrieved independently from the vector database.
    """
    if df is None or df.empty:
        return []

    cleaned_df = df.dropna(how="all").dropna(axis=1, how="all")
    if cleaned_df.empty:
        return []

    group_size = max(1, rows_per_unit or config.TABULAR_ROWS_PER_CHUNK)
    columns = [str(col).strip() for col in cleaned_df.columns]
    header_line = " | ".join(columns)

    units: list[ExtractedUnit] = []
    total_rows = len(cleaned_df)
    for start in range(0, total_rows, group_size):
        end = min(start + group_size, total_rows)
        subset = cleaned_df.iloc[start:end]

        row_lines: list[str] = []
        for _, row in subset.iterrows():
            values = ["" if pd.isna(v) else str(v).strip() for v in row.tolist()]
            if any(values):
                row_lines.append(" | ".join(values))

        if not row_lines:
            continue

        row_range = f"Rows {start + 1}-{end}"
        if sheet_name:
            section = f"Sheet: {sheet_name} ({row_range})"
            prefix = f"Sheet: {sheet_name}\nColumns: {header_line}"
            extra: dict[str, Any] = {
                "sheet": sheet_name,
                "row_start": start + 1,
                "row_end": end,
            }
        else:
            section = row_range
            prefix = f"Columns: {header_line}"
            extra = {
                "row_start": start + 1,
                "row_end": end,
            }

        text = f"{prefix}\n" + "\n".join(row_lines)
        units.append(
            ExtractedUnit(
                text=text,
                page=page_number,
                section=section,
                file_type=file_type,
                extra_metadata=extra,
            )
        )

    return units


def extract_pdf(file_path: Path) -> list[ExtractedUnit]:
    """Extract text page-by-page from a PDF file."""
    try:
        reader = PdfReader(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read PDF '{file_path.name}': {exc}") from exc

    units: list[ExtractedUnit] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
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


def extract_docx(file_path: Path) -> list[ExtractedUnit]:
    """Extract headings, paragraphs, and tables from a DOCX file in reading order."""
    try:
        from docx import Document
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required for .docx files. Install it via pip."
        ) from exc

    try:
        doc = Document(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read DOCX '{file_path.name}': {exc}") from exc

    units: list[ExtractedUnit] = []
    current_heading = "Document Content"
    buffer: list[str] = []
    section_index = 1

    def _flush() -> None:
        nonlocal section_index
        combined = "\n".join(buffer).strip()
        if combined:
            units.append(
                ExtractedUnit(
                    text=combined,
                    page=1,
                    section=current_heading[:200],
                    file_type="docx",
                    extra_metadata={"section_index": section_index},
                )
            )
            section_index += 1
        buffer.clear()

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            paragraph = Paragraph(child, doc)
            text = (paragraph.text or "").strip()
            if not text:
                continue
            style_name = (paragraph.style.name if paragraph.style else "") or ""
            if style_name.lower().startswith("heading"):
                _flush()
                current_heading = text
                buffer.append(text)
            else:
                buffer.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            formatted = _format_table_rows(rows)
            if formatted:
                buffer.append(formatted)

    _flush()
    return units


def extract_txt(file_path: Path) -> list[ExtractedUnit]:
    """Extract plain text while preserving blank-line section breaks."""
    try:
        content = _read_text_with_fallback(file_path)
    except Exception as exc:
        raise ValueError(f"Could not read TXT '{file_path.name}': {exc}") from exc

    text = content.strip()
    if not text:
        return []

    return [
        ExtractedUnit(
            text=text,
            page=1,
            section="Text Content",
            file_type="txt",
        )
    ]


def extract_csv(file_path: Path) -> list[ExtractedUnit]:
    """Extract CSV rows in header-repeating groups."""
    last_error: Exception | None = None
    df: pd.DataFrame | None = None

    for enc in _TEXT_ENCODINGS:
        try:
            df = pd.read_csv(str(file_path), encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            return []
        except Exception as exc:
            raise ValueError(f"Could not read CSV '{file_path.name}': {exc}") from exc

    if df is None:
        raise ValueError(f"Could not decode CSV '{file_path.name}': {last_error}")

    return _dataframe_to_units(df, file_type="csv", sheet_name=None, page_number=1)


def extract_xlsx(file_path: Path) -> list[ExtractedUnit]:
    """Extract all sheets from an Excel workbook preserving sheet metadata."""
    try:
        sheets = pd.read_excel(str(file_path), sheet_name=None, engine="openpyxl")
    except Exception as exc:
        raise ValueError(f"Could not read XLSX '{file_path.name}': {exc}") from exc

    units: list[ExtractedUnit] = []
    for sheet_idx, (sheet_name, df) in enumerate(sheets.items(), start=1):
        sheet_units = _dataframe_to_units(
            df,
            file_type="xlsx",
            sheet_name=str(sheet_name),
            page_number=sheet_idx,
        )
        units.extend(sheet_units)
    return units


def extract_pptx(file_path: Path) -> list[ExtractedUnit]:
    """Extract slide titles, text boxes, tables, and speaker notes from a PPTX file."""
    try:
        from pptx import Presentation
    except ImportError as exc:
        raise RuntimeError(
            "python-pptx is required for .pptx files. Install it via pip."
        ) from exc

    try:
        presentation = Presentation(str(file_path))
    except Exception as exc:
        raise ValueError(f"Could not read PPTX '{file_path.name}': {exc}") from exc

    units: list[ExtractedUnit] = []
    for slide_number, slide in enumerate(presentation.slides, start=1):
        parts: list[str] = []
        slide_title = ""

        if slide.shapes.title and slide.shapes.title.has_text_frame:
            slide_title = slide.shapes.title.text_frame.text.strip()

        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if shape.has_table:
                rows = [[cell.text for cell in row.cells] for row in shape.table.rows]
                formatted = _format_table_rows(rows)
                if formatted:
                    parts.append(formatted)

        # Include speaker notes when present.
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"[Speaker Notes]\n{notes}")

        combined = "\n".join(parts).strip()
        if not combined:
            continue

        section = slide_title or f"Slide {slide_number}"
        units.append(
            ExtractedUnit(
                text=combined,
                page=slide_number,
                section=section[:200],
                file_type="pptx",
                extra_metadata={"slide": slide_number},
            )
        )
    return units


_EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_txt,
    ".csv": extract_csv,
    ".xlsx": extract_xlsx,
    ".pptx": extract_pptx,
}


def extract_document(file_path: Path) -> list[ExtractedUnit]:
    """Dispatch extraction based on file extension."""
    suffix = file_path.suffix.lower()
    extractor = _EXTRACTORS.get(suffix)
    if extractor is None:
        allowed = ", ".join(config.SUPPORTED_EXTENSIONS)
        raise ValueError(
            f"Unsupported file format '{suffix or 'unknown'}'. Allowed: {allowed}"
        )
    return extractor(file_path)
