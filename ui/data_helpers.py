"""Pure data-formatting and dashboard metric helpers for the DOCU AI UI.

Kept free of Streamlit imports so logic can be unit-tested independently.
Never fabricates sample statistics: unavailable values always return sensible
fallbacks such as None or "—".
"""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from backend import config

_FORMAT_STYLES: dict[str, dict[str, str]] = {
    "pptx": {"label": "PPTX", "color": "#f97316", "bg": "rgba(249, 115, 22, 0.18)"},
    "ppt": {"label": "PPT", "color": "#f97316", "bg": "rgba(249, 115, 22, 0.18)"},
    "pdf": {"label": "PDF", "color": "#ef4444", "bg": "rgba(239, 68, 68, 0.18)"},
    "docx": {"label": "DOCX", "color": "#3b82f6", "bg": "rgba(59, 130, 246, 0.18)"},
    "doc": {"label": "DOC", "color": "#3b82f6", "bg": "rgba(59, 130, 246, 0.18)"},
    "xlsx": {"label": "XLSX", "color": "#10b981", "bg": "rgba(16, 185, 129, 0.18)"},
    "xls": {"label": "XLS", "color": "#10b981", "bg": "rgba(16, 185, 129, 0.18)"},
    "csv": {"label": "CSV", "color": "#14b8a6", "bg": "rgba(20, 184, 166, 0.18)"},
    "txt": {"label": "TXT", "color": "#94a3b8", "bg": "rgba(148, 163, 184, 0.18)"},
}


def safe_html(text: Any) -> str:
    """HTML-escape untrusted values before interpolating into styled markup."""
    return html.escape(str(text if text is not None else ""), quote=True)


def get_format_meta(file_type: str | None) -> dict[str, str]:
    """Return display label, foreground color, and tinted background for a file type."""
    key = (file_type or "").strip().lower().lstrip(".")
    if key in _FORMAT_STYLES:
        return _FORMAT_STYLES[key]
    return {
        "label": (key.upper() or "FILE")[:5],
        "color": "#38bdf8",
        "bg": "rgba(56, 189, 248, 0.16)",
    }


def format_file_size(num_bytes: int | None) -> str:
    """Format byte size as KB/MB, or empty string when unavailable."""
    if num_bytes is None or num_bytes < 0:
        return ""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _resolve_local_file(doc: dict[str, Any]) -> Path | None:
    """Safely resolve a document's local file path inside DATA_DIR if present."""
    raw_source = doc.get("source")
    if raw_source:
        candidate = Path(str(raw_source))
        if not candidate.is_absolute():
            candidate = (config.BASE_DIR / candidate).resolve()
        else:
            candidate = candidate.resolve()
        try:
            candidate.relative_to(config.DATA_DIR.resolve())
            if candidate.is_file():
                return candidate
        except ValueError:
            pass

    doc_id = Path(str(doc.get("document_id", ""))).name
    if not doc_id:
        return None
    owner_id = doc.get("owner_id")
    if owner_id:
        owner_candidate = (config.DATA_DIR / Path(str(owner_id)).name / doc_id).resolve()
        try:
            owner_candidate.relative_to(config.DATA_DIR.resolve())
            if owner_candidate.is_file():
                return owner_candidate
        except ValueError:
            pass

    direct_candidate = (config.DATA_DIR / doc_id).resolve()
    try:
        direct_candidate.relative_to(config.DATA_DIR.resolve())
        if direct_candidate.is_file():
            return direct_candidate
    except ValueError:
        pass
    return None


def enrich_document_display(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach local file size & upload date when actually available on disk."""
    local_path = _resolve_local_file(doc)
    size_str = ""
    date_str = ""
    size_bytes: int | None = None
    if local_path is not None:
        try:
            stat = local_path.stat()
            size_bytes = stat.st_size
            size_str = format_file_size(stat.st_size)
            date_str = datetime.fromtimestamp(stat.st_mtime).strftime("%d-%b-%Y")
        except OSError:
            pass

    file_type = (
        str(doc.get("file_type") or "").strip().lower()
        or Path(str(doc.get("document_id", ""))).suffix.lstrip(".").lower()
        or "pdf"
    )
    return {
        **doc,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "size_label": size_str,
        "date_label": date_str,
    }


def filter_documents(docs: Sequence[dict[str, Any]], search_query: str) -> list[dict[str, Any]]:
    """Case-insensitive filter over document_id and file_type."""
    query = (search_query or "").strip().lower()
    if not query:
        return list(docs)
    return [
        doc
        for doc in docs
        if query in str(doc.get("document_id", "")).lower()
        or query in str(doc.get("file_type", "")).lower()
    ]


def extract_display_name(user: dict[str, Any] | None) -> str:
    """Return a clean display name derived from the authenticated user record."""
    if not user:
        return "User"
    raw = str(user.get("username") or user.get("email") or "User").strip()
    if "@" in raw:
        raw = raw.split("@", 1)[0]
    return raw or "User"


def format_model_label(model_id: str | None) -> str:
    """Shorten a model identifier for the KPI card while keeping it truthful."""
    raw = (model_id or "").strip()
    if not raw:
        return "—"
    lower = raw.lower()
    if "gemini" in lower:
        return "Gemini"
    return raw.split("/")[-1][:18]


def compute_dashboard_stats(
    docs: Sequence[dict[str, Any]],
    total_docs: int | None,
    retrieval_latencies_ms: Sequence[float],
    model_id: str | None,
) -> dict[str, str]:
    """Compute real KPI card values with '—' fallbacks when unavailable."""
    doc_count_val = str(total_docs) if total_docs is not None else "—"
    chunk_sum = sum(int(d.get("chunk_count", 0)) for d in docs)
    chunk_count_val = str(chunk_sum) if docs or total_docs == 0 else "—"

    valid_latencies = [float(x) for x in retrieval_latencies_ms if x is not None and x >= 0]
    if valid_latencies:
        avg_ms = sum(valid_latencies) / len(valid_latencies)
        if avg_ms >= 1000:
            avg_retrieval_val = f"{avg_ms / 1000:.2f} s"
        else:
            avg_retrieval_val = f"{avg_ms:.0f} ms"
    else:
        avg_retrieval_val = "—"

    return {
        "total_documents": doc_count_val,
        "indexed_chunks": chunk_count_val,
        "avg_retrieval": avg_retrieval_val,
        "model_label": format_model_label(model_id),
        "model_full": (model_id or "").strip() or "Configured LLM",
    }


def format_citation_meta_line(citation: dict[str, Any]) -> str:
    """Build a metadata summary line containing only fields that actually exist."""
    parts: list[str] = []
    file_type = str(citation.get("file_type") or "").strip().lower()
    location = str(citation.get("location") or "").strip()
    page = citation.get("page")
    section = str(citation.get("section") or "").strip()

    if location:
        parts.append(location)
    elif file_type == "pdf" and page is not None:
        parts.append(f"Page {page}")

    if section and section.lower() != "general" and section not in location:
        short_section = section if len(section) <= 58 else section[:55].rstrip() + "…"
        parts.append(f"Section: {short_section}")

    return "  |  ".join(parts) if parts else "Indexed chunk"


def format_chat_history_for_api(chat_history: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Convert enriched UI chat turns into the strict `{question, answer}` API contract."""
    formatted: list[dict[str, str]] = []
    for turn in chat_history:
        q = str(turn.get("question") or "").strip()
        a = str(turn.get("answer") or "").strip()
        if q and a:
            formatted.append({"question": q, "answer": a})
    return formatted
