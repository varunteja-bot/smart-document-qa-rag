"""Unit tests for pure DOCU AI frontend data-formatting and stats helpers."""

from __future__ import annotations

from ui.data_helpers import (
    compute_dashboard_stats,
    extract_display_name,
    filter_documents,
    format_chat_history_for_api,
    format_citation_meta_line,
    format_file_size,
    format_model_label,
    get_format_meta,
    safe_html,
)


def test_format_file_size_and_format_meta():
    assert format_file_size(None) == ""
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2 KB"
    assert format_file_size(2 * 1024 * 1024) == "2.0 MB"

    assert get_format_meta("pptx")["label"] == "PPTX"
    assert get_format_meta(".PDF")["label"] == "PDF"
    assert get_format_meta("unknown")["label"] == "UNKNOWN"[:5]


def test_dashboard_stats_use_real_values_and_fallbacks():
    empty_stats = compute_dashboard_stats([], total_docs=None, retrieval_latencies_ms=[], model_id="")
    assert empty_stats["total_documents"] == "—"
    assert empty_stats["indexed_chunks"] == "—"
    assert empty_stats["avg_retrieval"] == "—"
    assert empty_stats["model_label"] == "—"

    docs = [{"chunk_count": 13}, {"chunk_count": 69}]
    real_stats = compute_dashboard_stats(
        docs,
        total_docs=2,
        retrieval_latencies_ms=[120.0, 280.0],
        model_id="gemini-3.5-flash-lite",
    )
    assert real_stats["total_documents"] == "2"
    assert real_stats["indexed_chunks"] == "82"
    assert real_stats["avg_retrieval"] == "200 ms"
    assert real_stats["model_label"] == "Gemini"

    slow_stats = compute_dashboard_stats(
        docs, total_docs=2, retrieval_latencies_ms=[1200.0], model_id="custom/my-llm"
    )
    assert slow_stats["avg_retrieval"] == "1.20 s"
    assert slow_stats["model_label"] == "my-llm"


def test_filter_documents_and_safe_html():
    docs = [
        {"document_id": "Cloud_Notes.pptx", "file_type": "pptx"},
        {"document_id": "ML_Guide.pdf", "file_type": "pdf"},
    ]
    assert len(filter_documents(docs, "cloud")) == 1
    assert len(filter_documents(docs, "PDF")) == 1
    assert len(filter_documents(docs, "")) == 2
    assert safe_html("<script>alert('x')</script>") == "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;"


def test_display_name_citations_and_history_contract():
    assert extract_display_name({"username": "VarunTeja"}) == "VarunTeja"
    assert extract_display_name({"email": "alice@example.com"}) == "alice"
    assert extract_display_name(None) == "User"
    assert format_model_label("gemini-3.5-flash-lite") == "Gemini"

    cit_line = format_citation_meta_line(
        {"file_type": "pptx", "location": "Slide 22", "section": "Service Models (IaaS, PaaS, SaaS)"}
    )
    assert "Slide 22" in cit_line
    assert "Service Models" in cit_line

    api_hist = format_chat_history_for_api(
        [{"id": "1", "question": "Q1", "answer": "A1", "timestamp": "4:32 PM", "citations": []}]
    )
    assert api_hist == [{"question": "Q1", "answer": "A1"}]


def test_api_client_me_and_cookie_reader():
    from types import SimpleNamespace
    from unittest.mock import patch

    from backend.api_client import RAGApiClient
    from ui.auth_persistence import read_persisted_token

    client = RAGApiClient("http://testserver", access_token="tok_123")
    fake_resp = SimpleNamespace(
        status_code=200,
        json=lambda: {"user_id": "usr_1", "username": "alice", "email": "a@example.com", "created_at": "2026-01-01"},
    )
    with patch("backend.api_client.httpx.get", return_value=fake_resp) as mock_get:
        profile = client.me()
        assert profile["username"] == "alice"
        assert mock_get.call_args.kwargs["headers"] == {"Authorization": "Bearer tok_123"}

    # Outside a live Streamlit browser context, read_persisted_token returns None safely
    assert read_persisted_token() is None
