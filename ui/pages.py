"""Navigation page views for DOCU AI — preserving every existing RAG feature."""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Sequence

import pandas as pd
import streamlit as st

from backend import config
from backend.retrieval.pipeline import RETRIEVAL_MODES
from ui.components import (
    render_chat_panel,
    render_document_panel,
    render_stats_cards,
    render_upload_section,
)
from ui.data_helpers import (
    enrich_document_display,
    filter_documents,
    get_format_meta,
    safe_html,
)

DOCS_PAGE_SIZE = 10


def render_chat_workspace(
    stats: dict[str, str],
    docs: Sequence[dict[str, Any]],
    total_docs: int,
    current_owner_id: str,
    selected_doc_ids: list[str],
    chat_history: Sequence[dict[str, Any]],
    feedback_map: dict[str, str],
    on_toggle_select: Callable[[str], None],
    on_delete_doc: Callable[[str], None],
    on_view_all_docs: Callable[[], None],
    on_upload_files: Callable[[Sequence[Any], bool], None],
    on_send_message: Callable[[str], None],
    on_feedback: Callable[[str, str], None],
    on_open_upload: Callable[[], None],
) -> None:
    """Main dashboard matching the reference screenshot layout."""
    render_stats_cards(stats)
    st.write("")

    left_col, right_col = st.columns([2.25, 4.35], gap="medium")
    with left_col:
        render_document_panel(
            docs=docs,
            total_docs=total_docs,
            current_owner_id=current_owner_id,
            selected_doc_ids=selected_doc_ids,
            on_toggle_select=on_toggle_select,
            on_delete=on_delete_doc,
            on_view_all=on_view_all_docs,
            max_visible=5,
        )

    with right_col:
        render_upload_section(
            on_upload_files=on_upload_files,
            key_prefix="dash",
            show_replace_toggle=False,
        )
        render_chat_panel(
            chat_history=chat_history,
            selected_doc_ids=selected_doc_ids,
            feedback_map=feedback_map,
            on_send_message=on_send_message,
            on_feedback=on_feedback,
            on_open_upload=on_open_upload,
        )


def render_documents_page(
    docs: Sequence[dict[str, Any]],
    total_docs: int,
    current_page: int,
    current_owner_id: str,
    selected_doc_ids: list[str],
    on_page_change: Callable[[int], None],
    on_toggle_select: Callable[[str], None],
    on_select_all_visible: Callable[[list[str]], None],
    on_delete_doc: Callable[[str], None],
    on_go_upload: Callable[[], None],
) -> None:
    """Full paginated document management library."""
    hdr_col, btn_col = st.columns([4.5, 1.5], vertical_alignment="center")
    with hdr_col:
        st.subheader(f"All Accessible Documents ({total_docs})")
    with btn_col:
        if st.button("⬆️ Upload New", type="primary", use_container_width=True):
            on_go_upload()

    with st.container(border=True):
        f_col1, f_col2, f_col3 = st.columns([3.0, 1.5, 1.5], vertical_alignment="center")
        with f_col1:
            search = st.text_input(
                "Filter documents",
                placeholder="🔍 Search by filename or format...",
                label_visibility="collapsed",
                key="docs_page_search",
            )
        with f_col2:
            fmt_options = ["All"] + [e.lstrip(".").upper() for e in config.SUPPORTED_EXTENSIONS]
            fmt_filter = st.selectbox(
                "Format filter",
                options=fmt_options,
                label_visibility="collapsed",
                key="docs_page_fmt",
            )
        with f_col3:
            if st.button("Select All on Page", use_container_width=True):
                on_select_all_visible([str(d["document_id"]) for d in docs])

        enriched = [enrich_document_display(d) for d in docs]
        filtered = filter_documents(enriched, search)
        if fmt_filter != "All":
            filtered = [d for d in filtered if str(d.get("file_type", "")).upper() == fmt_filter]

        if not filtered:
            st.info("No documents match the current filters.")
        else:
            for doc in filtered:
                doc_id = str(doc["document_id"])
                fmt_meta = get_format_meta(doc.get("file_type"))
                is_owned = doc.get("owner_id") == current_owner_id
                is_selected = doc_id in selected_doc_ids
                scope_label = "🔒 Private" if is_owned else "🌐 Shared Demo"
                details = [
                    fmt_meta["label"],
                    f"{doc.get('chunk_count', 0)} chunks",
                    scope_label,
                ]
                if doc.get("size_label"):
                    details.append(str(doc["size_label"]))
                if doc.get("date_label"):
                    details.append(str(doc["date_label"]))

                c_info, c_sel, c_del = st.columns([4.6, 1.3, 1.0], vertical_alignment="center")
                with c_info:
                    card_cls = "doc-row-card doc-row-card-selected" if is_selected else "doc-row-card"
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <div class="doc-badge" style="color:{fmt_meta['color']};background:{fmt_meta['bg']};border:1px solid {fmt_meta['color']}55;">
                                {safe_html(fmt_meta['label'])}
                            </div>
                            <div style="min-width:0;flex:1;">
                                <div class="doc-title">{safe_html(doc_id)}</div>
                                <div class="doc-meta">{safe_html(' • '.join(details))}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_sel:
                    label = "Selected ✓" if is_selected else "Select"
                    if st.button(
                        label,
                        key=f"docs_sel_{doc_id}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                    ):
                        on_toggle_select(doc_id)
                with c_del:
                    if is_owned:
                        if st.button("🗑️ Delete", key=f"docs_del_{doc_id}", use_container_width=True):
                            on_delete_doc(doc_id)

        total_pages = max(1, math.ceil(total_docs / DOCS_PAGE_SIZE))
        if total_pages > 1:
            st.divider()
            p1, p2, p3 = st.columns([1, 2, 1], vertical_alignment="center")
            with p1:
                if st.button("⬅️ Prev", disabled=(current_page <= 1), key="docs_prev_btn"):
                    on_page_change(current_page - 1)
            with p2:
                st.caption(f"Page {current_page} of {total_pages} ({total_docs} total documents)")
            with p3:
                if st.button("Next ➡️", disabled=(current_page >= total_pages), key="docs_next_btn"):
                    on_page_change(current_page + 1)


def render_upload_page(
    on_upload_files: Callable[[Sequence[Any], bool], None],
) -> None:
    """Dedicated multi-format upload center."""
    st.subheader("Upload & Index Documents")
    render_upload_section(
        on_upload_files=on_upload_files,
        key_prefix="upload_page",
        show_replace_toggle=True,
    )

    st.write("")
    st.markdown("#### Supported Formats & Metadata Extracted")
    format_details = [
        ("PDF", "Page-by-page text extraction with accurate page & section tracking"),
        ("DOCX", "Paragraphs, headings, and tables preserved in reading order"),
        ("TXT", "Encoding-safe plain text extraction (UTF-8 / CP1252 / Latin-1)"),
        ("CSV", "Header-repeating row groups with row range metadata"),
        ("XLSX", "Multi-sheet Excel extraction preserving sheet names & row ranges"),
        ("PPTX", "Slide titles, text boxes, tables, and speaker notes"),
    ]
    cols = st.columns(3)
    for idx, (fmt, desc) in enumerate(format_details):
        meta = get_format_meta(fmt)
        with cols[idx % 3]:
            st.markdown(
                f"""
                <div class="doc-row-card" style="margin-bottom:0.7rem;align-items:flex-start;">
                    <div class="doc-badge" style="color:{meta['color']};background:{meta['bg']};border:1px solid {meta['color']}55;">
                        {safe_html(fmt)}
                    </div>
                    <div>
                        <div class="doc-title">{safe_html(fmt)} Files</div>
                        <div class="doc-meta">{safe_html(desc)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_history_page(
    chat_history: Sequence[dict[str, Any]],
    feedback_map: dict[str, str],
    on_clear_history: Callable[[], None],
) -> None:
    """Searchable conversation history page."""
    hdr_col, btn_col = st.columns([4.5, 1.5], vertical_alignment="center")
    with hdr_col:
        st.subheader(f"Conversation History ({len(chat_history)})")
    with btn_col:
        if chat_history and st.button("🗑️ Clear History", use_container_width=True):
            on_clear_history()

    if not chat_history:
        st.info("No conversations yet in this session. Ask a question on the Chat page.")
        return

    search = st.text_input(
        "Search conversation history",
        placeholder="🔍 Search questions or answers...",
        label_visibility="collapsed",
        key="history_search",
    ).strip().lower()

    matches = [
        t
        for t in chat_history
        if not search
        or search in str(t.get("question", "")).lower()
        or search in str(t.get("answer", "")).lower()
    ]
    if not matches:
        st.caption("No matching conversations found.")
        return

    for idx, turn in enumerate(reversed(matches), start=1):
        msg_id = str(turn.get("id") or "")
        fb = feedback_map.get(msg_id)
        fb_tag = " · 👍" if fb == "up" else (" · 👎" if fb == "down" else "")
        ts = f" · {turn['timestamp']}" if turn.get("timestamp") else ""
        with st.container(border=True):
            st.caption(f"Turn #{len(matches) - idx + 1}{ts}{fb_tag}")
            st.markdown(f"**You:** {turn.get('question', '')}")
            st.markdown(f"**DOCU AI:** {turn.get('answer', '')}")
            citations = turn.get("citations") or []
            if citations:
                names = ", ".join(dict.fromkeys(str(c.get("document_id", "")) for c in citations))
                st.caption(f"Sources ({len(citations)}): {names}")


def render_analytics_page(
    stats: dict[str, str],
    chat_history: Sequence[dict[str, Any]],
    feedback_map: dict[str, str],
) -> None:
    """Real session telemetry + measured evaluation report (no hardcoded mocks)."""
    st.subheader("Analytics & Evaluation")
    render_stats_cards(stats)
    st.write("")

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with st.container(border=True):
            st.markdown("#### Session Telemetry")
            latencies = [t.get("retrieval_latency_ms") for t in chat_history if t.get("retrieval_latency_ms") is not None]
            llm_latencies = [t.get("llm_latency_ms") for t in chat_history if t.get("llm_latency_ms") is not None]
            tokens = [t.get("total_tokens") for t in chat_history if t.get("total_tokens") is not None]
            up_votes = sum(1 for v in feedback_map.values() if v == "up")
            down_votes = sum(1 for v in feedback_map.values() if v == "down")

            st.write(f"**Questions Asked (this session):** {len(chat_history)}")
            st.write(
                f"**Avg. Retrieval Latency:** "
                f"{f'{sum(latencies)/len(latencies):.1f} ms' if latencies else '—'}"
            )
            st.write(
                f"**Avg. LLM Latency:** "
                f"{f'{sum(llm_latencies)/len(llm_latencies):.1f} ms' if llm_latencies else '—'}"
            )
            st.write(
                f"**Total Tokens Tracked:** {sum(tokens) if tokens else '—'}"
            )
            st.write(f"**Feedback:** 👍 {up_votes}  |  👎 {down_votes}")

    with col_right:
        with st.container(border=True):
            st.markdown("#### System Configuration")
            st.write(f"**Embedding Model:** `{config.EMBEDDING_MODEL}`")
            st.write(f"**Reranker Model:** `{config.RERANKER_MODEL}`")
            st.write(f"**Generation Model:** `{config.GEMINI_MODEL}`")
            st.write(f"**Max Upload Size:** `{config.MAX_UPLOAD_MB} MB`")
            st.write(f"**RRF Constant (k):** `{config.RRF_K}`")

    results_json = config.BASE_DIR / "evaluation" / "evaluation_results.json"
    if results_json.is_file():
        st.write("")
        with st.container(border=True):
            st.markdown("#### Measured RAG Benchmark Report")
            try:
                data = json.loads(results_json.read_text(encoding="utf-8"))
                st.caption(
                    f"Dataset: `{data.get('dataset', 'golden_dataset.json')}` "
                    f"({data.get('answerable_count', 0)} answerable, "
                    f"{data.get('unanswerable_count', 0)} unanswerable) · "
                    f"Mode: `{data.get('evaluation_mode', 'unknown')}`"
                )
                rows = data.get("retrieval_results") or []
                if rows:
                    df = pd.DataFrame(
                        [
                            {
                                "Pipeline": r["pipeline"],
                                "Hit@1": f"{r['hit_at_1']*100:.1f}%",
                                "Hit@3": f"{r['hit_at_3']*100:.1f}%",
                                "P@3": round(r["precision_at_3"], 3),
                                "R@3": round(r["recall_at_3"], 3),
                                "MRR": round(r["mrr"], 3),
                                "Latency (ms)": round(r["mean_latency_ms"], 1),
                            }
                            for r in rows
                        ]
                    )
                    st.dataframe(df, use_container_width=True, hide_index=True)

                chunk_rows = data.get("chunking_comparison") or []
                if chunk_rows:
                    st.markdown("**Chunking Strategy Comparison**")
                    st.dataframe(pd.DataFrame(chunk_rows), use_container_width=True, hide_index=True)
            except Exception as exc:
                st.warning(f"Could not parse evaluation report: {exc}")


def render_settings_page(
    user: dict[str, Any],
    settings: dict[str, Any],
    on_update_settings: Callable[[dict[str, Any]], None],
    on_signout: Callable[[], None],
) -> None:
    """Centralized settings page preserving all backend, auth, and retrieval controls."""
    st.subheader("Workspace Settings")

    with st.container(border=True):
        st.markdown("#### 🔌 Backend Connection")
        use_api = st.checkbox(
            "Connect via FastAPI server",
            value=bool(settings["use_api"]),
            help="Start FastAPI with: uvicorn backend.api.main:app --reload",
        )
        api_url = st.text_input(
            "FastAPI Server URL",
            value=str(settings["api_url"] or "http://127.0.0.1:8000"),
            disabled=not use_api,
        ).strip()

    with st.container(border=True):
        st.markdown("#### ⚙️ Retrieval & Generation Settings")
        ui_modes = ["hybrid_rrf", "vector", "bm25", "multi_query", "query_expansion"]
        current_mode = settings["selected_mode"] if settings["selected_mode"] in ui_modes else "hybrid_rrf"
        selected_mode = st.selectbox(
            "Retrieval strategy",
            options=ui_modes,
            index=ui_modes.index(current_mode),
            format_func=lambda key: RETRIEVAL_MODES[key],
        )
        use_reranker = st.checkbox(
            "Enable Cross-Encoder reranking",
            value=bool(settings["use_reranker"]),
            help="Re-scores top candidates using cross-encoder/ms-marco-MiniLM-L-6-v2.",
        )
        col1, col2 = st.columns(2)
        with col1:
            final_k = st.slider(
                "Final source chunks",
                min_value=1,
                max_value=5,
                value=int(settings["final_k"]),
            )
        with col2:
            distance_threshold = st.slider(
                "Vector distance threshold",
                min_value=0.5,
                max_value=2.0,
                value=float(settings["distance_threshold"]),
                step=0.05,
            )
        enable_rerank_filter = st.checkbox(
            "Filter weak reranked chunks",
            value=bool(settings["enable_rerank_filter"]),
        )
        min_rerank_score = settings["min_rerank_score"]
        if enable_rerank_filter and use_reranker:
            min_rerank_score = st.slider(
                "Min Cross-Encoder score",
                min_value=-10.0,
                max_value=5.0,
                value=float(min_rerank_score if min_rerank_score is not None else -5.0),
                step=0.5,
            )
        else:
            min_rerank_score = None

        include_public = st.checkbox(
            "Include shared demo documents",
            value=bool(settings["include_public"]),
            help="Show pre-loaded public demo PDFs alongside your private uploads.",
        )

    new_values = {
        "use_api": use_api,
        "api_url": api_url,
        "selected_mode": selected_mode,
        "use_reranker": use_reranker,
        "final_k": final_k,
        "distance_threshold": distance_threshold,
        "enable_rerank_filter": enable_rerank_filter,
        "min_rerank_score": min_rerank_score,
        "include_public": include_public,
    }
    if new_values != settings:
        on_update_settings(new_values)

    with st.container(border=True):
        st.markdown("#### 🔐 Account")
        st.write(f"**Username:** {user.get('username', '')}")
        st.write(f"**Email:** {user.get('email', '')}")
        st.write(f"**User ID:** `{user.get('user_id', '')}`")
        if st.button("🚪 Sign out", key="settings_signout_btn"):
            on_signout()
