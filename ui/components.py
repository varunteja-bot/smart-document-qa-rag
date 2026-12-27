"""Reusable glassmorphism UI components for DOCU AI — Document Intelligence."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Sequence

import streamlit as st

from backend import config
from ui.data_helpers import (
    enrich_document_display,
    extract_display_name,
    filter_documents,
    format_citation_meta_line,
    get_format_meta,
    safe_html,
)

NAV_ITEMS: list[tuple[str, str, str]] = [
    ("chat", "💬", "Chat"),
    ("documents", "📄", "Documents"),
    ("upload", "☁️", "Upload"),
    ("history", "🕒", "History"),
    ("analytics", "📊", "Analytics"),
    ("settings", "⚙️", "Settings"),
]

_DOCU_LOGO_SVG = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect x="4" y="3" width="12" height="16" rx="2.5" stroke="#041525" stroke-width="2" fill="rgba(255,255,255,0.22)"/>
  <path d="M8 8H12M8 11.5H12M8 15H10.5" stroke="#041525" stroke-width="1.8" stroke-linecap="round"/>
  <path d="M15 6H17.5C18.88 6 20 7.12 20 8.5V18.5C20 19.88 18.88 21 17.5 21H9.5" stroke="#041525" stroke-width="1.8" stroke-linecap="round"/>
</svg>
"""


def render_sidebar(active_page: str) -> str:
    """Render left navigation rail and bottom RAG Powered card."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="docu-brand">
                <div class="docu-logo-box">{_DOCU_LOGO_SVG}</div>
                <div>
                    <div class="docu-brand-title">DOCU AI</div>
                    <div class="docu-brand-sub">Document Intelligence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = active_page
        for key, icon, label in NAV_ITEMS:
            is_active = key == active_page
            if st.button(
                f"{icon}  {label}",
                key=f"nav_{key}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                selected = key

        st.markdown(
            """
            <div class="rag-powered-card">
                <div class="rag-powered-title">✨ RAG Powered</div>
                <div class="rag-powered-item"><span class="rag-check">✓</span>Multi-format Upload</div>
                <div class="rag-powered-item"><span class="rag-check">✓</span>Hybrid Retrieval (BM25 + Vector)</div>
                <div class="rag-powered-item"><span class="rag-check">✓</span>Reranking (Cross-Encoder)</div>
                <div class="rag-powered-item"><span class="rag-check">✓</span>Grounded Answers with Sources</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected


def render_auth_screen(
    use_api_mode: bool,
    api_url: str,
    on_login: Callable[[str, str], None],
    on_register: Callable[[str, str, str], None],
    on_connection_change: Callable[[bool, str], None],
) -> None:
    """Render sleek dark glassmorphism sign-in / registration screen."""
    _, center_col, _ = st.columns([1.15, 1.5, 1.15])
    with center_col:
        st.markdown(
            f'<div class="auth-hero">'
            f'<div class="docu-logo-box" style="margin:0 auto;width:54px;height:54px;border-radius:15px;">'
            f'{_DOCU_LOGO_SVG}'
            f'</div>'
            f'<div class="auth-hero-title">DOCU AI</div>'
            f'<div class="auth-hero-sub">Document Intelligence — Sign in to access your private RAG workspace.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

            with tab_login:
                with st.form("auth_login_form", clear_on_submit=False):
                    login_id = st.text_input("Username or email", placeholder="Enter your username or email")
                    login_pw = st.text_input("Password", type="password", placeholder="Enter your password")
                    submitted_login = st.form_submit_button(
                        "Sign In",
                        type="primary",
                        width="stretch",
                    )
                if submitted_login:
                    on_login(login_id, login_pw)

            with tab_register:
                with st.form("auth_register_form", clear_on_submit=False):
                    reg_user = st.text_input("Username", placeholder="3–32 characters (letters, digits, ., _, -)")
                    reg_email = st.text_input("Email", placeholder="you@example.com")
                    reg_pw = st.text_input("Password", type="password", placeholder="Minimum 8 characters")
                    submitted_reg = st.form_submit_button(
                        "Create Account",
                        type="primary",
                        width="stretch",
                    )
                if submitted_reg:
                    on_register(reg_user, reg_email, reg_pw)

            with st.expander("🔌 Backend Connection Settings", expanded=False):
                new_use_api = st.checkbox(
                    "Connect via FastAPI server",
                    value=use_api_mode,
                    key="auth_use_api_toggle",
                )
                new_api_url = st.text_input(
                    "FastAPI URL",
                    value=api_url or "http://127.0.0.1:8000",
                    key="auth_api_url_input",
                    disabled=not new_use_api,
                ).strip()
                if new_use_api != use_api_mode or (new_use_api and new_api_url != api_url):
                    on_connection_change(new_use_api, new_api_url)


def render_header(
    user: dict[str, Any],
    mode_badge: str,
    notifications: Sequence[str],
    on_signout: Callable[[], None],
) -> None:
    """Render personalized top header with notifications and user profile popover."""
    display_name = extract_display_name(user)
    initial = safe_html(display_name[:1].upper() or "U")
    safe_name = safe_html(display_name)
    email = str(user.get("email") or "").strip()

    left_col, notif_col, user_col = st.columns([6.6, 0.7, 1.9], vertical_alignment="center")
    with left_col:
        st.markdown(
            f"""
            <div>
                <h1 class="docu-header-title">👋 Welcome back, {safe_name}</h1>
                <p class="docu-header-sub">Ask questions on your documents and get accurate, source-backed answers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with notif_col:
        notif_label = f"🔔" if not notifications else f"🔔 {len(notifications)}"
        with st.popover(notif_label, width="stretch"):
            st.markdown("**Recent Activity**")
            if notifications:
                for note in list(notifications)[-5:][::-1]:
                    st.caption(f"• {note}")
            else:
                st.caption("No new notifications.")

    with user_col:
        with st.popover(f"👤 {display_name}", width="stretch"):
            st.markdown(
                f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <div class="docu-avatar">{initial}</div>
                    <div>
                        <div style="font-weight:700;color:#f8fbff;">{safe_name}</div>
                        <div style="font-size:0.74rem;color:#9fb0cc;">{safe_html(email)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Mode: **{mode_badge}**")
            st.divider()
            if st.button("🚪 Sign out", key="header_signout_btn", width="stretch"):
                on_signout()


def render_stats_cards(stats: dict[str, str]) -> None:
    """Render the four KPI stat cards using real application data."""
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    cards = [
        (c1, "📄", stats["total_documents"], "Documents", False),
        (c2, "🗂️", stats["indexed_chunks"], "Indexed Chunks", False),
        (c3, "⚡", stats["avg_retrieval"], "Avg. Retrieval", False),
        (c4, "✨", stats["model_label"], "Answer Generation", True),
    ]
    for col, icon, value, label, is_purple in cards:
        card_cls = "kpi-card kpi-card-purple" if is_purple else "kpi-card"
        icon_cls = "kpi-icon kpi-icon-purple" if is_purple else "kpi-icon"
        with col:
            st.markdown(
                f"""
                <div class="{card_cls}" title="{safe_html(stats.get('model_full', label) if is_purple else label)}">
                    <div class="{icon_cls}">{icon}</div>
                    <div style="min-width:0;">
                        <div class="kpi-value">{safe_html(value)}</div>
                        <div class="kpi-label">{safe_html(label)}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_document_panel(
    docs: Sequence[dict[str, Any]],
    total_docs: int,
    current_owner_id: str,
    selected_doc_ids: list[str],
    on_toggle_select: Callable[[str], None],
    on_delete: Callable[[str], None],
    on_view_all: Callable[[], None],
    max_visible: int = 5,
) -> None:
    """Render the left-column 'Your Documents' glass card matching the reference."""
    with st.container(border=True):
        st.markdown(
            f'<div class="panel-heading"><span>Your Documents ({total_docs})</span></div>',
            unsafe_allow_html=True,
        )
        search_query = st.text_input(
            "Search documents",
            placeholder="🔍 Search documents...",
            label_visibility="collapsed",
            key="panel_doc_search",
        )

        enriched = [enrich_document_display(d) for d in docs]
        filtered = filter_documents(enriched, search_query)

        if not filtered:
            if search_query.strip():
                st.caption("No documents match your search.")
            else:
                st.caption("No documents uploaded yet.")
        else:
            for doc in filtered[:max_visible]:
                doc_id = str(doc["document_id"])
                fmt_meta = get_format_meta(doc.get("file_type"))
                is_selected = doc_id in selected_doc_ids
                is_owned = doc.get("owner_id") == current_owner_id

                meta_bits = [fmt_meta["label"]]
                if doc.get("size_label"):
                    meta_bits.append(str(doc["size_label"]))
                if doc.get("date_label"):
                    meta_bits.append(str(doc["date_label"]))
                if not doc.get("size_label") and not doc.get("date_label"):
                    meta_bits.append(f"{doc.get('chunk_count', 0)} chunks")
                meta_line = " • ".join(meta_bits)

                card_cls = "doc-row-card doc-row-card-selected" if is_selected else "doc-row-card"
                row_col, menu_col = st.columns([5.2, 1.0], vertical_alignment="center")
                with row_col:
                    st.markdown(
                        f"""
                        <div class="{card_cls}">
                            <div class="doc-badge" style="color:{fmt_meta['color']};background:{fmt_meta['bg']};border:1px solid {fmt_meta['color']}55;">
                                {safe_html(fmt_meta['label'])}
                            </div>
                            <div style="min-width:0;flex:1;">
                                <div class="doc-title">{safe_html(doc_id)}</div>
                                <div class="doc-meta">{safe_html(meta_line)}</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with menu_col:
                    with st.popover("⋮", width="stretch"):
                        sel_label = "Deselect for Chat" if is_selected else "Select for Chat"
                        if st.button(sel_label, key=f"pnl_sel_{doc_id}", width="stretch"):
                            on_toggle_select(doc_id)
                        scope = "Private" if is_owned else "Shared Demo"
                        st.caption(f"Scope: **{scope}**")
                        st.caption(f"Chunks: **{doc.get('chunk_count', 0)}**")
                        if doc.get("size_label"):
                            st.caption(f"Size: **{doc['size_label']}**")
                        if doc.get("date_label"):
                            st.caption(f"Updated: **{doc['date_label']}**")
                        if is_owned:
                            st.divider()
                            if st.button("🗑️ Delete", key=f"pnl_del_{doc_id}", width="stretch"):
                                on_delete(doc_id)

        st.write("")
        if st.button("View All Documents  →", key="btn_view_all_docs", width="stretch"):
            on_view_all()


def render_upload_section(
    on_upload_files: Callable[[Sequence[Any], bool], None],
    key_prefix: str = "main",
    show_replace_toggle: bool = False,
) -> None:
    """Render the prominent dashed upload card preserving existing validation/limits."""
    allowed_types = [ext.lstrip(".") for ext in config.SUPPORTED_EXTENSIONS]
    formats_label = ", ".join(ext.upper() for ext in allowed_types)

    with st.container(border=True):
        top_left, top_right = st.columns([4.2, 1.8], vertical_alignment="center")
        with top_left:
            st.markdown(
                f"""
                <div class="upload-banner">
                    <div class="upload-cloud-circle">☁️</div>
                    <div>
                        <div class="upload-banner-title">Drag &amp; drop documents here, or click to upload</div>
                        <div class="upload-banner-sub">Supports {safe_html(formats_label)} (Max {config.MAX_UPLOAD_MB} MB per file)</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with top_right:
            trigger_upload = st.button(
                "⬆️ Upload Documents",
                type="primary",
                key=f"{key_prefix}_upload_trigger",
                width="stretch",
            )

        uploaded_files = st.file_uploader(
            "Select documents to upload",
            type=allowed_types,
            accept_multiple_files=True,
            label_visibility="collapsed",
            key=f"{key_prefix}_file_uploader",
        )

        replace_existing = False
        if show_replace_toggle:
            replace_existing = st.checkbox(
                "Replace existing document if filename already exists",
                value=False,
                key=f"{key_prefix}_replace_toggle",
            )

        if trigger_upload:
            if not uploaded_files:
                st.warning("Please drag and drop or browse to select at least one file first.")
            else:
                on_upload_files(uploaded_files, replace_existing)
        elif uploaded_files:
            # Auto-ingest newly selected files so dropping/selecting a file works
            # immediately without requiring a hidden second click.
            state_key = f"{key_prefix}_processed_uploads"
            processed: set[str] = st.session_state.setdefault(state_key, set())
            current_tokens = {
                f"{f.name}:{f.size}:{getattr(f, 'file_id', '')}": f
                for f in uploaded_files
            }
            # Allow re-uploading a file if the user removed it and added it back.
            processed.intersection_update(current_tokens.keys())
            new_files = [
                f for token, f in current_tokens.items() if token not in processed
            ]
            if new_files:
                processed.update(current_tokens.keys())
                on_upload_files(new_files, replace_existing)

        feedback = st.session_state.pop("upload_feedback", None)
        if feedback:
            level, msg = feedback
            if level == "success":
                st.success(f"✅ {msg}")
            elif level == "info":
                st.info(f"ℹ️ {msg}")
            elif level == "warning":
                st.warning(f"⚠️ {msg}")
            elif level == "error":
                st.error(msg)


def render_citation_panel(citations: Sequence[dict[str, Any]], msg_idx: int) -> None:
    """Render expandable real source citations with View Source metadata popovers."""
    if not citations:
        return

    with st.expander(f"Sources ({len(citations)})", expanded=(msg_idx == -1)):
        for c_idx, cit in enumerate(citations):
            doc_id = str(cit.get("document_id") or "Unknown")
            fmt_meta = get_format_meta(cit.get("file_type"))
            meta_line = format_citation_meta_line(cit)

            card_col, btn_col = st.columns([4.6, 1.4], vertical_alignment="center")
            with card_col:
                st.markdown(
                    f"""
                    <div class="source-card">
                        <div class="doc-badge" style="width:32px;height:32px;font-size:0.6rem;color:{fmt_meta['color']};background:{fmt_meta['bg']};border:1px solid {fmt_meta['color']}55;">
                            {safe_html(fmt_meta['label'])}
                        </div>
                        <div style="min-width:0;flex:1;">
                            <div class="source-title">{safe_html(doc_id)}</div>
                            <div class="source-meta">{safe_html(meta_line)}</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with btn_col:
                with st.popover("View Source ↗", width="stretch"):
                    st.markdown(f"**Source {cit.get('source_index', c_idx + 1)} — {doc_id}**")
                    st.caption(f"Format: **{fmt_meta['label']}** · Chunk ID: `{cit.get('chunk_id', '')}`")
                    if cit.get("section"):
                        st.caption(f"Section: {cit['section']}")
                    if cit.get("location"):
                        st.caption(f"Location: {cit['location']}")
                    scores: list[str] = []
                    if cit.get("distance") is not None:
                        scores.append(f"Distance: {cit['distance']:.4f}")
                    if cit.get("bm25_score") is not None:
                        scores.append(f"BM25: {cit['bm25_score']:.4f}")
                    if cit.get("rrf_score") is not None:
                        scores.append(f"RRF: {cit['rrf_score']:.5f}")
                    if cit.get("rerank_score") is not None:
                        scores.append(f"Rerank: {cit['rerank_score']:.4f}")
                    if scores:
                        st.caption(" · ".join(scores))
                    st.divider()
                    st.write(cit.get("text", ""))


def render_chat_panel(
    chat_history: Sequence[dict[str, Any]],
    selected_doc_ids: Sequence[str],
    feedback_map: dict[str, str],
    on_send_message: Callable[[str], None],
    on_feedback: Callable[[str, str], None],
    on_open_upload: Callable[[], None],
) -> None:
    """Render modern glassmorphic chat interface with inline citations and composer."""
    with st.container(border=True):
        if selected_doc_ids:
            scope_text = f"Searching **{len(selected_doc_ids)}** selected document(s)"
        else:
            scope_text = "No documents selected — select documents on the left panel"
        st.caption(scope_text)

        if not chat_history:
            st.markdown(
                """
                <div class="chat-empty-state">
                    <div style="font-size:2rem;margin-bottom:0.4rem;">✦</div>
                    <div class="chat-empty-title">Ask anything about your documents</div>
                    <div style="font-size:0.84rem;">
                        DOCU AI retrieves relevant passages using Hybrid Search (BM25 + Vector),
                        reranks with a Cross-Encoder, and answers with verified citations.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            last_idx = len(chat_history) - 1
            for idx, turn in enumerate(chat_history):
                q_text = str(turn.get("question") or "")
                a_text = str(turn.get("answer") or "")
                ts = str(turn.get("timestamp") or "")
                msg_id = str(turn.get("id") or f"msg_{idx}")
                citations = turn.get("citations") or []

                # User bubble (right-aligned)
                st.markdown(
                    f"""
                    <div class="chat-row-user">
                        <div class="chat-bubble-user">{safe_html(q_text)}</div>
                        <div class="chat-avatar-user">👤</div>
                    </div>
                    <div class="chat-timestamp-right">{safe_html(ts)}</div>
                    """,
                    unsafe_allow_html=True,
                )

                # Assistant card (left-aligned)
                with st.container(border=True):
                    hdr_col, copy_col, up_col, down_col = st.columns(
                        [6.4, 0.7, 0.65, 0.65],
                        vertical_alignment="center",
                    )
                    with hdr_col:
                        st.markdown(
                            """
                            <div class="chat-ai-header">
                                <div class="chat-avatar-ai">✦</div>
                                <div class="chat-ai-name">DOCU AI</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with copy_col:
                        with st.popover("📋", width="stretch"):
                            st.caption("Copy answer:")
                            st.code(a_text, language=None)
                    current_fb = feedback_map.get(msg_id)
                    with up_col:
                        if st.button(
                            "👍",
                            key=f"fb_up_{msg_id}",
                            type="primary" if current_fb == "up" else "secondary",
                            width="stretch",
                            help="Helpful answer",
                        ):
                            on_feedback(msg_id, "up")
                    with down_col:
                        if st.button(
                            "👎",
                            key=f"fb_down_{msg_id}",
                            type="primary" if current_fb == "down" else "secondary",
                            width="stretch",
                            help="Needs improvement",
                        ):
                            on_feedback(msg_id, "down")

                    st.markdown(
                        f'<div class="chat-ai-body">{safe_html(a_text).replace(chr(10), "<br/>")}</div>',
                        unsafe_allow_html=True,
                    )

                    meta_bits: list[str] = []
                    if turn.get("mode_label"):
                        meta_bits.append(str(turn["mode_label"]))
                    if turn.get("retrieval_latency_ms") is not None:
                        meta_bits.append(f"Retrieval: {turn['retrieval_latency_ms']:.0f} ms")
                    if turn.get("llm_latency_ms") is not None:
                        meta_bits.append(f"LLM: {turn['llm_latency_ms']:.0f} ms")
                    if turn.get("total_tokens") is not None:
                        meta_bits.append(f"{turn['total_tokens']} tokens")
                    if turn.get("cached"):
                        meta_bits.append("⚡ Cached")
                    if meta_bits:
                        st.markdown(
                            f'<div class="chat-ai-meta">{" · ".join(safe_html(m) for m in meta_bits)}</div>',
                            unsafe_allow_html=True,
                        )
                    if turn.get("rewritten_query") and turn["rewritten_query"].lower() != q_text.strip().lower():
                        st.caption(f"Rewritten query: *{turn['rewritten_query']}*")

                    if citations:
                        render_citation_panel(citations, msg_idx=-1 if idx == last_idx else idx)

                if ts:
                    st.markdown(
                        f'<div class="chat-timestamp-left">{safe_html(ts)}</div>',
                        unsafe_allow_html=True,
                    )

        # Bottom message composer bar
        # Keep the attachment button outside st.form so "➤" is the ONLY submit button
        # and pressing Enter inside the text input reliably submits the question.
        st.write("")
        att_col, form_col = st.columns([0.55, 7.3], vertical_alignment="center")
        with att_col:
            if st.button("📎", key="chat_attach_btn", width="stretch", help="Upload documents"):
                on_open_upload()
        with form_col:
            with st.form("chat_composer_form", clear_on_submit=True):
                inp_col, send_col = st.columns([6.45, 0.85], vertical_alignment="center")
                with inp_col:
                    prompt_text = st.text_input(
                        "Ask anything about your documents",
                        placeholder="Ask anything about your documents... (Press Enter to send)",
                        label_visibility="collapsed",
                    )
                with send_col:
                    send_clicked = st.form_submit_button(
                        "➤",
                        type="primary",
                        width="stretch",
                        help="Send question",
                    )

        if send_clicked:
            on_send_message(prompt_text)


def current_timestamp_label() -> str:
    """Format local wall-clock time like '4:32 PM'."""
    now = datetime.now()
    hour = now.strftime("%I").lstrip("0") or "12"
    return f"{hour}:{now.strftime('%M %p')}"
