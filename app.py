"""DOCU AI — Document Intelligence (Streamlit Frontend).

Redesigned dark glassmorphism interface built over the existing RAG backend.
Preserves all existing features: registration/login, per-user document ACL,
multi-format upload/ingestion, Hybrid RRF + Cross-Encoder reranking, grounded
Gemini answers with inline citations, conversation history, evaluation analytics,
and both Direct Backend & FastAPI Server modes.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict
from typing import Any, Sequence

import streamlit as st

from backend import config
from backend.api_client import APIClientError, RAGApiClient
from backend.database.embeddings import get_embedding_model
from backend.generation.llm import LLMServiceError
from backend.retrieval.pipeline import RETRIEVAL_MODES
from backend.retrieval.reranking import get_reranker_model
from backend.security.auth import (
    AuthError,
    InvalidCredentialsError,
    UserStore,
    create_access_token,
    verify_access_token,
)
from backend.services.rag_service import (
    answer_question,
    list_stored_documents_paginated,
    remove_document,
    upload_document_bytes,
)
from ui.auth_persistence import read_persisted_token, render_cookie_sync
from ui.components import (
    current_timestamp_label,
    render_auth_screen,
    render_header,
    render_sidebar,
)
from ui.data_helpers import compute_dashboard_stats, format_chat_history_for_api
from ui.pages import (
    DOCS_PAGE_SIZE,
    render_analytics_page,
    render_chat_workspace,
    render_documents_page,
    render_history_page,
    render_settings_page,
    render_upload_page,
)
from ui.styles import inject_theme

# ==================================================
# 1. PAGE CONFIG & THEME
# ==================================================

st.set_page_config(
    page_title="DOCU AI — Document Intelligence",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()


# ==================================================
# 2. SESSION STATE & MODEL CACHING
# ==================================================

_DEFAULT_STATE: dict[str, Any] = {
    "chat_history": [],
    "deleted_documents": set(),
    "auth_user": None,
    "auth_token": None,
    "pending_cookie_op": None,
    "just_signed_out": False,
    "doc_page": 1,
    "active_page": "chat",
    "selected_doc_ids": None,  # None => auto-select accessible documents initially
    "message_feedback": {},
    "notifications": [],
    "use_api": bool(config.API_BASE_URL),
    "api_url": config.API_BASE_URL or "http://127.0.0.1:8000",
    "include_public": True,
    "selected_mode": "hybrid_rrf",
    "use_reranker": True,
    "final_k": config.DEFAULT_FINAL_K,
    "distance_threshold": float(config.DISTANCE_THRESHOLD),
    "enable_rerank_filter": False,
    "min_rerank_score": -5.0,
}

for key, default in _DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = default


@st.cache_resource
def _warm_embedding_model():
    return get_embedding_model()


@st.cache_resource
def _warm_reranker_model():
    return get_reranker_model()


@st.cache_resource
def _get_user_store():
    return UserStore()


def _notify(message: str) -> None:
    st.session_state.notifications.append(message)
    st.session_state.notifications = st.session_state.notifications[-15:]


def _build_api_client() -> RAGApiClient | None:
    if not st.session_state.use_api:
        return None
    return RAGApiClient(
        st.session_state.api_url or "http://127.0.0.1:8000",
        access_token=st.session_state.auth_token,
    )


def _sign_out() -> None:
    st.session_state.auth_user = None
    st.session_state.auth_token = None
    st.session_state.pending_cookie_op = ("clear", "")
    st.session_state.just_signed_out = True
    st.session_state.chat_history = []
    st.session_state.message_feedback = {}
    st.session_state.doc_page = 1
    st.session_state.selected_doc_ids = None
    st.session_state.active_page = "chat"
    st.rerun()


# Apply any queued browser cookie update (set on login / clear on sign out).
if st.session_state.pending_cookie_op is not None:
    render_cookie_sync(
        st.session_state.pending_cookie_op,
        max_age_seconds=config.AUTH_TOKEN_TTL_SECONDS,
    )
    st.session_state.pending_cookie_op = None


# ==================================================
# 3. AUTHENTICATION GATE & COOKIE RESTORE
# ==================================================

api_client = _build_api_client()

if st.session_state.auth_user is None and not st.session_state.just_signed_out:
    persisted_token = read_persisted_token()
    if persisted_token:
        try:
            if api_client is not None:
                profile = RAGApiClient(
                    st.session_state.api_url or "http://127.0.0.1:8000",
                    access_token=persisted_token,
                ).me()
                st.session_state.auth_token = persisted_token
                st.session_state.auth_user = profile
                api_client = _build_api_client()
            else:
                claims = verify_access_token(persisted_token)
                rec = _get_user_store().get_user_by_id(claims["user_id"])
                if rec is not None:
                    st.session_state.auth_token = persisted_token
                    st.session_state.auth_user = asdict(rec)
                else:
                    st.session_state.pending_cookie_op = ("clear", "")
        except (InvalidCredentialsError, APIClientError):
            st.session_state.pending_cookie_op = ("clear", "")
elif st.session_state.just_signed_out:
    st.session_state.just_signed_out = False

if st.session_state.auth_user is None:
    def _handle_login(login_id: str, login_pw: str) -> None:
        try:
            if api_client is not None:
                res = api_client.login(login_id, login_pw)
                token = res["access_token"]
                st.session_state.auth_token = token
                st.session_state.auth_user = res["user"]
            else:
                rec = _get_user_store().authenticate_user(login_id, login_pw)
                token = create_access_token(rec)
                st.session_state.auth_user = asdict(rec)
                st.session_state.auth_token = token
            st.session_state.pending_cookie_op = ("set", token)
            st.session_state.just_signed_out = False
            _notify(f"Signed in as {st.session_state.auth_user['username']}")
            st.rerun()
        except (InvalidCredentialsError, APIClientError) as exc:
            st.error(str(exc))

    def _handle_register(username: str, email: str, password: str) -> None:
        try:
            if api_client is not None:
                res = api_client.register(username, email, password)
                token = res["access_token"]
                st.session_state.auth_token = token
                st.session_state.auth_user = res["user"]
            else:
                rec = _get_user_store().register_user(username, email, password)
                token = create_access_token(rec)
                st.session_state.auth_user = asdict(rec)
                st.session_state.auth_token = token
            st.session_state.pending_cookie_op = ("set", token)
            st.session_state.just_signed_out = False
            _notify(f"Created account {st.session_state.auth_user['username']}")
            st.rerun()
        except (AuthError, APIClientError) as exc:
            st.error(str(exc))

    def _handle_conn_change(new_use_api: bool, new_api_url: str) -> None:
        st.session_state.use_api = new_use_api
        st.session_state.api_url = new_api_url
        st.rerun()

    render_auth_screen(
        use_api_mode=bool(st.session_state.use_api),
        api_url=str(st.session_state.api_url),
        on_login=_handle_login,
        on_register=_handle_register,
        on_connection_change=_handle_conn_change,
    )
    st.stop()


# Warm local embedding model only in direct backend mode
if api_client is None:
    _warm_embedding_model()

current_user: dict[str, Any] = st.session_state.auth_user
current_owner_id: str = current_user["user_id"]
include_public: bool = bool(st.session_state.include_public)


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

new_page = render_sidebar(active_page=st.session_state.active_page)
if new_page != st.session_state.active_page:
    st.session_state.active_page = new_page
    st.rerun()


# ==================================================
# 5. LOAD ACCESSIBLE DOCUMENTS
# ==================================================

offset = (st.session_state.doc_page - 1) * DOCS_PAGE_SIZE
total_docs = 0
stored_documents: list[dict[str, Any]] = []
load_error: str | None = None

try:
    if api_client is not None:
        page_payload = api_client.list_documents(
            limit=DOCS_PAGE_SIZE,
            offset=offset,
            include_public=include_public,
        )
        total_docs = int(page_payload.get("total", 0))
        stored_documents = list(page_payload.get("documents") or [])
    else:
        docs_page, total_docs = list_stored_documents_paginated(
            owner_id=current_owner_id,
            include_public=include_public,
            limit=DOCS_PAGE_SIZE,
            offset=offset,
        )
        stored_documents = [asdict(doc) for doc in docs_page]
except Exception as exc:
    load_error = f"Could not fetch documents: {exc}"

available_doc_ids = [str(doc["document_id"]) for doc in stored_documents]
if st.session_state.selected_doc_ids is None:
    st.session_state.selected_doc_ids = list(available_doc_ids)
else:
    # Keep only valid documents still present in the current accessible set
    kept = [d for d in st.session_state.selected_doc_ids if d in available_doc_ids]
    if not kept and available_doc_ids and not st.session_state.get("user_cleared_selection"):
        st.session_state.selected_doc_ids = list(available_doc_ids)
    else:
        st.session_state.selected_doc_ids = kept

selected_doc_ids: list[str] = list(st.session_state.selected_doc_ids)


# ==================================================
# 6. ACTION HANDLERS (REUSED ACROSS PAGES)
# ==================================================

def _handle_upload_files(uploaded_files: Sequence[Any], replace: bool = False) -> None:
    any_ingested = False
    for uploaded_file in uploaded_files:
        document_name = uploaded_file.name
        try:
            with st.spinner(f"Indexing {document_name}..."):
                if api_client is not None:
                    res_dict = api_client.upload_document(
                        filename=document_name,
                        data_bytes=uploaded_file.getvalue(),
                        replace=replace,
                    )
                else:
                    res_dict = asdict(
                        upload_document_bytes(
                            filename=document_name,
                            data_bytes=uploaded_file.getvalue(),
                            replace=replace,
                            owner_id=current_owner_id,
                        )
                    )
        except Exception as exc:
            err_msg = f"Failed to process `{document_name}`: {exc}"
            st.session_state.upload_feedback = ("error", err_msg)
            st.error(err_msg)
            continue

        status = res_dict.get("status")
        msg = str(res_dict.get("message") or "")
        if status in {"ingested", "replaced"}:
            any_ingested = True
            st.session_state.upload_feedback = ("success", msg)
            _notify(f"Indexed {document_name} ({res_dict.get('chunk_count', 0)} chunks)")
            ingested_id = str(res_dict.get("document_id") or document_name)
            st.session_state.user_cleared_selection = False
            if ingested_id not in st.session_state.selected_doc_ids:
                st.session_state.selected_doc_ids.append(ingested_id)
        elif status == "skipped_duplicate":
            st.session_state.upload_feedback = ("info", msg)
            st.info(f"ℹ️ {msg}")
        elif status == "empty":
            st.session_state.upload_feedback = ("warning", msg)
            st.warning(f"⚠️ {msg}")

    if any_ingested:
        st.session_state.doc_page = 1
        st.rerun()


def _handle_delete_doc(document_id: str) -> None:
    try:
        if api_client is not None:
            del_res = api_client.delete_document(document_id)
            removed = int(del_res.get("deleted_chunks", 0))
        else:
            removed = remove_document(
                document_id,
                owner_id=current_owner_id,
                delete_file=True,
            )
        st.session_state.deleted_documents.add(document_id)
        st.session_state.selected_doc_ids = [
            d for d in st.session_state.selected_doc_ids if d != document_id
        ]
        _notify(f"Deleted {document_id} ({removed} chunks)")
        st.success(f"Deleted `{document_id}` ({removed} chunks).")
        st.rerun()
    except Exception as exc:
        st.error(f"Could not delete `{document_id}`: {exc}")


def _handle_toggle_select(document_id: str) -> None:
    current = list(st.session_state.selected_doc_ids)
    if document_id in current:
        current.remove(document_id)
    else:
        current.append(document_id)
    st.session_state.selected_doc_ids = current
    st.session_state.user_cleared_selection = len(current) == 0
    st.rerun()


def _handle_send_message(prompt_text: str) -> None:
    query = (prompt_text or "").strip()
    if not available_doc_ids:
        st.warning("Please upload or enable a document first.")
        return
    if not selected_doc_ids:
        st.warning("Please select at least one document in 'Your Documents'.")
        return
    if not query:
        st.warning("Please enter a question.")
        return

    api_history = format_chat_history_for_api(st.session_state.chat_history)
    min_rr = (
        float(st.session_state.min_rerank_score)
        if st.session_state.enable_rerank_filter and st.session_state.use_reranker
        else None
    )

    response_data: dict[str, Any] | None = None
    try:
        with st.spinner("Searching documents and generating grounded answer..."):
            if api_client is not None:
                response_data = api_client.query(
                    question=query,
                    document_ids=selected_doc_ids,
                    include_public=include_public,
                    mode=st.session_state.selected_mode,
                    top_k=config.DEFAULT_TOP_K,
                    final_k=int(st.session_state.final_k),
                    use_reranker=bool(st.session_state.use_reranker),
                    distance_threshold=float(st.session_state.distance_threshold),
                    min_rerank_score=min_rr,
                    chat_history=api_history,
                )
            else:
                if st.session_state.use_reranker:
                    _warm_reranker_model()
                outcome = answer_question(
                    question=query,
                    document_ids=selected_doc_ids,
                    owner_id=current_owner_id,
                    include_public=include_public,
                    mode=st.session_state.selected_mode,
                    top_k=config.DEFAULT_TOP_K,
                    final_k=int(st.session_state.final_k),
                    use_reranker=bool(st.session_state.use_reranker),
                    distance_threshold=float(st.session_state.distance_threshold),
                    min_rerank_score=min_rr,
                    chat_history=api_history,
                )
                response_data = {
                    "question": outcome.question,
                    "rewritten_query": outcome.rewritten_query,
                    "answer": outcome.answer,
                    "refused": outcome.refused,
                    "mode": outcome.mode,
                    "reranked": outcome.reranked,
                    "queries_used": outcome.queries_used,
                    "retrieval_latency_ms": outcome.retrieval_latency_ms,
                    "llm_latency_ms": outcome.llm_latency_ms,
                    "total_tokens": outcome.total_tokens,
                    "cached": outcome.cached,
                    "citations": [asdict(c) for c in outcome.citations],
                }
    except (
        APIClientError,
        LLMServiceError,
        ConnectionError,
        PermissionError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        st.error(f"Could not process question: {exc}")
        return

    if response_data is not None:
        st.session_state.chat_history.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:10]}",
                "question": query,
                "answer": response_data["answer"],
                "rewritten_query": response_data.get("rewritten_query", ""),
                "timestamp": current_timestamp_label(),
                "citations": response_data.get("citations") or [],
                "mode_label": RETRIEVAL_MODES.get(response_data.get("mode", ""), ""),
                "retrieval_latency_ms": response_data.get("retrieval_latency_ms"),
                "llm_latency_ms": response_data.get("llm_latency_ms"),
                "total_tokens": response_data.get("total_tokens"),
                "cached": bool(response_data.get("cached")),
                "refused": bool(response_data.get("refused")),
            }
        )
        _notify(f"Answered query ({len(response_data.get('citations') or [])} source(s))")
        st.rerun()


def _handle_feedback(msg_id: str, vote: str) -> None:
    if st.session_state.message_feedback.get(msg_id) == vote:
        del st.session_state.message_feedback[msg_id]
    else:
        st.session_state.message_feedback[msg_id] = vote
    st.rerun()


# ==================================================
# 7. HEADER, STATS & ACTIVE PAGE ROUTER
# ==================================================

mode_badge = "FastAPI Mode" if api_client is not None else "Direct Backend Mode"
render_header(
    user=current_user,
    mode_badge=mode_badge,
    notifications=st.session_state.notifications,
    on_signout=_sign_out,
)

if load_error:
    st.error(load_error)

latencies = [
    t["retrieval_latency_ms"]
    for t in st.session_state.chat_history
    if t.get("retrieval_latency_ms") is not None
]
stats = compute_dashboard_stats(
    docs=stored_documents,
    total_docs=total_docs if load_error is None else None,
    retrieval_latencies_ms=latencies,
    model_id=config.GEMINI_MODEL,
)

page = st.session_state.active_page
if page == "chat":
    render_chat_workspace(
        stats=stats,
        docs=stored_documents,
        total_docs=total_docs,
        current_owner_id=current_owner_id,
        selected_doc_ids=selected_doc_ids,
        chat_history=st.session_state.chat_history,
        feedback_map=st.session_state.message_feedback,
        on_toggle_select=_handle_toggle_select,
        on_delete_doc=_handle_delete_doc,
        on_view_all_docs=lambda: (setattr(st.session_state, "active_page", "documents"), st.rerun()),
        on_upload_files=_handle_upload_files,
        on_send_message=_handle_send_message,
        on_feedback=_handle_feedback,
        on_open_upload=lambda: (setattr(st.session_state, "active_page", "upload"), st.rerun()),
    )
elif page == "documents":
    render_documents_page(
        docs=stored_documents,
        total_docs=total_docs,
        current_page=st.session_state.doc_page,
        current_owner_id=current_owner_id,
        selected_doc_ids=selected_doc_ids,
        on_page_change=lambda p: (setattr(st.session_state, "doc_page", p), st.rerun()),
        on_toggle_select=_handle_toggle_select,
        on_select_all_visible=lambda ids: (
            setattr(st.session_state, "selected_doc_ids", ids),
            setattr(st.session_state, "user_cleared_selection", False),
            st.rerun(),
        ),
        on_delete_doc=_handle_delete_doc,
        on_go_upload=lambda: (setattr(st.session_state, "active_page", "upload"), st.rerun()),
    )
elif page == "upload":
    render_upload_page(on_upload_files=_handle_upload_files)
elif page == "history":
    render_history_page(
        chat_history=st.session_state.chat_history,
        feedback_map=st.session_state.message_feedback,
        on_clear_history=lambda: (
            setattr(st.session_state, "chat_history", []),
            setattr(st.session_state, "message_feedback", {}),
            st.rerun(),
        ),
    )
elif page == "analytics":
    render_analytics_page(
        stats=stats,
        chat_history=st.session_state.chat_history,
        feedback_map=st.session_state.message_feedback,
    )
elif page == "settings":
    current_settings = {
        "use_api": bool(st.session_state.use_api),
        "api_url": str(st.session_state.api_url),
        "selected_mode": str(st.session_state.selected_mode),
        "use_reranker": bool(st.session_state.use_reranker),
        "final_k": int(st.session_state.final_k),
        "distance_threshold": float(st.session_state.distance_threshold),
        "enable_rerank_filter": bool(st.session_state.enable_rerank_filter),
        "min_rerank_score": float(st.session_state.min_rerank_score)
        if st.session_state.min_rerank_score is not None
        else None,
        "include_public": bool(st.session_state.include_public),
    }

    def _apply_settings(updated: dict[str, Any]) -> None:
        for k, v in updated.items():
            st.session_state[k] = v
        st.rerun()

    render_settings_page(
        user=current_user,
        settings=current_settings,
        on_update_settings=_apply_settings,
        on_signout=_sign_out,
    )
