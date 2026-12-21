"""Streamlit frontend for the Smart Document Q&A RAG System.

Supports two execution modes:
1. Direct Backend Mode (default): runs `backend.services.rag_service` in-process.
2. FastAPI Mode: connects over HTTP to a running FastAPI server (`uvicorn backend.api.main:app`).
"""

from __future__ import annotations

from dataclasses import asdict

import streamlit as st

from backend import config
from backend.api_client import APIClientError, RAGApiClient
from backend.database.embeddings import get_embedding_model
from backend.generation.llm import LLMServiceError
from backend.retrieval.pipeline import RETRIEVAL_MODES
from backend.retrieval.reranking import get_reranker_model
from backend.services.rag_service import (
    answer_question,
    list_stored_documents,
    remove_document,
    upload_document_bytes,
)


# ==================================================
# 1. PAGE CONFIGURATION & TITLE
# ==================================================

st.set_page_config(
    page_title="Smart Document Q&A",
    page_icon="📚",
    layout="centered",
)

st.title("📚 Smart Document Q&A")
st.write("Upload documents and ask grounded questions with source citations.")


# ==================================================
# 2. SESSION STATE & SIDEBAR CONTROLS
# ==================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "deleted_documents" not in st.session_state:
    st.session_state.deleted_documents = set()


@st.cache_resource
def _warm_embedding_model():
    return get_embedding_model()


@st.cache_resource
def _warm_reranker_model():
    return get_reranker_model()


with st.sidebar:
    st.header("🔌 Backend Connection")
    use_api = st.checkbox(
        "Connect via FastAPI server",
        value=bool(config.API_BASE_URL),
        help="Start FastAPI with: uvicorn backend.api.main:app --reload",
    )
    api_url = ""
    api_client: RAGApiClient | None = None
    if use_api:
        api_url = st.text_input(
            "FastAPI URL",
            value=config.API_BASE_URL or "http://127.0.0.1:8000",
        ).strip()
        api_client = RAGApiClient(api_url)
    else:
        _warm_embedding_model()

    st.header("⚙️ Retrieval Settings")
    ui_modes = [
        "hybrid_rrf",
        "vector",
        "bm25",
        "multi_query",
        "query_expansion",
    ]
    selected_mode = st.selectbox(
        "Retrieval strategy",
        options=ui_modes,
        index=0,
        format_func=lambda key: RETRIEVAL_MODES[key],
    )
    use_reranker = st.checkbox(
        "Enable Cross-Encoder reranking",
        value=True,
        help="Re-scores top candidates using cross-encoder/ms-marco-MiniLM-L-6-v2.",
    )
    final_k = st.slider(
        "Final source chunks",
        min_value=1,
        max_value=5,
        value=config.DEFAULT_FINAL_K,
    )
    distance_threshold = st.slider(
        "Vector distance threshold",
        min_value=0.5,
        max_value=2.0,
        value=float(config.DISTANCE_THRESHOLD),
        step=0.05,
        help="Lower values filter out less relevant vector matches.",
    )
    enable_rerank_filter = st.checkbox(
        "Filter weak reranked chunks",
        value=False,
        help="Reject chunks below a minimum Cross-Encoder relevance score.",
    )
    min_rerank_score = None
    if enable_rerank_filter and use_reranker:
        min_rerank_score = st.slider(
            "Min Cross-Encoder score",
            min_value=-10.0,
            max_value=5.0,
            value=-5.0,
            step=0.5,
        )


# ==================================================
# 3. DOCUMENT UPLOAD
# ==================================================

allowed_types = [ext.lstrip(".") for ext in config.SUPPORTED_EXTENSIONS]

uploaded_files = st.file_uploader(
    "📤 Upload documents",
    type=allowed_types,
    accept_multiple_files=True,
    help=f"Supported formats: {', '.join(allowed_types).upper()} (max {config.MAX_UPLOAD_MB} MB each).",
)

current_upload_names = {f.name for f in uploaded_files} if uploaded_files else set()
st.session_state.deleted_documents = {
    name for name in st.session_state.deleted_documents if name in current_upload_names
}

if uploaded_files:
    for uploaded_file in uploaded_files:
        document_name = uploaded_file.name
        if document_name in st.session_state.deleted_documents:
            continue

        try:
            with st.spinner(f"Processing {document_name}..."):
                if api_client is not None:
                    res_dict = api_client.upload_document(
                        filename=document_name,
                        data_bytes=uploaded_file.getvalue(),
                    )
                else:
                    res_dict = asdict(
                        upload_document_bytes(
                            filename=document_name,
                            data_bytes=uploaded_file.getvalue(),
                        )
                    )
        except Exception as exc:
            st.error(f"Failed to process `{document_name}`: {exc}")
            continue

        if res_dict.get("status") in {"ingested", "replaced"}:
            st.success(f"✅ {res_dict.get('message')}")
        elif res_dict.get("status") == "empty":
            st.warning(f"⚠️ {res_dict.get('message')}")


# ==================================================
# 4. STORED DOCUMENTS MANAGEMENT
# ==================================================

st.header("📚 Uploaded Documents")

try:
    if api_client is not None:
        stored_documents = api_client.list_documents()
    else:
        stored_documents = [asdict(doc) for doc in list_stored_documents()]
except Exception as exc:
    st.error(f"Could not fetch documents: {exc}")
    stored_documents = []

if stored_documents:
    for doc in stored_documents:
        doc_id = doc["document_id"]
        fmt = str(doc.get("file_type") or "pdf").upper()
        chunk_count = doc["chunk_count"]

        col1, col2 = st.columns([4, 1])
        with col1:
            st.write(f"📄 **{doc_id}** `[{fmt}]` — {chunk_count} chunks")
        with col2:
            if st.button("🗑️ Delete", key=f"delete_{doc_id}"):
                try:
                    if api_client is not None:
                        del_res = api_client.delete_document(doc_id)
                        removed = del_res.get("deleted_chunks", 0)
                    else:
                        removed = remove_document(doc_id, delete_file=True)
                    st.session_state.deleted_documents.add(doc_id)
                    st.success(f"Deleted {doc_id} ({removed} chunks).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not delete `{doc_id}`: {exc}")
else:
    st.info("No documents uploaded yet.")


# ==================================================
# 5. DOCUMENT SELECTION & QUESTION INPUT
# ==================================================

available_doc_ids = [doc["document_id"] for doc in stored_documents]

selected_documents: list[str] = []
if available_doc_ids:
    selected_documents = st.multiselect(
        "📄 Select document(s) to search",
        options=available_doc_ids,
        default=available_doc_ids,
    )

st.header("Ask a question")
query = st.text_input("Enter your question")


# ==================================================
# 6. RETRIEVE, RERANK & GENERATE ANSWER
# ==================================================

if st.button("Ask"):
    if not available_doc_ids:
        st.warning("Please upload a document first.")
    elif not selected_documents:
        st.warning("Please select at least one document to search.")
    elif not query.strip():
        st.warning("Please enter a question.")
    else:
        response_data: dict | None = None
        try:
            with st.spinner("Thinking..."):
                if api_client is not None:
                    response_data = api_client.query(
                        question=query,
                        document_ids=selected_documents,
                        mode=selected_mode,
                        top_k=config.DEFAULT_TOP_K,
                        final_k=final_k,
                        use_reranker=use_reranker,
                        distance_threshold=distance_threshold,
                        min_rerank_score=min_rerank_score,
                        chat_history=st.session_state.chat_history,
                    )
                else:
                    if use_reranker:
                        _warm_reranker_model()
                    outcome = answer_question(
                        question=query,
                        document_ids=selected_documents,
                        mode=selected_mode,
                        top_k=config.DEFAULT_TOP_K,
                        final_k=final_k,
                        use_reranker=use_reranker,
                        distance_threshold=distance_threshold,
                        min_rerank_score=min_rerank_score,
                        chat_history=st.session_state.chat_history,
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
                        "citations": [asdict(c) for c in outcome.citations],
                    }
        except (APIClientError, LLMServiceError, ConnectionError, ValueError, FileNotFoundError) as exc:
            st.error(f"Could not process question: {exc}")

        if response_data is not None:
            citations = response_data.get("citations") or []
            answer = response_data["answer"]
            if response_data.get("refused") and not citations:
                st.warning(answer)
            else:
                st.session_state.chat_history.append(
                    {"question": query, "answer": answer}
                )

                st.header("💡 Answer")
                total_tokens = response_data.get("total_tokens")
                token_info = f" · Tokens: **{total_tokens}**" if total_tokens is not None else ""
                st.caption(
                    f"Mode: **{RETRIEVAL_MODES.get(response_data['mode'], response_data['mode'])}** · "
                    f"Reranked: **{'Yes' if response_data['reranked'] else 'No'}** · "
                    f"Retrieval: **{response_data['retrieval_latency_ms']:.1f} ms** · "
                    f"LLM: **{response_data['llm_latency_ms']:.1f} ms**{token_info}"
                )
                rewritten = response_data.get("rewritten_query", "")
                if rewritten and rewritten.lower() != query.strip().lower():
                    st.caption(f"Rewritten query: *{rewritten}*")
                queries_used = response_data.get("queries_used") or []
                if len(queries_used) > 1:
                    st.caption(
                        "Queries searched: " + " | ".join(f"*{q}*" for q in queries_used)
                    )
                st.write(answer)

                st.header("📚 Sources")
                for c in citations:
                    doc_label = c["document_id"]
                    file_type = str(c.get("file_type", "pdf")).upper()
                    location_label = c.get("location", f"Page {c.get('page', '?')}")

                    with st.expander(
                        f"Source {c['source_index']} — {doc_label} [{file_type}] ({location_label})"
                    ):
                        st.write(f"**Document:** {doc_label}")
                        st.write(f"**Format:** {file_type}")
                        st.write(f"**File:** {c.get('source', 'N/A')}")
                        st.write(f"**Section:** {c.get('section', 'N/A')}")
                        if file_type == "PDF":
                            st.write(f"**Page:** {c.get('page', '?')}")
                        st.write(f"**Chunk ID:** `{c['chunk_id']}`")
                        if c.get("distance") is not None:
                            st.write(f"**ChromaDB Distance:** {c['distance']:.4f}")
                        if c.get("bm25_score") is not None:
                            st.write(f"**BM25 Score:** {c['bm25_score']:.4f}")
                        if c.get("rrf_score") is not None:
                            st.write(f"**RRF Score:** {c['rrf_score']:.6f}")
                        if c.get("rerank_score") is not None:
                            st.write(f"**Reranker Score:** {c['rerank_score']:.4f}")
                        st.write(c["text"])


# ==================================================
# 7. CHAT HISTORY
# ==================================================

if st.session_state.chat_history:
    st.header("💬 Chat History")
    for chat in st.session_state.chat_history:
        st.write(f"**You:** {chat['question']}")
        st.write(f"**AI:** {chat['answer']}")
        st.divider()

    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()
