"""Streamlit frontend for the Smart Document Q&A RAG System.

Uses the modular `backend` package as the single source of truth for ingestion,
ChromaDB storage, retrieval, reranking, query rewriting, and answer generation.
"""

from __future__ import annotations

import streamlit as st

from backend import config
from backend.database.chroma_client import delete_document, list_documents
from backend.database.embeddings import get_embedding_model
from backend.generation.context import (
    build_context,
    filter_by_relevance,
    format_source_location,
)
from backend.generation.llm import LLMServiceError, generate_answer_result
from backend.generation.prompts import REFUSAL_MESSAGE
from backend.generation.query_rewriting import rewrite_query
from backend.ingestion.processor import save_and_ingest_upload
from backend.retrieval.pipeline import RETRIEVAL_MODES, retrieve_documents
from backend.retrieval.reranking import get_reranker_model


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
# 2. SESSION STATE & MODEL CACHING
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


# Ensure embedding model is cached once per Streamlit server process.
_warm_embedding_model()


# ==================================================
# 2B. RETRIEVAL SETTINGS SIDEBAR
# ==================================================

with st.sidebar:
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

# Clear deletion markers once a file is removed from the uploader widget.
current_upload_names = {f.name for f in uploaded_files} if uploaded_files else set()
st.session_state.deleted_documents = {
    name for name in st.session_state.deleted_documents if name in current_upload_names
}

if uploaded_files:
    for uploaded_file in uploaded_files:
        document_name = uploaded_file.name

        # Prevent immediately re-ingesting a file the user just deleted.
        if document_name in st.session_state.deleted_documents:
            continue

        try:
            with st.spinner(f"Processing {document_name}..."):
                result = save_and_ingest_upload(
                    filename=document_name,
                    data_bytes=uploaded_file.getvalue(),
                )
        except Exception as exc:
            st.error(f"Failed to process `{document_name}`: {exc}")
            continue

        if result.status in {"ingested", "replaced"}:
            st.success(f"✅ {result.message}")
        elif result.status == "empty":
            st.warning(f"⚠️ {result.message}")
        # "skipped_duplicate" is expected on Streamlit reruns while the file stays selected.


# ==================================================
# 4. STORED DOCUMENTS MANAGEMENT
# ==================================================

st.header("📚 Uploaded Documents")

stored_documents = list_documents()

if stored_documents:
    for doc in stored_documents:
        col1, col2 = st.columns([4, 1])
        with col1:
            fmt = (doc.file_type or "pdf").upper()
            st.write(f"📄 **{doc.document_id}** `[{fmt}]` — {doc.chunk_count} chunks")
        with col2:
            if st.button("🗑️ Delete", key=f"delete_{doc.document_id}"):
                try:
                    removed = delete_document(doc.document_id, delete_file=True)
                    st.session_state.deleted_documents.add(doc.document_id)
                    st.success(f"Deleted {doc.document_id} ({removed} chunks).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not delete `{doc.document_id}`: {exc}")
else:
    st.info("No documents uploaded yet.")


# ==================================================
# 5. DOCUMENT SELECTION & QUESTION INPUT
# ==================================================

available_doc_ids = [doc.document_id for doc in stored_documents]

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
        # Skip LLM rewriting automatically when chat history is empty.
        rewritten_query = rewrite_query(query, st.session_state.chat_history)

        if use_reranker:
            _warm_reranker_model()

        retrieval_output = retrieve_documents(
            query=rewritten_query,
            mode=selected_mode,
            top_k=config.DEFAULT_TOP_K,
            final_k=final_k,
            use_reranker=use_reranker,
            distance_threshold=distance_threshold,
            document_ids=selected_documents,
        )
        filtered_results = filter_by_relevance(
            retrieval_output.chunks,
            min_rerank_score=min_rerank_score,
        )
        context, included_results = build_context(
            filtered_results,
            max_chars=config.MAX_CONTEXT_CHARS,
            include_source_tags=True,
        )

        if not included_results or not context:
            st.warning(REFUSAL_MESSAGE)
        else:
            try:
                with st.spinner("Thinking..."):
                    llm_response = generate_answer_result(
                        question=query,
                        context=context,
                        chat_history=st.session_state.chat_history,
                    )
            except (LLMServiceError, ConnectionError) as exc:
                st.error(f"Could not generate an answer: {exc}")
                llm_response = None

            if llm_response is not None:
                answer = llm_response.text
                st.session_state.chat_history.append(
                    {"question": query, "answer": answer}
                )

                st.header("💡 Answer")
                token_info = (
                    f" · Tokens: **{llm_response.total_tokens}**"
                    if llm_response.total_tokens is not None
                    else ""
                )
                st.caption(
                    f"Mode: **{RETRIEVAL_MODES[retrieval_output.mode]}** · "
                    f"Reranked: **{'Yes' if retrieval_output.reranked else 'No'}** · "
                    f"Retrieval: **{retrieval_output.latency_ms:.1f} ms** · "
                    f"LLM: **{llm_response.latency_ms:.1f} ms**{token_info}"
                )
                if rewritten_query.lower() != query.strip().lower():
                    st.caption(f"Rewritten query: *{rewritten_query}*")
                if len(retrieval_output.queries_used) > 1:
                    st.caption(
                        "Queries searched: "
                        + " | ".join(f"*{q}*" for q in retrieval_output.queries_used)
                    )
                st.write(answer)

                st.header("📚 Sources")
                for i, item in enumerate(included_results, start=1):
                    meta = item.metadata
                    doc_label = meta.get("document_id", "Unknown")
                    file_type = str(meta.get("file_type", "pdf")).upper()
                    page_label = meta.get("page", "?")
                    location_label = format_source_location(meta)

                    with st.expander(f"Source {i} — {doc_label} [{file_type}] ({location_label})"):
                        st.write(f"**Document:** {doc_label}")
                        st.write(f"**Format:** {file_type}")
                        st.write(f"**File:** {meta.get('source', 'N/A')}")
                        st.write(f"**Section:** {meta.get('section', 'N/A')}")
                        if "sheet" in meta:
                            st.write(f"**Sheet:** {meta['sheet']}")
                        if "slide" in meta:
                            st.write(f"**Slide:** {meta['slide']}")
                        if "row_start" in meta:
                            st.write(f"**Rows:** {meta['row_start']}-{meta.get('row_end', '?')}")
                        if file_type == "PDF":
                            st.write(f"**Page:** {page_label}")
                        st.write(f"**Chunk ID:** `{item.chunk_id}`")
                        if item.distance is not None:
                            st.write(f"**ChromaDB Distance:** {item.distance:.4f}")
                        if item.bm25_score is not None:
                            st.write(f"**BM25 Score:** {item.bm25_score:.4f}")
                        if item.rrf_score is not None:
                            st.write(f"**RRF Score:** {item.rrf_score:.6f}")
                        if item.rerank_score is not None:
                            st.write(f"**Reranker Score:** {item.rerank_score:.4f}")
                        st.write(item.text)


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
