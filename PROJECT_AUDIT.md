# Project Audit — Smart Document Q&A RAG System

**Audit Date:** 2026-12-21  
**Workspace:** `C:\Users\kandu\ragproject`  
**Backup Created:** `backups/pre_phase2_20261221_162735/` (`.env` excluded)  
**Status:** Phase 1 complete — approved for incremental migration.

---

## 1. Existing Architecture

The pre-migration project is a flat directory of Python scripts centered on `app.py`, with standalone scripts duplicating embedding model and ChromaDB initialization:

```text
[Streamlit UI: app.py]
   ├── Inline PDF extraction & chunking (PyPDF, regex section split)
   ├── Inline SentenceTransformer ("all-MiniLM-L6-v2")
   ├── Inline ChromaDB PersistentClient ("chroma_db" / "documents")
   ├── Calls llm.py ─────────► Gemini ("gemini-3.5-flash-lite")
   └── Calls reranker.py ────► CrossEncoder ("cross-encoder/ms-marco-MiniLM-L-6-v2")

[Standalone Modules & Scripts]
   ├── ingestion.py (unused by app.py; incompatible metadata schema)
   ├── retrieval.py (unused by app.py; no document filtering)
   ├── inspect_chunks.py
   ├── evaluation*.py / threshold_evaluation.py (5 scripts)
   └── test_*.py (10 experimental scripts)
```

### Live ChromaDB & Data Inventory (Preserved)
- **Collection:** `documents` (default L2 squared distance metric; collection metadata `None`).
- **Total chunks:** 82 chunks, embedding dimension 384 (`all-MiniLM-L6-v2`).
- **Stored documents:**
  - `Module-3-ML.pdf` (`data\Module-3-ML.pdf`) — 69 chunks
  - `cloud_computing_test.pdf` (`data\cloud_computing_test.pdf`) — 13 chunks
- **Stored metadata keys:** `document_id`, `page`, `section`, `source` (0 chunks missing `document_id`).
- **Unindexed file on disk:** `data/sample.pdf` (not in `chroma_db/`).
- **Missing referenced file:** `rag_sample_document.pdf` (TechNova Solutions / campus placement), referenced by legacy evaluation scripts, is absent from both `data/` and `chroma_db/`.
- **Environment:** Python 3.12.3 in `venv/`. No Git repo, no `requirements.txt`, no `.env.example`, no `README.md`.

---

## 2. Implemented Features

| File | Responsibility | Status |
|---|---|---|
| `app.py` | Streamlit UI: PDF upload, dedup check, delete, single-doc select, query rewrite, vector search (top-5), distance filter (`1.5`), rerank (top-3), Gemini answer, sources, chat history | Working; contains duplicate inline logic |
| `ingestion.py` | Standalone PDF extractor, section-aware chunker, 1-sentence overlap, embedding & upsert | Unused by `app.py`; missing `document_id` |
| `retrieval.py` | Semantic search + distance threshold filtering | Unused by `app.py`; missing `document_id` filter |
| `llm.py` | Gemini client (`google-genai`), `rewrite_query()`, `generate_answer()` | Working; lacks error handling, retries, and prompt-injection framing |
| `reranker.py` | Cross-Encoder reranker (`ms-marco-MiniLM-L-6-v2`) | Working; drops IDs/metadata; no empty-input guard |
| `inspect_chunks.py` | CLI inspector for stored ChromaDB chunks and metadata | Utility |

---

## 3. Experimental & Evaluation Scripts (Preserved Untouched)

- **Evaluation (5):** `evaluation.py`, `evaluation_full.py`, `evaluation_unanswerable.py`, `evaluation_alternative_reranker.py`, `threshold_evaluation.py`
- **Experiments (10):** `test_hybrid_search.py` (BM25 + vector union, not RRF), `test_multi_query.py`, `test_alternative_reranker.py`, `test_reranker_failure.py`, `test_full_pipeline.py`, `test_rewrite.py`, `test_rewrite_gemini.py`, `test_answer_gemini.py`, `test_gemini.py`, `test_ollama.py`
- **Absent:** `test_query_expansion.py`, `test_reranker.py`

---

## 4. Bugs, Security Gaps & Risks

### High Severity
1. **Metadata schema mismatch:** `app.py` writes `document_id, source, section, page`; `ingestion.py` writes `source, section, page, chunk_id` (missing `document_id`). Documents ingested via `ingestion.py` are invisible in `app.py`.
2. **Metadata re-matching by raw text equality:** `app.py`, `evaluation.py`, and `test_hybrid_search.py` match reranked strings back to metadata via `original_chunk == chunk`. Identical chunks silently get wrong metadata/citations.
3. **Chunking defects:**
   - Oversized sentence (`> 500` chars) gets kept as overlap and duplicated into the next chunk.
   - `re.split(r'(?=\d+\.\s)', ...)` creates false section headers from numbered list items or years.
   - `full_text.find(section, full_position)` can return `-1` and assigns only `section_pages[0]` for multi-page sections.
   - `f"{filename}_{i}"` IDs skip updates or leave stale trailing chunks on re-ingest.
4. **LLM reliability & safety (`llm.py`):** No exception handling, retries, empty-response checks, history truncation, or prompt-injection delimiter framing. Hardcoded model name `"gemini-3.5-flash-lite"`.
5. **Upload validation (`app.py`):** No filename sanitization (path traversal risk), no file size check, no empty-file check.
6. **Stale evaluation dataset & hardcoded baselines:** Evaluation scripts target removed `TechNova Solutions` doc and print hardcoded `Hit@1: 90.0%` baseline comparisons.

### Medium Severity
7. **Duplicated initialization:** `SentenceTransformer` and `PersistentClient(path="chroma_db")` repeated across 13 files with relative paths.
8. **Broken Markdown rendering (`app.py`):** Escaped asterisks (`\*\*File:\*\*`, `\*\*You:\*\*`, etc.) render literal `**`.
9. **Unnecessary LLM call on Turn 1:** `app.py` calls `rewrite_query()` even when `chat_history` is empty.
10. **Single-document search only:** `app.py` uses `st.selectbox` instead of supporting multi-document selection.
11. **Inefficient DB listing:** `app.py` calls `collection.get()` without `include=["metadatas"]`.
12. **BM25/hybrid & multi-query gaps:** Whitespace tokenization, no document isolation, union instead of RRF, multi-query drops original query and deduplicates by text.
13. **Empty candidate guard missing (`reranker.py`):** Calling `rerank(query, [])` invokes `model.predict([])`.

### Low Severity
14. **Incomplete `.gitignore`:** Missing `chroma_db/`, `backups/`, `data/`, cache directories.
15. **Missing project files:** No `requirements.txt`, `.env.example`, `README.md`, `CHANGELOG.md`, `TODO.md`, or automated test suite.

---

## 5. Key Dependencies (`venv/`, Python 3.12.3)

- **Already installed:** `chromadb==1.5.9`, `sentence-transformers==6.0.1`, `rank-bm25==0.2.2`, `pypdf==6.18.1`, `google-genai==2.24.0`, `python-dotenv==1.2.3`, `streamlit==1.64.0`, `pydantic==2.13.5`, `pydantic-settings==2.15.0`, `tenacity==9.1.4`, `pandas==3.0.5`, `bcrypt==5.0.0`, `uvicorn==0.53.0`, `starlette==1.6.0`, `python-multipart==0.0.32`, `httpx==0.28.1`
- **Needed in later phases:** `python-docx`, `openpyxl`, `python-pptx` (Phase 3), `fastapi` (Phase 7), `pytest` (Phase 9)

---

## 6. Recommended Improvement Order

1. **Phase 1:** Audit documentation, `.gitignore`, `.env.example`, `requirements.txt`, backup, Git init.
2. **Phase 2:** Modular `backend/` package (`config`, `models`, `database`, `ingestion`, `retrieval`, `generation`), backward-compatible root wrappers, cleaned `app.py` fixes.
3. **Phase 3:** Multi-format extractors (PDF, DOCX, TXT, CSV, XLSX, PPTX) with structure metadata and content-hash deduplication.
4. **Phase 4:** Improved BM25 tokenization, Hybrid + Reciprocal Rank Fusion (RRF), metadata-preserving reranking, Multi-Query + standalone Query Expansion, chunking comparison.
5. **Phase 5:** Prompt-injection defenses, context length/dedup management, retry/fallback hardening.
6. **Phase 6:** Ground-truth evaluation dataset on `Module-3-ML.pdf`, `cloud_computing_test.pdf` (and optional `sample.pdf`), dynamic metrics & comparison report.
7. **Phase 7:** FastAPI REST API + Pydantic schemas + Streamlit API client option.
8. **Phase 8:** Auth, per-user document ACL, security hardening, structured logging, metrics, pagination.
9. **Phase 9:** `pytest` suite (unit, integration, API, edge cases), Dockerfile, deployment setup.
10. **Phase 10:** Placement-ready `README.md`, architecture diagrams, technical decision log, resume bullets, interview Q&A.
