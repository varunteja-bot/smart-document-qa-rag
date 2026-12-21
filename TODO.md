# Project Roadmap & TODO

## Phase 1 — Project Audit & Baseline
- [x] Inspect all Python files, folder structure, dependencies, and live ChromaDB state
- [x] Back up existing project files, `data/`, and `chroma_db/` (excluding `.env`)
- [x] Create `PROJECT_AUDIT.md`, `CHANGELOG.md`, `TODO.md`, `.env.example`, `requirements.txt`
- [x] Update `.gitignore` and initialize Git checkpoint

## Phase 2 — Architecture Stabilization
- [x] Create `backend/` package (`config.py`, `models.py`)
- [x] Centralize lazy-loaded embedding model and ChromaDB client (`backend/database/`)
- [x] Unify PDF ingestion pipeline with fixed chunking & consistent metadata (`backend/ingestion/`)
- [x] Centralize vector retrieval with document filtering & metadata-preserving reranker (`backend/retrieval/`)
- [x] Centralize Gemini client, prompts, retry/error handling & empty-history query rewrite skip (`backend/generation/`)
- [x] Convert root `ingestion.py`, `retrieval.py`, `reranker.py`, `llm.py` to backward-compatible thin wrappers
- [x] Clean up `app.py` to use `backend/`, fix escaped Markdown, add multi-document selection & filename sanitization
- [x] Verify Phase 2 tests and commit Git checkpoint

## Phase 3 — Multi-Format Document Support
- [x] Add `python-docx`, `openpyxl`, `python-pptx`
- [x] Implement extractors for PDF, DOCX, TXT, CSV, XLSX, PPTX with structure metadata
- [x] Support content-hash duplicate detection & multi-format upload/delete in UI

## Phase 4 — Advanced RAG Retrieval
- [x] Improved BM25 keyword search with document filtering
- [x] Hybrid retrieval + Reciprocal Rank Fusion (RRF)
- [x] Multi-query retrieval with ID-based deduplication & RRF
- [x] Standalone query expansion module
- [x] Add alternative chunking helpers (comparison run in Phase 6)

## Phase 5 — Answer Quality & Reliability
- [x] Strengthen prompt-injection defenses & citation grounding
- [x] Context deduplication & token/length budget management
- [x] Latency & token usage tracking

## Phase 6 — RAG Evaluation Framework
- [x] Build golden evaluation dataset for `Module-3-ML.pdf` & `cloud_computing_test.pdf` (plus `sample.pdf` optional)
- [x] Compute Hit@K, Precision@K, Recall@K, MRR, and retrieval latency dynamically
- [x] Evaluate answer faithfulness, relevance, and unanswerable refusal rate
- [x] Compare Vector, BM25, Hybrid, Hybrid+RRF, Hybrid+RRF+Rerank, and Multi-Query (plus chunking strategies)

## Phase 7 — FastAPI Backend
- [x] Add `fastapi` and implement `/health`, `/documents`, `/query` endpoints
- [x] Pydantic request/response schemas, validation, HTTP status codes, OpenAPI docs
- [x] Connect Streamlit frontend to FastAPI after independent API testing

## Phase 8 — Enterprise Features
- [x] User registration/login (bcrypt + token/session management)
- [x] Backend per-user document access control
- [x] Structured logging, request tracing, rate/size limits, caching, pagination

## Phase 9 — Testing & Deployment
- [x] Add `pytest` suite (unit, integration, API, security, edge cases)
- [x] Dockerfile, production config, deployment documentation (README deployment section in Phase 10)

## Phase 10 — Placement-Ready Package
- [ ] Professional `README.md` with architecture diagram and real evaluation results
- [ ] Technical decision log, resume bullets, interview Q&A
