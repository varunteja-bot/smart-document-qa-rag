# Project Roadmap & TODO

## Phase 1 — Project Audit & Baseline
- [x] Inspect all Python files, folder structure, dependencies, and live ChromaDB state
- [x] Back up existing project files, `data/`, and `chroma_db/` (excluding `.env`)
- [x] Create `PROJECT_AUDIT.md`, `CHANGELOG.md`, `TODO.md`, `.env.example`, `requirements.txt`
- [x] Update `.gitignore` and initialize Git checkpoint

## Phase 2 — Architecture Stabilization
- [ ] Create `backend/` package (`config.py`, `models.py`)
- [ ] Centralize lazy-loaded embedding model and ChromaDB client (`backend/database/`)
- [ ] Unify PDF ingestion pipeline with fixed chunking & consistent metadata (`backend/ingestion/`)
- [ ] Centralize vector retrieval with document filtering & metadata-preserving reranker (`backend/retrieval/`)
- [ ] Centralize Gemini client, prompts, retry/error handling & empty-history query rewrite skip (`backend/generation/`)
- [ ] Convert root `ingestion.py`, `retrieval.py`, `reranker.py`, `llm.py` to backward-compatible thin wrappers
- [ ] Clean up `app.py` to use `backend/`, fix escaped Markdown, add multi-document selection & filename sanitization
- [ ] Verify Phase 2 tests and commit Git checkpoint

## Phase 3 — Multi-Format Document Support
- [ ] Add `python-docx`, `openpyxl`, `python-pptx`
- [ ] Implement extractors for PDF, DOCX, TXT, CSV, XLSX, PPTX with structure metadata
- [ ] Support content-hash duplicate detection & multi-format upload/delete in UI

## Phase 4 — Advanced RAG Retrieval
- [ ] Improved BM25 keyword search with document filtering
- [ ] Hybrid retrieval + Reciprocal Rank Fusion (RRF)
- [ ] Multi-query retrieval with ID-based deduplication & RRF
- [ ] Standalone query expansion module
- [ ] Compare chunking strategies using evaluation metrics

## Phase 5 — Answer Quality & Reliability
- [ ] Strengthen prompt-injection defenses & citation grounding
- [ ] Context deduplication & token/length budget management
- [ ] Latency & token usage tracking

## Phase 6 — RAG Evaluation Framework
- [ ] Build golden evaluation dataset for `Module-3-ML.pdf` & `cloud_computing_test.pdf` (plus `sample.pdf` optional)
- [ ] Compute Hit@K, Precision@K, Recall@K, MRR, and retrieval latency dynamically
- [ ] Evaluate answer faithfulness, relevance, and unanswerable refusal rate
- [ ] Compare Vector, BM25, Hybrid, Hybrid+RRF, Hybrid+RRF+Rerank, and Multi-Query

## Phase 7 — FastAPI Backend
- [ ] Add `fastapi` and implement `/health`, `/documents`, `/query` endpoints
- [ ] Pydantic request/response schemas, validation, HTTP status codes, OpenAPI docs
- [ ] Connect Streamlit frontend to FastAPI after independent API testing

## Phase 8 — Enterprise Features
- [ ] User registration/login (bcrypt + token/session management)
- [ ] Backend per-user document access control
- [ ] Structured logging, request tracing, rate/size limits, caching, pagination

## Phase 9 — Testing & Deployment
- [ ] Add `pytest` suite (unit, integration, API, security, edge cases)
- [ ] Dockerfile, production config, deployment documentation

## Phase 10 — Placement-Ready Package
- [ ] Professional `README.md` with architecture diagram and real evaluation results
- [ ] Technical decision log, resume bullets, interview Q&A
