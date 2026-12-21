# Changelog

All notable changes to the Smart Document Q&A RAG System are documented in this file.

## [1.0.0] - 2026-12-21 — Phase 10: Placement-Ready Documentation
### Added
- `README.md` — comprehensive project documentation featuring problem statement, features, Mermaid architecture & RAG workflow diagrams, technology stack, repository structure, local & Docker deployment instructions, API overview, verified evaluation tables from `evaluation/EVALUATION_REPORT.md`, and future improvements.
- `docs/TECHNICAL_DECISIONS.md` — engineering design rationale (embedding preservation, RRF `k=60`, BM25 tiny-corpus fix, Cross-Encoder object preservation, multi-layer prompt-injection & unanswerable defenses, backend ACLs), resume-ready project description, and technical placement interview Q&A.

### Verified
- Executed final `pytest -v` suite against isolated temp storage and confirmed live `chroma_db/` remained untouched at 82 chunks.

## [0.9.0] - 2026-12-21 — Phase 9: Testing & Deployment
### Added
- Installed and pinned `pytest==9.2.0` in `requirements.txt` and added `pyproject.toml`.
- Created isolated automated test suite under `tests/`:
  - `tests/conftest.py` — per-test isolated temporary `DATA_DIR`, ChromaDB collection, `UserStore`, and `QUERY_CACHE` reset.
  - `tests/test_ingestion.py` — path-traversal filename sanitization, PDF + DOCX/TXT/CSV/XLSX/PPTX ingestion & metadata preservation, empty/corrupted files, SHA-256 duplicate prevention, and targeted deletion.
  - `tests/test_retrieval_and_generation.py` — technical-term tokenizer, RRF math, document-filtered retrieval, duplicate-text reranker metadata preservation, unanswerable threshold rejection, prompt-injection delimiter escaping, grounded refusal, and LLM error handling.
  - `tests/test_api_and_security.py` — unauthenticated `401` guards, upload `415`/`400` validation, pagination, cross-user `403` isolation, `503` LLM failure handling, and full E2E API lifecycle.
- Added production containerization files: `Dockerfile`, `docker-compose.yml` (FastAPI `api` + Streamlit `ui` sharing persistent `/app/storage` volume), and `.dockerignore`.

### Fixed
- Fixed a real edge-case bug in `backend/retrieval/keyword_search.py` caught by `pytest`: on tiny filtered documents (1–2 chunks), `BM25Okapi` IDF became negative when query terms appeared in >=50% of chunks, causing exact keyword matches to be dropped; retained overlapping matches with a positive tie-breaker while still excluding zero-overlap chunks.

### Verified
- Executed `pytest -v`: **11 passed in 9.90s** (`PYTEST_EXIT=0`).
- Confirmed live `chroma_db/` remained untouched at 82 chunks.

## [0.8.0] - 2026-12-21 — Phase 8: Enterprise Features
### Added
- `backend/security/auth.py` — SQLite `UserStore` with `bcrypt` password hashing, username/email/password validation, and `itsdangerous` HMAC-SHA256 timed bearer tokens.
- `backend/observability/logging_config.py` — structured JSON logging with `contextvars` `request_id` propagation and secret-field redaction.
- `backend/services/cache.py` — thread-safe `TTLCache` for single-turn queries with per-user prefix invalidation on upload/delete.
- Added `/auth/register`, `/auth/login`, and `/auth/me` endpoints in `backend/api/main.py` plus HTTP request tracing middleware (`X-Request-ID`, `X-Process-Time-Ms`).
- Added `AUTH_SECRET_KEY`, `AUTH_TOKEN_TTL_SECONDS`, `USERS_DB_PATH`, `QUERY_CACHE_TTL_SECONDS`, `QUERY_CACHE_MAX_SIZE`, and `LOG_LEVEL` settings in `backend/config.py` and `.env.example`.

### Changed
- Enforced backend per-user `owner_id` ACL across `backend/database/chroma_client.py`, `backend/ingestion/chunking.py` & `processor.py` (per-user chunk ID namespacing & upload subdirectories), `backend/retrieval/` (`vector_search`, `keyword_search`, `hybrid_search`, `query_expansion`, `pipeline`), and `backend/services/rag_service.py`.
- Protected `/documents`, `/documents/upload`, `/documents/{document_id}`, and `/query` with `HTTPBearer` (`401`) and cross-user ownership enforcement (`403`); added `limit`/`offset` pagination on `GET /documents` and `include_public` compatibility for legacy pre-auth chunks.
- Updated `backend/api_client.py` and `app.py` with login/registration UI, Bearer token support, private vs. shared demo document badges, and pagination controls.
- Pinned `bcrypt==5.0.0` and `itsdangerous==2.2.0` in `requirements.txt`; added `users.db`, `*.db`, and `logs/` to `.gitignore`.

### Verified
- Passed all 7 Phase 8 checks (`exit code 0`): `bcrypt` + token tamper protection, `401` on all protected endpoints, `/auth/register`/`/auth/me` + `X-Request-ID`, cross-user isolation & `403` enforcement even with colliding filenames, query cache speedup (`811.41 ms` -> `22.69 ms`), legacy public read compatibility with delete protection, pagination, and live ChromaDB untouched (82 chunks).

## [0.7.0] - 2026-12-21 — Phase 7: FastAPI Backend
### Added
- Installed `fastapi==0.168.3` and pinned FastAPI stack (`fastapi`, `uvicorn`, `python-multipart`, `httpx`) in `requirements.txt`.
- `backend/services/rag_service.py` — decoupled service orchestration shared by HTTP routes and Streamlit (`get_health_status`, `list_stored_documents`, `upload_document_bytes`, `remove_document`, `answer_question`).
- `backend/api/schemas.py` — Pydantic v2 request/response contracts (`HealthResponse`, `DocumentListResponse`, `UploadResponse`, `DeleteDocumentResponse`, `QueryRequest`, `QueryResponse`, `SourceCitation`, `ErrorResponse`).
- `backend/api/dependencies.py` — dependency provider `get_active_collection()` for clean testing overrides.
- `backend/api/main.py` — FastAPI REST app with OpenAPI docs (`/docs`) and endpoints:
  - `GET /health`
  - `GET /documents`
  - `POST /documents/upload` (400/413/415 validation)
  - `DELETE /documents/{document_id}` (404 handling)
  - `POST /query` (400/404/422/503 handling, citations, latency, token usage)
- `backend/api_client.py` — `RAGApiClient` HTTP client connecting Streamlit to FastAPI when enabled.

### Changed
- Added `API_BASE_URL` setting in `backend/config.py` and `.env.example`.
- Updated `app.py` to support both **Direct Backend Mode** (default) and **FastAPI Server Mode** via sidebar toggle or `API_BASE_URL`.

### Verified
- Tested all FastAPI endpoints independently via `TestClient` against an isolated temp DB (`/health`, `/openapi.json`, `/docs`, `/documents/upload` + 415/400/dedup, `/documents`, `/query` + 422/404/200 citations, `/documents/{id}` + 404).
- Verified `RAGApiClient` -> FastAPI roundtrip and `app.py` syntax compile (`exit code 0`).
- Confirmed live `chroma_db/` untouched (82 chunks).

## [0.6.0] - 2026-12-21 — Phase 6: RAG Evaluation Framework
### Added
- `evaluation/golden_dataset.json` — ground-truth dataset verified against actual chunks in `chroma_db/` (`Module-3-ML.pdf` & `cloud_computing_test.pdf`), containing 12 answerable questions (`exact_keyword`, `semantic`, and multi-turn `follow_up`) with exact `relevant_chunk_ids`, `expected_answer`, and `expected_facts`, plus 5 unanswerable questions.
- `backend/evaluation/evaluate.py` — dynamic evaluation engine computing `Hit@1/3/5`, `Precision@3/5`, `Recall@3/5`, `MRR`, `Fact@3`, and latency (ms) with zero hardcoded numbers; compares 7 retrieval pipelines, tests unanswerable rejection/refusal, benchmarks 3 chunking strategies in an isolated temp DB, and scores live generation quality (`Fact Recall`, LLM-judge `Faithfulness`, `Answer Relevance`, `Context Relevance`, `Answer Correctness`, latency, and tokens).
- Generated `evaluation/EVALUATION_REPORT.md` and `evaluation/evaluation_results.json` from live `--with-llm` runs.

### Verified
- Live evaluation (`python -m backend.evaluation.evaluate --with-llm`) completed with exit code `0`:
  - `Hybrid + RRF + Reranking` achieved the top `P@3` (`0.444`) and `R@3` (`0.972`) at `702.8 ms`, outperforming `Vector Baseline` (`P@3=0.389`, `R@3=0.903`) while avoiding Multi-Query's `2824.1 ms` latency overhead.
  - Unanswerable threshold rejection (`1.5`) was `20.0%` (1/5), while end-to-end grounded LLM refusal reached `100.0%` (5/5).
  - Live generation quality: `Fact Recall=1.0`, `Faithfulness=1.0`, `Answer Relevance=1.0`, `Context Relevance=0.9792`, `Answer Correctness=0.9833` (mean `516.9` tokens, `2422.24 ms`).
- Confirmed live `chroma_db/` remained untouched at 82 chunks.

## [0.5.0] - 2026-12-21 — Phase 5: Answer Quality & Reliability
### Added
- `backend/generation/context.py` — context deduplication (`deduplicate_chunks` by ID and normalized text), optional relevance filtering (`filter_by_relevance`), consistent location formatting (`format_source_location`), whole-chunk budget-capped source-tagged builder (`build_context`), and prompt-injection tag sanitization (`sanitize_untrusted_text`).
- `LLMResponse` dataclass in `backend/models.py` capturing answer text, model name, LLM latency (ms), prompt/completion/total token counts, and `refused` flag.
- `MIN_RERANK_SCORE` optional setting in `backend/config.py`.

### Changed
- Upgraded `backend/generation/prompts.py` with inline `[Source N]` citation rules, strict single-use `<document_context>` delimiter isolation, and sanitization of untrusted text in context, queries, and history.
- Upgraded `backend/generation/llm.py` with `generate_text_with_usage()` and `generate_answer_result()`, extracting Gemini `usage_metadata` tokens, tracking LLM latency, handling blocked/empty outputs gracefully, and preserving backward-compatible `generate_answer()`.
- Updated `app.py` to apply relevance filtering, deduplicated source-tagged context building, synced source citations (only chunks sent to Gemini), LLM latency/token display, and an optional sidebar minimum reranker score slider.

### Verified
- Passed all 5 Phase 5 checks (`exit code 0`): syntax compile, context dedup/relevance/budget/XML sanitization, prompt delimiter uniqueness & history cap, mocked Gemini token accounting/blocked fallback/transient retry/error handling, and live ChromaDB integrity (82 chunks untouched).

## [0.4.0] - 2026-12-21 — Phase 4: Advanced RAG Retrieval
### Added
- `backend/retrieval/keyword_search.py` — improved BM25Okapi keyword retrieval with technical-term tokenizer (preserves `c++`, `tf-idf`, `node.js`, `bm25`, etc.), stopword filtering with fallback, zero-score filtering, and document isolation.
- `backend/retrieval/hybrid_search.py` — `reciprocal_rank_fusion()` implementing `RRF(d) = sum(1 / (k + rank_i(d)))` with configurable `k=60` (Cormack et al., 2009), stable `chunk_id` deduplication, non-mutating score merging, `hybrid_union_search()` (plain baseline), and `hybrid_rrf_search()`.
- `backend/retrieval/query_expansion.py` — separate Multi-Query Retrieval (keeps original question, cleans bullet/number prefixes, ID-based dedup, RRF fusion) and standalone Query Expansion (single expanded retrieval pass) with graceful fallback on LLM errors.
- `backend/retrieval/pipeline.py` — unified `retrieve_documents()` dispatcher across all 6 modes (`vector`, `bm25`, `hybrid_union`, `hybrid_rrf`, `multi_query`, `query_expansion`) with optional Cross-Encoder reranking and latency timing.
- Added `fixed_size_chunk_units()` and `sentence_aware_chunk_units()` to `backend/ingestion/chunking.py` for controlled Phase 6 chunking comparisons.

### Changed
- Updated `backend/config.py` with `RRF_K=60`, `BM25_TOP_K=10`, `MULTI_QUERY_COUNT=3`, and `DEFAULT_RETRIEVAL_MODE="hybrid_rrf"`.
- Kept `backend/retrieval/__init__.py` lightweight (no eager PyTorch/Transformers/Gemini imports).
- Added Retrieval Settings sidebar in `app.py` (mode selector, Cross-Encoder toggle, Top-K slider, distance threshold slider) plus latency and BM25/RRF score displays in Sources.

### Verified
- All 8 Phase 4 tests passed (`exit code 0`): syntax, tokenizer, exact RRF math (`0.032522`), ID-based dedup, multi-query & query expansion, BM25 document isolation, full pipeline timing (`bm25`: 21.1 ms, `vector`: 106.2 ms, `hybrid_union`: 108.8 ms, `hybrid_rrf`: 198.0 ms, `hybrid_rrf+rerank` incl. cold load: 2355.3 ms), chunking variants on `sample.pdf` (`section=7, fixed=6, sentence=6`), and live ChromaDB untouched (82 chunks).

## [0.3.0] - 2026-12-21 — Phase 3: Multi-Format Document Support
### Added
- Installed `python-docx==1.2.0`, `openpyxl==3.1.5`, and `python-pptx==1.0.2` (pinned in `requirements.txt`).
- Expanded `backend/ingestion/extractors.py` to support **PDF, DOCX, TXT, CSV, XLSX, and PPTX** using the shared `ExtractedUnit` structure:
  - **PDF:** page-by-page extraction via `pypdf`.
  - **DOCX:** headings, paragraphs, and tables preserved in reading order (`section` = active heading).
  - **TXT:** UTF-8/CP1252/Latin-1 encoding-safe extraction.
  - **CSV:** header-repeating row groups (`row_start`, `row_end`).
  - **XLSX:** multi-sheet extraction with header-repeating row groups (`sheet`, `row_start`, `row_end`).
  - **PPTX:** slide titles, text boxes, tables, and speaker notes (`slide`).
- Upgraded `backend/ingestion/chunking.py` to respect structured unit boundaries (DOCX/PPTX/XLSX/CSV), repeat tabular headers across split chunks, and sanitize metadata values to ChromaDB-supported scalar types.

### Changed
- Updated `backend/config.py` `SUPPORTED_EXTENSIONS` to include all 6 formats plus `TABULAR_ROWS_PER_CHUNK=15`.
- Updated `app.py` uploader, document format badges (`[PDF]`, `[DOCX]`, etc.), and format-aware source citations (`Slide N`, `Sheet: Name`, `Rows X-Y`, `Page N`).

### Verified
- Ingested all 6 formats (`sample.pdf`, `.docx`, `.txt`, `.csv`, `.xlsx`, `.pptx`) into an isolated temporary ChromaDB (`pdf=7, docx=2, txt=1, csv=2, xlsx=2, pptx=2`).
- Verified format metadata, empty-file handling, corrupted DOCX error, SHA-256 duplicate prevention across renamed files, retrieval document isolation, and targeted deletion.
- Confirmed live `chroma_db/` remained untouched at 82 chunks.

## [0.2.0] - 2026-12-21 — Phase 2: Architecture Stabilization
### Added
- Created modular `backend/` package:
  - `backend/config.py` — centralized environment settings, absolute project paths, model names, retrieval/chunking defaults, upload limits.
  - `backend/models.py` — shared dataclasses (`ExtractedUnit`, `DocumentChunk`, `RetrievedChunk`, `DocumentInfo`, `IngestResult`).
  - `backend/database/embeddings.py` — lazy-loaded singleton `SentenceTransformer` loader with batch encoding helper.
  - `backend/database/chroma_client.py` — centralized `PersistentClient`, collection accessor, `build_where_filter()`, metadata-only `list_documents()`, chunk count, content-hash lookup, and path-safe `delete_document()`.
  - `backend/ingestion/extractors.py` — PDF extractor in common `ExtractedUnit` format, filename sanitization, SHA-256 hashing.
  - `backend/ingestion/chunking.py` — offset-tracked multi-page attribution, safer heading regex, oversized-sentence word splitting, heading-number merge fix (`1.` no longer splits into a stray 2-char chunk), and unified metadata schema (`document_id`, `source`, `section`, `page`, `chunk_id`, `chunk_index`, `file_type`, `content_hash`).
  - `backend/ingestion/processor.py` — single reusable ingestion pipeline with extension/size/empty validation, filename sanitization, duplicate detection by ID and content hash, and stale-chunk cleanup on replace.
  - `backend/retrieval/vector_search.py` — semantic search with single/multi-document filtering, safe `n_results` capping, empty guards, and backward-compatible `chunk_id` fallback.
  - `backend/retrieval/reranking.py` — lazy-loaded `CrossEncoder` with `rerank_chunks()` preserving IDs/metadata (eliminates text-equality re-matching bug) and empty-list guard.
  - `backend/generation/prompts.py` — bounded chat history formatting, grounded prompt template with `<document_context>` untrusted-data framing.
  - `backend/generation/query_rewriting.py` — skips LLM call when `chat_history` is empty; safe fallback to original question on error.
  - `backend/generation/llm.py` — lazy Gemini client, `tenacity` retry on transient errors, empty/blocked response handling, context length cap.

### Changed
- Converted `ingestion.py`, `retrieval.py`, `reranker.py`, and `llm.py` into thin backward-compatible wrappers over `backend/` (including lazy `llm.client` exposure via `__getattr__`).
- Refactored `app.py` to use `backend/`, cleaned formatting, fixed escaped Markdown (`\*\*` -> `**`), switched document selection to `st.multiselect` (defaulting to all documents), displayed rewritten queries transparently, and surfaced clean error messages.

### Verified
- Preserved live ChromaDB collection intact (82 chunks: `Module-3-ML.pdf` 69, `cloud_computing_test.pdf` 13).
- Passed all 8 Phase 2 checks: syntax compile, DB integrity, path-traversal sanitization, chunking edge cases (`sample.pdf` parsed in-memory: 2 pages, 7 chunks), empty upload guard, document-filtered & legacy retrieval, duplicate-text metadata preservation in reranking, and empty-history query rewrite fast path.
- Confirmed zero edits to all existing `test_*.py` and `evaluation*.py` scripts.

## [0.1.0] - 2026-12-21 — Phase 1: Project Audit & Baseline
### Added
- Created full pre-migration backup (code, `data/`, `chroma_db/`, excluding `.env`) under `backups/pre_phase2_20261221_162735/`.
- Added `PROJECT_AUDIT.md` documenting existing architecture, live ChromaDB inventory (82 chunks across `Module-3-ML.pdf` and `cloud_computing_test.pdf`), bugs, security gaps, dependencies, and phased roadmap.
- Added `CHANGELOG.md` and `TODO.md`.
- Added `.env.example` (template only, no secrets) and `requirements.txt`.
- Initialized Git repository with checkpoint commits.

### Changed
- Expanded `.gitignore` to exclude `chroma_db/`, `backups/`, `data/`, and test/Python cache directories.
- Preserved all existing experimental `test_*.py` and `evaluation*.py` scripts untouched.
