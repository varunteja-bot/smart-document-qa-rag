# Changelog

All notable changes to the Smart Document Q&A RAG System are documented in this file.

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
