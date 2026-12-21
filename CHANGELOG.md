# Changelog

All notable changes to the Smart Document Q&A RAG System are documented in this file.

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
