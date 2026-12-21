# Smart Document Q&A RAG Platform

An enterprise-oriented, multi-format **Retrieval-Augmented Generation (RAG)** application with hybrid search (**Vector + BM25 + Reciprocal Rank Fusion**), **Cross-Encoder reranking**, grounded **Gemini** answers with inline citations, **FastAPI REST APIs**, **per-user authentication & document ACL isolation**, and a **dynamic RAG evaluation framework**.

---

## Problem Statement

General-purpose LLMs cannot safely answer questions about private, multi-format documents (PDFs, Word docs, spreadsheets, slide decks) without risking hallucinations, leaking data across users, or failing on exact technical keywords. This project upgrades a single-file prototype into a modular, secure, measurable RAG platform suitable for real-world deployment and technical interviews.

---

## Key Features

- **Multi-Format Document Ingestion (6 Formats):** Supports **PDF** (`pypdf`), **DOCX** (`python-docx`), **TXT**, **CSV** (`pandas`), **XLSX** (`openpyxl`), and **PPTX** (`python-pptx`) while preserving page, heading, sheet, slide, speaker-note, and row-range metadata.
- **Hybrid Retrieval & RRF Fusion:** Combines dense semantic search (`all-MiniLM-L6-v2` + ChromaDB) with technical-term-aware `BM25Okapi` keyword search using Reciprocal Rank Fusion (`k = 60`).
- **Cross-Encoder Reranking:** Re-scores top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` while preserving stable chunk IDs and metadata.
- **Query Rewriting, Multi-Query & Query Expansion:** History-aware follow-up rewriting (skipping LLM calls on Turn 1), multi-query RRF fusion, and standalone synonym query expansion.
- **Grounded Generation & Security:** Inline `[Source N]` citations, prompt-injection delimiter isolation (`<document_context>`), whole-chunk context budget management, `tenacity` retries, and deterministic refusal when evidence is insufficient.
- **FastAPI Backend + Streamlit UI:** Clean service layer powering `/health`, `/auth/*`, `/documents/*`, and `/query` with Pydantic validation and Swagger `/docs`, plus a Streamlit UI supporting both Direct and FastAPI modes.
- **Enterprise Access Control & Observability:** SQLite + `bcrypt` user accounts, HMAC-signed bearer tokens (`itsdangerous`), strict backend `owner_id` ACL isolation, pagination, TTL query caching, and structured JSON logging with `X-Request-ID` tracing.
- **Dynamic Evaluation & Automated Testing:** Ground-truth benchmark suite (`evaluation/golden_dataset.json`) and an isolated `pytest` test suite (`11 passed`).

---

## System Architecture

```mermaid
flowchart LR
    User["User (Streamlit UI / HTTP Client)"] -->|Bearer Token| API["FastAPI REST API (backend/api/main.py)"]
    API --> Auth["Auth & ACL (bcrypt + itsdangerous)"]
    API --> Service["RAG Service Layer (backend/services/rag_service.py)"]
    Service --> Cache["TTL Query Cache"]
    Service --> Ingest["Multi-Format Ingestion (PDF/DOCX/TXT/CSV/XLSX/PPTX)"]
    Ingest --> Embed["SentenceTransformer (all-MiniLM-L6-v2)"]
    Embed --> Chroma["ChromaDB Persistent Store"]
    Service --> Ret["Retrieval Pipeline (Vector + BM25 + RRF + Multi-Query)"]
    Ret --> Chroma
    Ret --> Rerank["Cross-Encoder (ms-marco-MiniLM-L-6-v2)"]
    Rerank --> Context["Context Builder & Injection Escaping"]
    Context --> LLM["Google Gemini (google-genai)"]
```

### RAG Query Workflow

1. **Authenticate & Authorize:** Verify Bearer token and enforce `owner_id` document ACL before touching vectors.
2. **Query Rewrite:** Rewrite follow-up questions using bounded chat history (skipped automatically when history is empty).
3. **Hybrid Retrieval:** Fetch semantic vector candidates (`ChromaDB`) + exact keyword candidates (`BM25Okapi`) and fuse rankings via RRF.
4. **Cross-Encoder Reranking:** Re-score fused candidates against the original query and apply optional relevance thresholds.
5. **Context Assembly & Guardrails:** Deduplicate chunks, escape nested XML tags, enforce `MAX_CONTEXT_CHARS` on chunk boundaries, and inject `[Source N]` tags.
6. **Grounded Answer & Citations:** Call Gemini with strict grounding rules and return the answer, token/latency metrics, and exact source citations.

---

## Technology Stack

| Layer | Technology |
|---|---|
| **Frontend** | Streamlit (`1.64.0`) |
| **REST API** | FastAPI (`0.168.3`), Uvicorn (`0.53.0`), Pydantic (`2.13.5`), HTTPX (`0.28.1`) |
| **Embeddings & Reranker** | Sentence-Transformers (`6.0.1`) — `all-MiniLM-L6-v2` (384-dim) & `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Vector Database** | ChromaDB (`1.5.9`, persistent storage) |
| **Keyword Retrieval** | `rank-bm25` (`0.2.2`, `BM25Okapi`) |
| **LLM** | Google Gemini via `google-genai` (`2.24.0`), `tenacity` (`9.1.4`) |
| **Document Parsing** | `pypdf`, `python-docx`, `pandas`, `openpyxl`, `python-pptx` |
| **Auth & Security** | `bcrypt`, `itsdangerous`, SQLite |
| **Testing & Packaging** | `pytest` (`9.2.0`), Docker, Docker Compose |

---

## Repository Structure

```text
ragproject/
├── app.py                          # Streamlit frontend (Direct & FastAPI modes)
├── backend/
│   ├── config.py                   # Centralized env configuration
│   ├── models.py                   # Shared dataclasses
│   ├── api/                        # FastAPI routes, Pydantic schemas, dependencies
│   ├── api_client.py               # HTTP client used by Streamlit in API mode
│   ├── database/                   # Lazy embedding loader & ChromaDB ACL helpers
│   ├── evaluation/                 # Dynamic RAG evaluation engine
│   ├── generation/                 # Context builder, prompts, query rewriting, Gemini client
│   ├── ingestion/                  # Multi-format extractors, chunkers, unified processor
│   ├── observability/              # Structured JSON logger & request_id context
│   ├── security/                   # SQLite UserStore, bcrypt, signed bearer tokens
│   ├── retrieval/                  # Vector, BM25, Hybrid RRF, Multi-Query, Reranker, Pipeline
│   └── services/                   # RAG orchestration & TTL query cache
├── evaluation/
│   ├── golden_dataset.json         # Ground-truth dataset (12 answerable + 5 unanswerable)
│   ├── EVALUATION_REPORT.md        # Generated evaluation summary
│   └── evaluation_results.json     # Raw measured metrics
├── tests/                          # Isolated pytest suite (11 tests)
├── docs/
│   └── TECHNICAL_DECISIONS.md      # Design rationale, resume bullets, interview Q&A
├── data/                           # Local sample documents (gitignored)
├── chroma_db/                      # Persistent vector database (gitignored)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── PROJECT_AUDIT.md
```

---

## Installation & Setup

### 1. Local Python Setup

```powershell
# Clone repository and move into project directory
cd ragproject

# Create and activate virtual environment (Windows PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install pinned dependencies
pip install -r requirements.txt

# Configure environment variables (NEVER commit .env)
Copy-Item .env.example .env
```

Edit `.env` and set your `GEMINI_API_KEY` and a strong `AUTH_SECRET_KEY`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### 2. Run Locally

**Option A — Streamlit Standalone (Direct Backend Mode):**

```powershell
streamlit run app.py
```

**Option B — Decoupled FastAPI + Streamlit (Recommended Production Pattern):**

Terminal 1 (FastAPI + Swagger UI at `http://127.0.0.1:8000/docs`):

```powershell
uvicorn backend.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (Streamlit connected via sidebar toggle or `API_BASE_URL=http://127.0.0.1:8000`):

```powershell
streamlit run app.py
```

### 3. Docker Deployment

```bash
# Ensure .env exists with GEMINI_API_KEY and AUTH_SECRET_KEY
docker compose up --build -d
```

- **FastAPI Swagger Docs:** `http://localhost:8000/docs`
- **Streamlit UI:** `http://localhost:8501`
- Persistent data (`chroma_db`, uploaded files, and `users.db`) is stored in the Docker volume `rag_storage` mounted at `/app/storage`.

> **Public Deployment Note:** Ready to deploy on Render, Railway, or a cloud VM with Docker + a persistent disk mounted to `/app/storage`. *(Add your hosted URL and UI screenshots here after deploying.)*

---

## API Overview

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/health` | No | Vector DB & model readiness check |
| `POST` | `/auth/register` | No | Register account, return Bearer token |
| `POST` | `/auth/login` | No | Authenticate and return Bearer token |
| `GET` | `/auth/me` | Bearer | Current user profile |
| `GET` | `/documents?limit=20&offset=0` | Bearer | Paginated authorized documents |
| `POST` | `/documents/upload` | Bearer | Upload & index PDF/DOCX/TXT/CSV/XLSX/PPTX |
| `DELETE` | `/documents/{document_id}` | Bearer | Delete owned document & vectors |
| `POST` | `/query` | Bearer | Retrieve, rerank, and answer with citations |

---

## Evaluation Methodology & Measured Results

Evaluated dynamically via `python -m backend.evaluation.evaluate --with-llm` on [golden_dataset.json](file:///c:/Users/kandu/ragproject/evaluation/golden_dataset.json) (12 answerable questions across exact-keyword, semantic, and multi-turn follow-up categories + 5 unanswerable questions on `Module-3-ML.pdf` and `cloud_computing_test.pdf`). Full output in [EVALUATION_REPORT.md](file:///c:/Users/kandu/ragproject/evaluation/EVALUATION_REPORT.md).

### Retrieval Pipeline Comparison

| Pipeline | Hit@1 | Hit@3 | Hit@5 | P@3 | R@3 | MRR | Fact@3 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector Baseline | 100.0% | 100.0% | 100.0% | 0.389 | 0.903 | 1.000 | 94.4% | 103.9 |
| BM25 Keyword | 66.7% | 91.7% | 91.7% | 0.361 | 0.806 | 0.764 | 86.1% | 26.8 |
| Hybrid Union | 100.0% | 100.0% | 100.0% | 0.389 | 0.903 | 1.000 | 94.4% | 115.6 |
| Hybrid + RRF | 91.7% | 100.0% | 100.0% | 0.417 | 0.931 | 0.944 | 88.9% | 121.8 |
| **Hybrid + RRF + Reranking** | 91.7% | 100.0% | 100.0% | **0.444** | **0.972** | 0.958 | **94.4%** | 702.8 |
| Multi-Query + RRF + Reranking | 91.7% | 100.0% | 100.0% | 0.444 | 0.972 | 0.958 | 94.4% | 2824.1 |
| Query Expansion + RRF + Reranking | 91.7% | 100.0% | 100.0% | 0.444 | 0.972 | 0.958 | 94.4% | 3890.9 |

### Unanswerables, Chunking & Live Generation Quality

- **Unanswerable Guard (5 questions):** Distance threshold (`1.5`) alone rejected `20.0%` (1/5), while end-to-end grounded LLM refusal achieved **`100.0%` (5/5)**.
- **Chunking Strategy Comparison (Isolated Temp DB):**
  - Fixed-Size (`500 chars, 50 overlap`): `39` chunks, avg `479.4` chars, Hit@1 `83.3%`, Hit@3 `100.0%`, MRR `0.903`
  - **Sentence-Aware (`500 chars, 1-sent overlap`):** `52` chunks, avg `430.0` chars, **Hit@1 `91.7%`**, Hit@3 `100.0%`, **MRR `0.958`**
  - Section-Aware + Overlap: `78` chunks, avg `231.8` chars, Hit@1 `83.3%`, Hit@3 `100.0%`, MRR `0.917`
- **Live Generation & LLM-as-Judge Quality (12 questions):**
  - Fact Recall: `1.0` | Faithfulness: `1.0` | Answer Relevance: `1.0` | Context Relevance: `0.9792` | Answer Correctness: `0.9833`
  - Mean LLM Latency: `2422.24 ms` | Mean Total Tokens: `516.9`

### Automated Test Suite

```powershell
pytest -v
```

Latest verified run: **`11 passed in 9.90s`** covering multi-format ingestion, edge cases, RRF/BM25/reranking, prompt-injection defense, auth, cross-user ACL isolation, and E2E FastAPI workflows.

---

## Future Improvements

- Asynchronous background ingestion queue for very large batch uploads.
- Parent-child / hierarchical chunking for long technical manuals.
- Streaming token responses over Server-Sent Events (SSE) in FastAPI and Streamlit.
- Dedicated PDF OCR fallback (`pytesseract`) for scanned image-only PDFs.
