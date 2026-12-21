# Technical Decisions, Resume Guide & Interview Prep

## 1. Key Engineering & Architectural Decisions

### Why Keep `all-MiniLM-L6-v2` (384-dim) and ChromaDB?
- **Decision:** Preserved `all-MiniLM-L6-v2` (384 dimensions) and centralized it behind a lazy `@lru_cache` singleton in `backend/database/embeddings.py`.
- **Why:** Silently switching embedding models breaks existing vector indices (dimension/space mismatch). Lazy loading prevents every helper import from re-loading PyTorch weights into RAM.

### Why Hybrid Search + Reciprocal Rank Fusion (`k = 60`)?
- **Decision:** Combined dense vector search (`ChromaDB`) with `BM25Okapi` keyword search using:
  $$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}, \quad k = 60$$
- **Why:** Raw cosine/L2 distances and BM25 scores live on incompatible numerical scales. RRF relies strictly on rank positions, and `k = 60` (Cormack et al., 2009) prevents noisy rank-1 outliers from dominating consensus results. On our benchmark, `Hybrid + RRF + Reranking` increased `Precision@3` from `0.389` to `0.444` and `Recall@3` from `0.903` to `0.972`.

### Why Fix BM25 Tiny-Corpus Negative IDF?
- **Decision:** Added an overlap-aware positive tie-breaker in `backend/retrieval/keyword_search.py` when `BM25Okapi` produces `<= 0` scores on 1–2 chunk filtered documents.
- **Why:** Robertson–Sparck Jones IDF (`ln((N - df + 0.5)/(df + 0.5))`) goes negative whenever `df >= N/2`. Caught by automated `pytest` testing and fixed without breaking standard multi-chunk IDF weighting.

### Why Cross-Encoder Reranking with Object Preservation?
- **Decision:** Rerank top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` directly over `RetrievedChunk` objects (`rerank_chunks`).
- **Why:** Bi-encoders encode query and document independently; Cross-Encoders attend jointly over `[query, chunk]` pairs for higher precision (`P@3 = 0.444`). Passing `RetrievedChunk` objects eliminates the legacy bug where identical text strings matched back to the wrong page/metadata.

### Why `Hybrid + RRF + Reranking` Over `Multi-Query` as the Default?
- **Decision:** Implemented Multi-Query and Query Expansion as selectable modes, keeping `Hybrid + RRF + Reranking` as default.
- **Why:** Live evaluation showed Multi-Query (`2824.1 ms`) and Query Expansion (`3890.9 ms`) matched `Hybrid + RRF + Reranking` (`702.8 ms`) in `P@3` (`0.444`) and `R@3` (`0.972`) while costing 4×–5.5× higher latency and extra LLM API calls.

### Why Multi-Layer Defense for Unanswerables & Prompt Injection?
- **Decision:** Combined distance thresholds, optional rerank-score cutoffs, `<document_context>` XML delimiter isolation + tag neutralization, and strict refusal instructions.
- **Why:** Evaluation proved distance threshold (`1.5`) alone only rejected `20%` (1/5) of out-of-scope domain questions, whereas adding grounded prompt rules reached `100%` (5/5) refusal.

### Why Per-User `owner_id` Namespacing & Backend ACLs?
- **Decision:** Added SQLite + `bcrypt` accounts, `itsdangerous` signed tokens, `owner_id` metadata + `{owner_id}__{doc}_{idx}` chunk IDs, and `check_document_access()`.
- **Why:** Enforcing ACLs only in Streamlit leaves the API vulnerable. Backend enforcement returns `401`/`403` and prevents filename collisions across tenants.

---

## 2. Resume-Ready Project Description

**Smart Document Q&A RAG Platform** | *Python, FastAPI, Streamlit, ChromaDB, Sentence-Transformers, BM25, Gemini API, Docker*
- Architected a modular, multi-tenant RAG platform supporting 6 document formats (PDF, DOCX, TXT, CSV, XLSX, PPTX) with structure-aware metadata preservation and SHA-256 deduplication.
- Engineered a Hybrid Retrieval + Reciprocal Rank Fusion (`k=60`) + Cross-Encoder reranking pipeline, improving `Precision@3` (`0.389 -> 0.444`) and `Recall@3` (`0.903 -> 0.972`) over the vector baseline at ~4× lower latency than multi-query retrieval.
- Built a FastAPI service with `bcrypt` authentication, signed bearer tokens, backend per-user document ACL isolation, TTL caching, structured JSON request tracing, and a `100%` grounded refusal rate on unanswerable queries; verified with an isolated `pytest` suite (`11/11` passing) and containerized via Docker Compose.

---

## 3. Technical Placement Interview Q&A

1. **Why use Hybrid Search (Vector + BM25) instead of Vector Search alone?**
   Dense embeddings capture semantic paraphrases well (e.g., *"buying physical hardware"* vs. *"maintain physical servers"*), while BM25 excels at exact acronyms, identifiers, and rare technical tokens (`IaaS`, `DBSCAN`, `Eps`, `C++`). Combining both avoids blind spots.

2. **How does Reciprocal Rank Fusion (RRF) work and why `k = 60`?**
   RRF sums `1 / (k + rank_i(d))` across rankers. Because it uses ranks rather than raw scores, it doesn't require normalizing cosine distances against unbounded BM25 scores. A smoothing constant `k = 60` gives balanced weight across top ranks so consensus hits beat single-retriever spikes.

3. **What is the difference between a Bi-Encoder and a Cross-Encoder?**
   A Bi-Encoder (`all-MiniLM-L6-v2`) embeds query and chunk separately so vectors can be pre-indexed in ChromaDB for fast approximate nearest-neighbor search. A Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) feeds `[query, chunk]` together through transformer self-attention — too slow to run on the whole database, ideal for reranking the top 5–10 candidates.

4. **How did you evaluate your RAG system without relying on guesswork?**
   We built a ground-truth dataset (`evaluation/golden_dataset.json`) mapped to exact stored chunk IDs and expected facts across keyword, semantic, follow-up, and unanswerable categories, measuring `Hit@K`, `Precision@K`, `Recall@K`, `MRR`, latency, unanswerable refusal, chunking variants, and LLM-as-judge faithfulness/relevance dynamically.

5. **How do you prevent prompt injection and cross-user data leakage?**
   Document text is sanitized to strip `<document_context>` breakout tags and wrapped as untrusted data with explicit ignore-embedded-instructions rules. Access control is enforced in the backend (`HTTPBearer` auth + `owner_id` ChromaDB/BM25 filtering + `403` ownership checks), never just hidden in the UI.
