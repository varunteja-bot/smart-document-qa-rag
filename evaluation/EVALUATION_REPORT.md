# RAG Evaluation Report

- **Dataset:** `evaluation\golden_dataset.json` (12 answerable, 5 unanswerable)
- **Mode:** `live_llm`

## 1. Retrieval Pipeline Comparison

| Pipeline | Hit@1 | Hit@3 | Hit@5 | P@3 | R@3 | MRR | Fact@3 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector Baseline | 100.0% | 100.0% | 100.0% | 0.389 | 0.903 | 1.000 | 94.4% | 103.9 |
| BM25 Keyword | 66.7% | 91.7% | 91.7% | 0.361 | 0.806 | 0.764 | 86.1% | 26.8 |
| Hybrid Union | 100.0% | 100.0% | 100.0% | 0.389 | 0.903 | 1.000 | 94.4% | 115.6 |
| Hybrid + RRF | 91.7% | 100.0% | 100.0% | 0.417 | 0.931 | 0.944 | 88.9% | 121.8 |
| Hybrid + RRF + Reranking | 91.7% | 100.0% | 100.0% | 0.444 | 0.972 | 0.958 | 94.4% | 702.8 |
| Multi-Query + RRF + Reranking | 91.7% | 100.0% | 100.0% | 0.444 | 0.972 | 0.958 | 94.4% | 2824.1 |
| Query Expansion + RRF + Reranking | 91.7% | 100.0% | 100.0% | 0.444 | 0.972 | 0.958 | 94.4% | 3890.9 |

## 2. Unanswerable Questions Guard

- **Distance threshold:** `1.5`
- **Threshold rejection rate:** `20.0%` (1/5)
- **End-to-end LLM refusal rate:** `100.0%`

## 3. Chunking Strategy Comparison (Isolated Temp DB)

| Strategy | Chunks | Avg Chars | Hit@1 | Hit@3 | MRR |
|---|---:|---:|---:|---:|---:|
| Fixed-Size (500 chars, 50 overlap) | 39 | 479.4 | 83.3% | 100.0% | 0.903 |
| Sentence-Aware (500 chars, 1-sent overlap) | 52 | 430.0 | 91.7% | 100.0% | 0.958 |
| Section-Aware + Overlap (Default) | 78 | 231.8 | 83.3% | 100.0% | 0.917 |

## 4. Generation & Answer Quality (Live LLM)

- **Fact Recall:** 1.0
- **Faithfulness (Judge):** 1.0
- **Answer Relevance (Judge):** 1.0
- **Context Relevance (Judge):** 0.9792
- **Answer Correctness (Judge):** 0.9833
- **Mean LLM Latency:** 2422.24 ms
- **Mean Total Tokens:** 516.9
