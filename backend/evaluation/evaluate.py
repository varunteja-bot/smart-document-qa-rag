"""Dynamic RAG evaluation suite for retrieval, chunking, unanswerables, and answers.

Calculates Hit@K, Precision@K, Recall@K, MRR, and latency dynamically across
retrieval pipelines without any hardcoded numbers. Supports both offline
retrieval/chunking benchmarking and live Gemini LLM answer + judge evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.api.models.Collection import Collection

from backend import config
from backend.database.chroma_client import get_collection
from backend.database.embeddings import embed_texts
from backend.generation.context import build_context
from backend.generation.llm import LLMServiceError, generate_answer_result, generate_text
from backend.generation.prompts import REFUSAL_MESSAGE
from backend.generation.query_rewriting import rewrite_query
from backend.ingestion.chunking import (
    chunk_units,
    fixed_size_chunk_units,
    sentence_aware_chunk_units,
)
from backend.ingestion.extractors import extract_document
from backend.models import DocumentChunk, RetrievedChunk
from backend.retrieval.pipeline import retrieve_documents
from backend.retrieval.vector_search import vector_search

DEFAULT_DATASET_PATH = config.BASE_DIR / "evaluation" / "golden_dataset.json"
DEFAULT_JSON_REPORT = config.BASE_DIR / "evaluation" / "evaluation_results.json"
DEFAULT_MD_REPORT = config.BASE_DIR / "evaluation" / "EVALUATION_REPORT.md"


@dataclass
class RetrievalSummary:
    pipeline: str
    questions_evaluated: int
    hit_at_1: float
    hit_at_3: float
    hit_at_5: float
    precision_at_3: float
    recall_at_3: float
    precision_at_5: float
    recall_at_5: float
    mrr: float
    mean_latency_ms: float
    fact_coverage_at_3: float


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(retrieved_ids[:k])
    if not top:
        return 0.0
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(k)


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for cid in top if cid in relevant_ids)
    return hits / float(len(relevant_ids))


def hit_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    return 1.0 if any(cid in relevant_ids for cid in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: set[str]) -> float:
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return 1.0 / float(rank)
    return 0.0


def compute_fact_coverage(chunks: Sequence[RetrievedChunk], expected_facts: Sequence[str]) -> float:
    """Measure fraction of expected factual phrases present in retrieved text."""
    if not expected_facts:
        return 0.0
    combined = " ".join(c.text.lower() for c in chunks)
    matched = sum(1 for fact in expected_facts if fact.lower() in combined)
    return matched / float(len(expected_facts))


def load_dataset(path: Path = DEFAULT_DATASET_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_retrieval_pipeline(
    pipeline_label: str,
    mode: str,
    use_reranker: bool,
    questions: Sequence[dict[str, Any]],
    use_llm_rewrite: bool = False,
    top_k_candidates: int = 10,
    final_k: int = 5,
    distance_threshold: float = 2.0,
    collection: Collection | None = None,
) -> RetrievalSummary:
    """Evaluate one retrieval strategy over `questions` and return averaged metrics."""
    col = collection or get_collection()

    hit1_scores: list[float] = []
    hit3_scores: list[float] = []
    hit5_scores: list[float] = []
    p3_scores: list[float] = []
    r3_scores: list[float] = []
    p5_scores: list[float] = []
    r5_scores: list[float] = []
    mrr_scores: list[float] = []
    latencies: list[float] = []
    fact_scores: list[float] = []

    for item in questions:
        query = item["question"]
        if item.get("category") == "follow_up":
            if use_llm_rewrite:
                query = rewrite_query(query, item.get("chat_history") or [])
            elif item.get("standalone_reference"):
                # In offline mode, keep explicit record of standalone query for follow-ups
                # when testing retrieval without an LLM call.
                query = item["standalone_reference"]

        relevant = set(item["relevant_chunk_ids"])
        out = retrieve_documents(
            query=query,
            mode=mode,
            top_k=top_k_candidates,
            final_k=final_k,
            use_reranker=use_reranker,
            distance_threshold=distance_threshold,
            collection=col,
        )
        retrieved_ids = [chunk.chunk_id for chunk in out.chunks]

        hit1_scores.append(hit_at_k(retrieved_ids, relevant, 1))
        hit3_scores.append(hit_at_k(retrieved_ids, relevant, 3))
        hit5_scores.append(hit_at_k(retrieved_ids, relevant, 5))
        p3_scores.append(precision_at_k(retrieved_ids, relevant, 3))
        r3_scores.append(recall_at_k(retrieved_ids, relevant, 3))
        p5_scores.append(precision_at_k(retrieved_ids, relevant, 5))
        r5_scores.append(recall_at_k(retrieved_ids, relevant, 5))
        mrr_scores.append(reciprocal_rank(retrieved_ids, relevant))
        latencies.append(out.latency_ms)
        fact_scores.append(compute_fact_coverage(out.chunks[:3], item.get("expected_facts") or []))

    n = max(1, len(questions))
    return RetrievalSummary(
        pipeline=pipeline_label,
        questions_evaluated=len(questions),
        hit_at_1=sum(hit1_scores) / n,
        hit_at_3=sum(hit3_scores) / n,
        hit_at_5=sum(hit5_scores) / n,
        precision_at_3=sum(p3_scores) / n,
        recall_at_3=sum(r3_scores) / n,
        precision_at_5=sum(p5_scores) / n,
        recall_at_5=sum(r5_scores) / n,
        mrr=sum(mrr_scores) / n,
        mean_latency_ms=sum(latencies) / n,
        fact_coverage_at_3=sum(fact_scores) / n,
    )


def evaluate_unanswerables(
    unanswerable_items: Sequence[dict[str, Any]],
    distance_threshold: float | None = None,
    with_llm: bool = False,
    collection: Collection | None = None,
) -> dict[str, Any]:
    """Check how effectively retrieval threshold + generation refuse unanswerables."""
    threshold = distance_threshold if distance_threshold is not None else config.DISTANCE_THRESHOLD
    col = collection or get_collection()

    rejected_by_threshold = 0
    end_to_end_refused = 0
    details: list[dict[str, Any]] = []

    for item in unanswerable_items:
        q = item["question"]
        # Query without threshold cutoff first to inspect closest semantic distance.
        unfiltered = vector_search(q, top_k=3, distance_threshold=999.0, collection=col)
        closest_dist = unfiltered[0].distance if unfiltered else None
        passed = [c for c in unfiltered if c.distance is not None and c.distance <= threshold]
        threshold_rejected = len(passed) == 0
        if threshold_rejected:
            rejected_by_threshold += 1

        llm_refused: bool | None = None
        if with_llm:
            if threshold_rejected:
                llm_refused = True
                end_to_end_refused += 1
            else:
                ctx, _ = build_context(passed, max_chars=config.MAX_CONTEXT_CHARS)
                try:
                    resp = generate_answer_result(q, ctx)
                    llm_refused = resp.refused or (REFUSAL_MESSAGE.lower() in resp.text.lower())
                except (LLMServiceError, ConnectionError):
                    llm_refused = None
                if llm_refused:
                    end_to_end_refused += 1

        details.append(
            {
                "id": item["id"],
                "question": q,
                "closest_distance": round(closest_dist, 4) if closest_dist is not None else None,
                "threshold_rejected": threshold_rejected,
                "llm_refused": llm_refused,
            }
        )

    total = max(1, len(unanswerable_items))
    return {
        "total": len(unanswerable_items),
        "distance_threshold": threshold,
        "threshold_rejection_rate": rejected_by_threshold / total,
        "end_to_end_refusal_rate": (end_to_end_refused / total) if with_llm else None,
        "details": details,
    }


def _judge_answer_with_llm(
    question: str,
    context: str,
    expected_answer: str,
    generated_answer: str,
) -> dict[str, float] | None:
    """Use Gemini as an automated judge for faithfulness, relevance, and correctness."""
    judge_prompt = (
        "Score the RAG system output strictly from 0.0 to 1.0 on four criteria.\n"
        "Return ONLY valid JSON with keys: faithfulness, answer_relevance, "
        "context_relevance, answer_correctness.\n\n"
        f"Question: {question}\n"
        f"Expected Answer: {expected_answer}\n"
        f"Retrieved Context:\n{context[:3000]}\n\n"
        f"Generated Answer: {generated_answer}\n"
    )
    try:
        raw = generate_text(judge_prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        parsed = json.loads(match.group(0))
        keys = ("faithfulness", "answer_relevance", "context_relevance", "answer_correctness")
        return {k: max(0.0, min(1.0, float(parsed[k]))) for k in keys if k in parsed}
    except Exception:
        return None


def evaluate_generation_quality(
    questions: Sequence[dict[str, Any]],
    collection: Collection | None = None,
) -> dict[str, Any]:
    """Evaluate end-to-end grounded answer generation and LLM-as-judge metrics."""
    col = collection or get_collection()
    faithfulness_scores: list[float] = []
    ans_rel_scores: list[float] = []
    ctx_rel_scores: list[float] = []
    correctness_scores: list[float] = []
    fact_recalls: list[float] = []
    latencies: list[float] = []
    tokens_used: list[int] = []

    for item in questions:
        query = item["question"]
        if item.get("category") == "follow_up":
            query = rewrite_query(query, item.get("chat_history") or [])

        retrieval_out = retrieve_documents(
            query=query,
            mode="hybrid_rrf",
            top_k=config.DEFAULT_TOP_K,
            final_k=config.DEFAULT_FINAL_K,
            use_reranker=True,
            collection=col,
        )
        ctx, _ = build_context(retrieval_out.chunks)
        resp = generate_answer_result(item["question"], ctx, chat_history=item.get("chat_history"))
        latencies.append(resp.latency_ms)
        if resp.total_tokens is not None:
            tokens_used.append(resp.total_tokens)

        facts = item.get("expected_facts") or []
        if facts:
            matched = sum(1 for f in facts if f.lower() in resp.text.lower())
            fact_recalls.append(matched / float(len(facts)))

        scores = _judge_answer_with_llm(
            question=item["question"],
            context=ctx,
            expected_answer=item["expected_answer"],
            generated_answer=resp.text,
        )
        if scores:
            if "faithfulness" in scores:
                faithfulness_scores.append(scores["faithfulness"])
            if "answer_relevance" in scores:
                ans_rel_scores.append(scores["answer_relevance"])
            if "context_relevance" in scores:
                ctx_rel_scores.append(scores["context_relevance"])
            if "answer_correctness" in scores:
                correctness_scores.append(scores["answer_correctness"])

    def _avg(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "questions_evaluated": len(questions),
        "answer_fact_recall": _avg(fact_recalls),
        "faithfulness": _avg(faithfulness_scores),
        "answer_relevance": _avg(ans_rel_scores),
        "context_relevance": _avg(ctx_rel_scores),
        "answer_correctness": _avg(correctness_scores),
        "mean_llm_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "mean_total_tokens": round(sum(tokens_used) / len(tokens_used), 1) if tokens_used else None,
    }


def evaluate_chunking_strategies(
    questions: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compare Fixed, Sentence-Aware, and Section-Aware chunking in a temp DB."""
    source_files = [
        config.DATA_DIR / "Module-3-ML.pdf",
        config.DATA_DIR / "cloud_computing_test.pdf",
    ]
    extracted_docs = [
        (path.name, f"data/{path.name}", extract_document(path))
        for path in source_files
        if path.is_file()
    ]
    if not extracted_docs:
        return []

    strategies = [
        ("Fixed-Size (500 chars, 50 overlap)", fixed_size_chunk_units),
        ("Sentence-Aware (500 chars, 1-sent overlap)", sentence_aware_chunk_units),
        ("Section-Aware + Overlap (Default)", chunk_units),
    ]

    tmp_dir = Path(tempfile.mkdtemp(prefix="rag_chunk_eval_"))
    results: list[dict[str, Any]] = []
    try:
        client = chromadb.PersistentClient(path=str(tmp_dir))
        for idx, (label, chunk_fn) in enumerate(strategies):
            col = client.get_or_create_collection(name=f"chunk_eval_{idx}")
            all_chunks: list[DocumentChunk] = []
            for doc_id, source, units in extracted_docs:
                all_chunks.extend(chunk_fn(units, document_id=doc_id, source=source))

            embeddings = embed_texts([c.text for c in all_chunks])
            col.upsert(
                ids=[c.chunk_id for c in all_chunks],
                documents=[c.text for c in all_chunks],
                embeddings=embeddings,
                metadatas=[c.metadata for c in all_chunks],
            )

            hit1 = 0
            hit3 = 0
            mrr_sum = 0.0
            evaluated = 0
            for item in questions:
                facts = item.get("expected_facts") or []
                if not facts:
                    continue
                evaluated += 1
                q = item.get("standalone_reference") or item["question"]
                out = retrieve_documents(
                    query=q,
                    mode="hybrid_rrf",
                    top_k=5,
                    final_k=3,
                    use_reranker=True,
                    distance_threshold=2.0,
                    collection=col,
                )
                first_hit = None
                for rank, chunk in enumerate(out.chunks, start=1):
                    lower = chunk.text.lower()
                    # Match chunk if at least half of the expected facts appear in it.
                    matches = sum(1 for f in facts if f.lower() in lower)
                    if matches >= max(1, len(facts) // 2):
                        first_hit = rank
                        break
                if first_hit == 1:
                    hit1 += 1
                if first_hit is not None and first_hit <= 3:
                    hit3 += 1
                if first_hit is not None:
                    mrr_sum += 1.0 / first_hit

            avg_len = sum(len(c.text) for c in all_chunks) / max(1, len(all_chunks))
            n = max(1, evaluated)
            results.append(
                {
                    "strategy": label,
                    "total_chunks": len(all_chunks),
                    "avg_chunk_chars": round(avg_len, 1),
                    "hit_at_1": round(hit1 / n, 4),
                    "hit_at_3": round(hit3 / n, 4),
                    "mrr": round(mrr_sum / n, 4),
                }
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return results


def format_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown comparison report from measured results."""
    lines = [
        "# RAG Evaluation Report",
        "",
        f"- **Dataset:** `{report['dataset']}` ({report['answerable_count']} answerable, "
        f"{report['unanswerable_count']} unanswerable)",
        f"- **Mode:** `{report['evaluation_mode']}`",
        "",
        "## 1. Retrieval Pipeline Comparison",
        "",
        "| Pipeline | Hit@1 | Hit@3 | Hit@5 | P@3 | R@3 | MRR | Fact@3 | Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["retrieval_results"]:
        lines.append(
            f"| {row['pipeline']} | {row['hit_at_1']*100:.1f}% | {row['hit_at_3']*100:.1f}% | "
            f"{row['hit_at_5']*100:.1f}% | {row['precision_at_3']:.3f} | {row['recall_at_3']:.3f} | "
            f"{row['mrr']:.3f} | {row['fact_coverage_at_3']*100:.1f}% | {row['mean_latency_ms']:.1f} |"
        )

    if report.get("skipped_pipelines"):
        lines.append("")
        lines.append("**Skipped (offline mode):** " + ", ".join(report["skipped_pipelines"]))

    unans = report["unanswerable_results"]
    lines.extend(
        [
            "",
            "## 2. Unanswerable Questions Guard",
            "",
            f"- **Distance threshold:** `{unans['distance_threshold']}`",
            f"- **Threshold rejection rate:** `{unans['threshold_rejection_rate']*100:.1f}%` "
            f"({sum(1 for d in unans['details'] if d['threshold_rejected'])}/{unans['total']})",
        ]
    )
    if unans.get("end_to_end_refusal_rate") is not None:
        lines.append(
            f"- **End-to-end LLM refusal rate:** `{unans['end_to_end_refusal_rate']*100:.1f}%`"
        )

    if report.get("chunking_comparison"):
        lines.extend(
            [
                "",
                "## 3. Chunking Strategy Comparison (Isolated Temp DB)",
                "",
                "| Strategy | Chunks | Avg Chars | Hit@1 | Hit@3 | MRR |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in report["chunking_comparison"]:
            lines.append(
                f"| {row['strategy']} | {row['total_chunks']} | {row['avg_chunk_chars']} | "
                f"{row['hit_at_1']*100:.1f}% | {row['hit_at_3']*100:.1f}% | {row['mrr']:.3f} |"
            )

    if report.get("generation_results"):
        gen = report["generation_results"]
        lines.extend(
            [
                "",
                "## 4. Generation & Answer Quality (Live LLM)",
                "",
                f"- **Fact Recall:** {gen['answer_fact_recall']}",
                f"- **Faithfulness (Judge):** {gen['faithfulness']}",
                f"- **Answer Relevance (Judge):** {gen['answer_relevance']}",
                f"- **Context Relevance (Judge):** {gen['context_relevance']}",
                f"- **Answer Correctness (Judge):** {gen['answer_correctness']}",
                f"- **Mean LLM Latency:** {gen['mean_llm_latency_ms']} ms",
                f"- **Mean Total Tokens:** {gen['mean_total_tokens']}",
            ]
        )

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    with_llm: bool = False,
    include_chunking: bool = True,
    save_reports: bool = True,
) -> dict[str, Any]:
    """Execute the full RAG evaluation suite and optionally save JSON + MD reports."""
    # Warm up local models before timing pipelines so Vector Baseline is not
    # penalized by one-time model loading latency.
    from backend.database.embeddings import embed_query
    from backend.retrieval.reranking import get_reranker_model

    embed_query("warmup")
    get_reranker_model()

    dataset = load_dataset(dataset_path)
    answerable = dataset["answerable_questions"]
    unanswerable = dataset["unanswerable_questions"]

    pipelines: list[tuple[str, str, bool]] = [
        ("Vector Baseline", "vector", False),
        ("BM25 Keyword", "bm25", False),
        ("Hybrid Union", "hybrid_union", False),
        ("Hybrid + RRF", "hybrid_rrf", False),
        ("Hybrid + RRF + Reranking", "hybrid_rrf", True),
    ]

    retrieval_results: list[dict[str, Any]] = []
    skipped_pipelines: list[str] = []

    for label, mode, use_rr in pipelines:
        summary = evaluate_retrieval_pipeline(
            pipeline_label=label,
            mode=mode,
            use_reranker=use_rr,
            questions=answerable,
            use_llm_rewrite=with_llm,
        )
        retrieval_results.append(asdict(summary))

    if with_llm:
        for label, mode in [
            ("Multi-Query + RRF + Reranking", "multi_query"),
            ("Query Expansion + RRF + Reranking", "query_expansion"),
        ]:
            summary = evaluate_retrieval_pipeline(
                pipeline_label=label,
                mode=mode,
                use_reranker=True,
                questions=answerable,
                use_llm_rewrite=True,
            )
            retrieval_results.append(asdict(summary))
    else:
        skipped_pipelines.extend(
            ["Multi-Query + RRF + Reranking", "Query Expansion + RRF + Reranking"]
        )

    unanswerable_results = evaluate_unanswerables(
        unanswerable,
        distance_threshold=config.DISTANCE_THRESHOLD,
        with_llm=with_llm,
    )

    chunking_results = (
        evaluate_chunking_strategies(answerable) if include_chunking else []
    )
    generation_results = (
        evaluate_generation_quality(answerable) if with_llm else None
    )

    report: dict[str, Any] = {
        "dataset": str(dataset_path.relative_to(config.BASE_DIR)),
        "evaluation_mode": "live_llm" if with_llm else "offline_retrieval_and_chunking",
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "retrieval_results": retrieval_results,
        "skipped_pipelines": skipped_pipelines,
        "unanswerable_results": unanswerable_results,
        "chunking_comparison": chunking_results,
        "generation_results": generation_results,
    }

    if save_reports:
        DEFAULT_JSON_REPORT.parent.mkdir(parents=True, exist_ok=True)
        DEFAULT_JSON_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
        DEFAULT_MD_REPORT.write_text(format_markdown_report(report), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Smart Document Q&A RAG evaluation.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Include live Gemini calls (multi-query, query expansion, answer generation, LLM judge).",
    )
    parser.add_argument(
        "--skip-chunking",
        action="store_true",
        help="Skip the isolated temporary-DB chunking strategy benchmark.",
    )
    args = parser.parse_args()

    start = time.perf_counter()
    report = run_evaluation(
        with_llm=args.with_llm,
        include_chunking=not args.skip_chunking,
        save_reports=True,
    )
    elapsed = time.perf_counter() - start
    print(format_markdown_report(report))
    print(f"Completed in {elapsed:.1f}s. Saved to {DEFAULT_MD_REPORT}")


if __name__ == "__main__":
    main()
