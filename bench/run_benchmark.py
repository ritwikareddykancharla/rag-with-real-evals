"""Real benchmark runner for RAG With Real Evals.

Executes 100% real retrieval (BAAI/bge-small-en-v1.5 dense embeddings, Okapi BM25,
RRF fusion, Xenova/ms-marco-MiniLM-L-6-v2 cross-encoder reranker) and 100% live
Ragas evaluation via Hugging Face Inference Router:
  - Generator: meta-llama/Llama-3.1-8B-Instruct
  - Evaluator: Qwen/Qwen2.5-72B-Instruct

Outputs:
  - bench/results/results.json
  - bench/results/live_eval_traces.jsonl
  - ui/data/results.json
  - ui/data/traces.json

Usage:
    uv run python -m bench.run_benchmark
    uv run python -m bench.run_benchmark --retrieval-only
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_evals.api import load_jsonl_documents
from rag_evals.embeddings import DEFAULT_EMBED_MODEL, FastEmbedder
from rag_evals.generator import generate_grounded_answer
from rag_evals.llm import DEFAULT_HF_EVAL_MODEL, DEFAULT_HF_GEN_MODEL, HFRouterClient
from rag_evals.metrics import (
    RagasEvaluator,
    distractor_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    section_recall_at_k,
)
from rag_evals.models import ChunkerName, PipelineName
from rag_evals.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from rag_evals.retrieval import RetrievalEngine
from rag_evals.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "bench" / "dataset"
RESULTS_DIR = REPO_ROOT / "bench" / "results"
UI_DATA_DIR = REPO_ROOT / "ui" / "data"

CHUNKERS: list[ChunkerName] = ["fixed-256", "recursive-512", "section-aware-semantic"]
PIPELINES: list[PipelineName] = ["bm25", "vector", "hybrid", "hybrid_rerank"]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 3)


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def evaluate_retrieval_config(
    engine: RetrievalEngine,
    questions: list[dict[str, Any]],
    chunker: ChunkerName,
    pipeline: PipelineName,
    top_k: int = 5,
    penalize_deprecated: bool = False,
) -> dict[str, Any]:
    r1s, r3s, r5s, sr1s, sr5s, mrrs, ndcgs, d1s, d5s, lats = [], [], [], [], [], [], [], [], [], []
    by_cat: dict[str, dict[str, list[float]]] = {}

    for q in questions:
        res = engine.search(
            query=q["question"],
            chunker=chunker,
            pipeline=pipeline,
            top_k=top_k,
            penalize_deprecated=penalize_deprecated,
        )
        doc_ids = [h.doc_id for h in res.hits]
        rel = q["relevant_doc_ids"]
        sec = q["relevant_section"]

        r1 = recall_at_k(doc_ids, rel, 1)
        r3 = recall_at_k(doc_ids, rel, 3)
        r5 = recall_at_k(doc_ids, rel, 5)
        sr1 = section_recall_at_k(res.hits, rel, sec, 1)
        sr5 = section_recall_at_k(res.hits, rel, sec, 5)
        mrr = mrr_at_k(doc_ids, rel, 5)
        ndcg = ndcg_at_k(doc_ids, rel, 5)
        d1 = distractor_rate_at_k(res.hits, 1)
        d5 = distractor_rate_at_k(res.hits, 5)

        r1s.append(r1)
        r3s.append(r3)
        r5s.append(r5)
        sr1s.append(sr1)
        sr5s.append(sr5)
        mrrs.append(mrr)
        ndcgs.append(ndcg)
        d1s.append(d1)
        d5s.append(d5)
        lats.append(res.latency_ms)

        cat = q["category"]
        bucket = by_cat.setdefault(cat, {"r1": [], "r5": [], "mrr5": [], "ndcg5": [], "sr1": []})
        bucket["r1"].append(r1)
        bucket["r5"].append(r5)
        bucket["mrr5"].append(mrr)
        bucket["ndcg5"].append(ndcg)
        bucket["sr1"].append(sr1)

    chunks = engine.store.get_chunks(chunker)
    avg_tokens = round(statistics.mean(c.token_count for c in chunks), 1) if chunks else 0.0

    return {
        "chunker": chunker,
        "pipeline": pipeline,
        "penalize_deprecated": penalize_deprecated,
        "n_questions": len(questions),
        "chunk_count": len(chunks),
        "avg_tokens_per_chunk": avg_tokens,
        "recall_at_1": _mean(r1s),
        "recall_at_3": _mean(r3s),
        "recall_at_5": _mean(r5s),
        "section_recall_at_1": _mean(sr1s),
        "section_recall_at_5": _mean(sr5s),
        "mrr_at_5": _mean(mrrs),
        "ndcg_at_5": _mean(ndcgs),
        "distractor_at_1": _mean(d1s),
        "distractor_at_5": _mean(d5s),
        "latency_p50_ms": _percentile(lats, 50),
        "latency_p95_ms": _percentile(lats, 95),
        "by_category": {
            cat: {k: _mean(v) for k, v in vals.items()}
            for cat, vals in sorted(by_cat.items())
        },
    }


def _evaluate_one_live_question(
    q: dict[str, Any],
    base_hits: list[Any],
    sys_hits: list[Any],
    gen_model: str,
    eval_model: str,
    embedder: FastEmbedder,
) -> dict[str, Any]:
    """Run live HF Router generation + Ragas evaluation for both baseline and system on one query."""
    gen_llm = HFRouterClient(model=gen_model)
    eval_llm = HFRouterClient(model=eval_model)
    evaluator = RagasEvaluator(llm=eval_llm, embedder=embedder)
    try:
        # Baseline generation + live Ragas
        base_gen = generate_grounded_answer(q["question"], base_hits, gen_llm)
        base_ragas = evaluator.evaluate(q["question"], base_gen.text, base_hits)

        # System generation + live Ragas
        sys_gen = generate_grounded_answer(q["question"], sys_hits, gen_llm)
        sys_ragas = evaluator.evaluate(q["question"], sys_gen.text, sys_hits)

        rel = q["relevant_doc_ids"]
        sec = q["relevant_section"]

        def _pack_side(hits: list[Any], gen: Any, ragas: Any) -> dict[str, Any]:
            doc_ids = [h.doc_id for h in hits]
            return {
                "retrieved_hits": [
                    {
                        "rank": h.rank,
                        "chunk_id": h.chunk_id,
                        "doc_id": h.doc_id,
                        "section": h.section,
                        "status": h.status,
                        "score": h.score,
                        "bm25_score": h.bm25_score,
                        "vector_score": h.vector_score,
                        "rrf_score": h.rrf_score,
                        "rerank_score": h.rerank_score,
                        "text": h.text,
                    }
                    for h in hits
                ],
                "recall_at_1": recall_at_k(doc_ids, rel, 1),
                "recall_at_5": recall_at_k(doc_ids, rel, 5),
                "section_recall_at_1": section_recall_at_k(hits, rel, sec, 1),
                "mrr_at_5": mrr_at_k(doc_ids, rel, 5),
                "ndcg_at_5": ndcg_at_k(doc_ids, rel, 5),
                "distractor_at_1": distractor_rate_at_k(hits, 1),
                "answer": gen.text,
                "gen_model": gen.model,
                "gen_latency_ms": gen.latency_ms,
                "gen_prompt_tokens": gen.prompt_tokens,
                "gen_completion_tokens": gen.completion_tokens,
                "gen_cost_usd": round(gen.cost_usd, 6),
                "ragas": ragas.model_dump(),
            }

        return {
            "question_id": q["question_id"],
            "category": q["category"],
            "has_distractor": q["has_distractor"],
            "question": q["question"],
            "relevant_doc_ids": rel,
            "relevant_section": sec,
            "reference_answer": q["reference_answer"],
            "baseline": _pack_side(base_hits, base_gen, base_ragas),
            "system": _pack_side(sys_hits, sys_gen, sys_ragas),
        }
    finally:
        gen_llm.close()
        eval_llm.close()


def _aggregate_live_side(traces: list[dict[str, Any]], key: str) -> dict[str, Any]:
    faith = [t[key]["ragas"]["faithfulness"] for t in traces]
    rel = [t[key]["ragas"]["answer_relevancy"] for t in traces]
    rel_llm = [t[key]["ragas"]["answer_relevancy_llm"] for t in traces]
    cp = [t[key]["ragas"]["context_precision"] for t in traces]
    r1 = [t[key]["recall_at_1"] for t in traces]
    r5 = [t[key]["recall_at_5"] for t in traces]
    sr1 = [t[key]["section_recall_at_1"] for t in traces]
    mrr5 = [t[key]["mrr_at_5"] for t in traces]
    ndcg5 = [t[key]["ndcg_at_5"] for t in traces]
    d1 = [t[key]["distractor_at_1"] for t in traces]
    gen_lat = [t[key]["gen_latency_ms"] for t in traces]
    eval_lat = [t[key]["ragas"]["eval_latency_ms"] for t in traces]

    total_claims = sum(t[key]["ragas"]["total_claims"] for t in traces)
    supported_claims = sum(t[key]["ragas"]["supported_claims"] for t in traces)
    gen_prompt_tok = sum(t[key]["gen_prompt_tokens"] for t in traces)
    gen_comp_tok = sum(t[key]["gen_completion_tokens"] for t in traces)
    eval_prompt_tok = sum(t[key]["ragas"]["eval_prompt_tokens"] for t in traces)
    eval_comp_tok = sum(t[key]["ragas"]["eval_completion_tokens"] for t in traces)
    total_cost = sum(t[key]["gen_cost_usd"] + t[key]["ragas"]["eval_cost_usd"] for t in traces)

    return {
        "n_questions": len(traces),
        "recall_at_1": _mean(r1),
        "recall_at_5": _mean(r5),
        "section_recall_at_1": _mean(sr1),
        "mrr_at_5": _mean(mrr5),
        "ndcg_at_5": _mean(ndcg5),
        "distractor_at_1": _mean(d1),
        "faithfulness": _mean(faith),
        "micro_claim_faithfulness": round(supported_claims / total_claims, 4) if total_claims else 0.0,
        "total_claims": total_claims,
        "supported_claims": supported_claims,
        "answer_relevancy": _mean(rel),
        "answer_relevancy_llm": _mean(rel_llm),
        "context_precision": _mean(cp),
        "gen_latency_p50_ms": _percentile(gen_lat, 50),
        "gen_latency_p95_ms": _percentile(gen_lat, 95),
        "eval_latency_p50_ms": _percentile(eval_lat, 50),
        "gen_prompt_tokens": gen_prompt_tok,
        "gen_completion_tokens": gen_comp_tok,
        "eval_prompt_tokens": eval_prompt_tok,
        "eval_completion_tokens": eval_comp_tok,
        "total_cost_usd": round(total_cost, 6),
    }


def run_all(
    retrieval_only: bool = False,
    live_corpus_mode: str = "polluted",
    max_workers: int = 4,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    active_docs = load_jsonl_documents(DATASET_DIR / "corpus.jsonl")
    distractors = load_jsonl_documents(DATASET_DIR / "distractors.jsonl")
    golden_qa = [
        json.loads(line)
        for line in (DATASET_DIR / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))

    print(f"Loading real ONNX embedder ({DEFAULT_EMBED_MODEL}) and cross-encoder ({DEFAULT_RERANKER_MODEL})...")
    embedder = FastEmbedder(model_name=DEFAULT_EMBED_MODEL)
    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL)

    # --- Experiment 1: Clean corpus (28 active docs) x 3 chunkers x 4 pipelines ---
    print("Experiment 1: Ingesting clean corpus (28 active docs) across 3 chunking strategies...", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    clean_db = RESULTS_DIR / "_clean_bench.sqlite3"
    polluted_db = RESULTS_DIR / "_polluted_bench.sqlite3"
    for p in (clean_db, polluted_db):
        if p.exists():
            p.unlink()

    clean_store = VectorStore(embedder=embedder, db_path=clean_db)
    t_ing = time.perf_counter()
    clean_counts = clean_store.ingest_documents(active_docs)
    clean_ingest_ms = round((time.perf_counter() - t_ing) * 1000.0, 2)
    print(f"  Ingested clean corpus {clean_counts} in {clean_ingest_ms:.1f} ms", flush=True)
    clean_engine = RetrievalEngine(store=clean_store, reranker=reranker, candidate_pool=12)

    retrieval_matrix: list[dict[str, Any]] = []
    for chunker in CHUNKERS:
        for pipeline in PIPELINES:
            row = evaluate_retrieval_config(clean_engine, golden_qa, chunker=chunker, pipeline=pipeline, top_k=5)
            retrieval_matrix.append(row)
            print(
                f"  [clean] {chunker:22s} | {pipeline:13s} | "
                f"R@1={row['recall_at_1']:.3f} R@3={row['recall_at_3']:.3f} R@5={row['recall_at_5']:.3f} "
                f"SecR@1={row['section_recall_at_1']:.3f} MRR@5={row['mrr_at_5']:.3f} NDCG@5={row['ndcg_at_5']:.3f} "
                f"p50={row['latency_p50_ms']:.1f}ms",
                flush=True,
            )

    # --- Experiment 2: Injected Failure — Stale/Distractor Corpus Pollution (+10 deprecated docs) ---
    print("\nExperiment 2: Injecting 10 near-duplicate contradictory stale distractor docs...", flush=True)
    shutil.copy2(clean_db, polluted_db)
    polluted_store = VectorStore(embedder=embedder, db_path=polluted_db)
    polluted_store.ingest_documents(distractors)
    polluted_engine = RetrievalEngine(store=polluted_store, reranker=reranker, candidate_pool=12)

    targeted_qa = [q for q in golden_qa if q["has_distractor"]]
    pollution_configs: list[tuple[str, ChunkerName, PipelineName, bool]] = [
        ("Naive baseline (fixed-256 + vector)", "fixed-256", "vector", False),
        ("fixed-256 + hybrid_rerank (no guard)", "fixed-256", "hybrid_rerank", False),
        ("section-aware + vector (no guard)", "section-aware-semantic", "vector", False),
        ("section-aware + hybrid RRF (no guard)", "section-aware-semantic", "hybrid", False),
        ("section-aware + hybrid_rerank (no guard)", "section-aware-semantic", "hybrid_rerank", False),
        ("section-aware + hybrid_rerank + deprecation guard", "section-aware-semantic", "hybrid_rerank", True),
    ]
    pollution_all_50: list[dict[str, Any]] = []
    pollution_targeted_22: list[dict[str, Any]] = []

    for label, chunker, pipeline, guard in pollution_configs:
        row_all = evaluate_retrieval_config(
            polluted_engine, golden_qa, chunker=chunker, pipeline=pipeline, top_k=5, penalize_deprecated=guard
        )
        row_all["label"] = label
        pollution_all_50.append(row_all)

        row_tgt = evaluate_retrieval_config(
            polluted_engine, targeted_qa, chunker=chunker, pipeline=pipeline, top_k=5, penalize_deprecated=guard
        )
        row_tgt["label"] = label
        pollution_targeted_22.append(row_tgt)

        print(
            f"  [polluted n=50] {label:50s} | R@1={row_all['recall_at_1']:.3f} R@5={row_all['recall_at_5']:.3f} "
            f"MRR@5={row_all['mrr_at_5']:.3f} Dist@1={row_all['distractor_at_1']:.3f} Dist@5={row_all['distractor_at_5']:.3f}"
        )

    # --- Experiment 3: 100% Live Ragas Evaluation on Hugging Face Inference Router ---
    live_ragas_summary: dict[str, Any] = {"executed": False}
    traces: list[dict[str, Any]] = []

    if not retrieval_only:
        gen_model = os.getenv("RAG_GEN_MODEL", DEFAULT_HF_GEN_MODEL)
        eval_model = os.getenv("RAG_EVAL_MODEL", DEFAULT_HF_EVAL_MODEL)
        eval_engine = polluted_engine if live_corpus_mode == "polluted" else clean_engine
        use_guard = live_corpus_mode == "polluted"

        print(
            f"\nExperiment 3: Running 100% LIVE Ragas evaluation on n={len(golden_qa)} questions "
            f"(corpus={live_corpus_mode}, gen={gen_model}, eval={eval_model}, workers={max_workers})..."
        )
        # Pre-compute deterministic retrieval hits for both pipelines
        precomputed: list[tuple[dict[str, Any], list[Any], list[Any]]] = []
        for q in golden_qa:
            base_res = eval_engine.search(q["question"], chunker="fixed-256", pipeline="vector", top_k=5, penalize_deprecated=False)
            sys_res = eval_engine.search(
                q["question"],
                chunker="section-aware-semantic",
                pipeline="hybrid_rerank",
                top_k=5,
                penalize_deprecated=use_guard,
            )
            precomputed.append((q, base_res.hits, sys_res.hits))

        completed_by_id: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _evaluate_one_live_question, q, b_hits, s_hits, gen_model, eval_model, embedder
                ): q["question_id"]
                for q, b_hits, s_hits in precomputed
            }
            done_count = 0
            for fut in as_completed(futures):
                qid = futures[fut]
                trace = fut.result()
                completed_by_id[qid] = trace
                done_count += 1
                if done_count % 10 == 0 or done_count == len(golden_qa):
                    print(
                        f"  Live eval progress: {done_count}/{len(golden_qa)} | last={qid} "
                        f"base(F={trace['baseline']['ragas']['faithfulness']:.2f}, CP={trace['baseline']['ragas']['context_precision']:.2f}) "
                        f"sys(F={trace['system']['ragas']['faithfulness']:.2f}, CP={trace['system']['ragas']['context_precision']:.2f})"
                    )

        traces = [completed_by_id[q["question_id"]] for q in golden_qa]
        base_agg = _aggregate_live_side(traces, "baseline")
        sys_agg = _aggregate_live_side(traces, "system")
        live_ragas_summary = {
            "executed": True,
            "simulated": False,
            "provider": "Hugging Face Inference Router (https://router.huggingface.co/v1/chat/completions)",
            "generator_model": gen_model,
            "evaluator_model": eval_model,
            "embedder_model": DEFAULT_EMBED_MODEL,
            "reranker_model": DEFAULT_RERANKER_MODEL,
            "corpus_mode": live_corpus_mode,
            "baseline_config": "fixed-256 + vector-only (top-5)",
            "system_config": (
                "section-aware-semantic + hybrid_rerank + deprecation guard (top-5)"
                if use_guard
                else "section-aware-semantic + hybrid_rerank (top-5)"
            ),
            "baseline": base_agg,
            "system": sys_agg,
            "deltas": {
                "faithfulness": round(sys_agg["faithfulness"] - base_agg["faithfulness"], 4),
                "answer_relevancy": round(sys_agg["answer_relevancy"] - base_agg["answer_relevancy"], 4),
                "answer_relevancy_llm": round(sys_agg["answer_relevancy_llm"] - base_agg["answer_relevancy_llm"], 4),
                "context_precision": round(sys_agg["context_precision"] - base_agg["context_precision"], 4),
                "recall_at_1": round(sys_agg["recall_at_1"] - base_agg["recall_at_1"], 4),
                "mrr_at_5": round(sys_agg["mrr_at_5"] - base_agg["mrr_at_5"], 4),
            },
        }

    total_seconds = round(time.perf_counter() - t_start, 2)
    results = {
        "meta": {
            "finished_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_seconds": total_seconds,
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "embedder_model": DEFAULT_EMBED_MODEL,
            "reranker_model": DEFAULT_RERANKER_MODEL,
            "clean_ingest_ms": clean_ingest_ms,
            "clean_chunks_by_strategy": clean_counts,
            "dataset_manifest": manifest,
        },
        "retrieval_matrix_clean": retrieval_matrix,
        "corpus_pollution_experiment": {
            "injected_distractors": len(distractors),
            "total_docs_polluted": len(active_docs) + len(distractors),
            "all_50_questions": pollution_all_50,
            "targeted_22_questions": pollution_targeted_22,
        },
        "live_ragas_eval": live_ragas_summary,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    UI_DATA_DIR.mkdir(parents=True, exist_ok=True)

    results_file = RESULTS_DIR / "results.json"
    results_file.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(results_file, UI_DATA_DIR / "results.json")

    if traces:
        traces_jsonl = RESULTS_DIR / "live_eval_traces.jsonl"
        traces_jsonl.write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces),
            encoding="utf-8",
        )
        (UI_DATA_DIR / "traces.json").write_text(
            json.dumps({"count": len(traces), "traces": traces}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    clean_store.close()
    polluted_store.close()
    for p in (clean_db, polluted_db):
        if p.exists():
            p.unlink()
    print(f"\nSaved results to {results_file} (elapsed {total_seconds}s).", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real RAG retrieval and live Ragas benchmarks.")
    parser.add_argument("--retrieval-only", action="store_true", help="Run Experiments 1 & 2 locally without LLM calls.")
    parser.add_argument(
        "--live-corpus-mode",
        choices=["clean", "polluted"],
        default="polluted",
        help="Evaluate live Ragas on either clean (28 docs) or polluted (38 docs with 10 stale distractors) corpus.",
    )
    parser.add_argument("--max-workers", type=int, default=4, help="Concurrent HF Router worker threads.")
    args = parser.parse_args()
    run_all(
        retrieval_only=args.retrieval_only,
        live_corpus_mode=args.live_corpus_mode,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
