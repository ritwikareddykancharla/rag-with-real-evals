"""Export real 12-candidate retrieval pool traces for the interactive flow UI.

Runs the real ONNX embedder (`BAAI/bge-small-en-v1.5`) and real ONNX cross-encoder
(`Xenova/ms-marco-MiniLM-L-6-v2`) over the polluted 38-doc corpus for two curated
recorded benchmark queries (`q002` stale distractor attack, `q013` clean query) and
merges the recorded live generation/Ragas verdicts from `ui/data/traces.json`.

Usage:
    uv run python -m bench.export_flow
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rag_evals.api import load_jsonl_documents
from rag_evals.embeddings import make_embedder
from rag_evals.reranker import CrossEncoderReranker, _sigmoid
from rag_evals.retrieval import RRF_K, reciprocal_rank_fusion
from rag_evals.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "bench" / "dataset"
UI_DATA_DIR = REPO_ROOT / "ui" / "data"
RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
TRACES_PATH = UI_DATA_DIR / "traces.json"
OUT_PATH = UI_DATA_DIR / "flow.json"

SCENARIOS = [
    ("stale_attack", "q002"),
    ("clean_query", "q013"),
]


def _short_label(doc_id: str, section: str) -> str:
    sec = section if len(section) <= 28 else section[:25] + "..."
    return f"{doc_id} · {sec}"


def _extract_snippet(text: str, max_len: int = 160) -> str:
    lines = text.splitlines()
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        text = "\n".join(lines[1:]).strip()
    compact = " ".join(text.split())
    return compact if len(compact) <= max_len else compact[: max_len - 3] + "..."


def export() -> None:
    docs = load_jsonl_documents(DATASET_DIR / "corpus.jsonl") + load_jsonl_documents(
        DATASET_DIR / "distractors.jsonl"
    )
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    traces_payload = json.loads(TRACES_PATH.read_text(encoding="utf-8"))
    traces_by_id = {t["question_id"]: t for t in traces_payload["traces"]}

    emb = make_embedder("fastembed")
    reranker = CrossEncoderReranker()
    store = VectorStore(embedder=emb, db_path=":memory:")
    store.ingest_documents(docs, strategies=["fixed-256", "section-aware-semantic"])

    out: dict[str, Any] = {
        "generated_from_run_utc": results["meta"]["finished_utc"],
        "embedder_model": emb.model_name,
        "reranker_model": reranker.model_name,
        "rrf_k": RRF_K,
        "candidate_pool": 12,
        "deprecation_multiplier": 0.35,
        "scenarios": {},
    }

    for mode_key, qid in SCENARIOS:
        trace = traces_by_id[qid]
        q = trace["question"]
        gold_docs = set(trace["relevant_doc_ids"])
        gold_sec = trace["relevant_section"]

        # Naive baseline top-5 (fixed-256 + vector)
        naive_raw = store.search_vector(q, strategy="fixed-256", top_k=5)
        naive_hits = [
            {
                "rank": idx,
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "section": c.section,
                "status": c.status,
                "score": round(float(sc), 4),
                "is_gold_doc": c.doc_id in gold_docs,
                "is_gold_section": c.doc_id in gold_docs and c.section == gold_sec,
                "snippet": _extract_snippet(c.text),
            }
            for idx, (c, sc) in enumerate(naive_raw, start=1)
        ]

        # System full stages (section-aware-semantic, pool=12)
        pool = 12
        bm25_raw = store.search_bm25(q, strategy="section-aware-semantic", top_k=pool)
        vec_raw = store.search_vector(q, strategy="section-aware-semantic", top_k=pool)
        fused = reciprocal_rank_fusion(bm25_raw, vec_raw, k=RRF_K, penalize_deprecated=False)
        top12 = fused[:pool]

        bm25_rank = {c.chunk_id: idx for idx, (c, _s) in enumerate(bm25_raw, start=1)}
        vec_rank = {c.chunk_id: idx for idx, (c, _s) in enumerate(vec_raw, start=1)}

        # Real pre-guard and post-guard cross-encoder scores on all 12 candidates
        texts = [h.text for h in top12]
        raw_logits = [float(s) for s in reranker._model.rerank(q, texts, batch_size=len(texts))]

        candidates = []
        for h, logit in zip(top12, raw_logits, strict=True):
            pre = _sigmoid(logit)
            is_dep = h.status.lower() == "deprecated"
            post = pre * 0.35 if is_dep else pre
            candidates.append(
                {
                    "chunk_id": h.chunk_id,
                    "doc_id": h.doc_id,
                    "section": h.section,
                    "label": _short_label(h.doc_id, h.section),
                    "status": h.status,
                    "is_gold_doc": h.doc_id in gold_docs,
                    "is_gold_section": h.doc_id in gold_docs and h.section == gold_sec,
                    "in_both_lanes": (h.chunk_id in bm25_rank) and (h.chunk_id in vec_rank),
                    "bm25_rank": bm25_rank.get(h.chunk_id),
                    "bm25_score": round(float(h.bm25_score), 2) if h.bm25_score is not None else None,
                    "vector_rank": vec_rank.get(h.chunk_id),
                    "vector_score": round(float(h.vector_score), 4) if h.vector_score is not None else None,
                    "rrf_rank": h.rank,
                    "rrf_score": round(float(h.rrf_score), 5) if h.rrf_score is not None else None,
                    "ce_pre_guard": round(pre, 4),
                    "ce_post_guard": round(post, 4),
                    "attenuated": is_dep,
                    "snippet": _extract_snippet(h.text),
                }
            )

        # Compute explicit ranks for pre-guard and post-guard
        pre_sorted = sorted(candidates, key=lambda x: (-x["ce_pre_guard"], x["chunk_id"]))
        for idx, item in enumerate(pre_sorted, start=1):
            item["pre_guard_rank"] = idx

        post_sorted = sorted(candidates, key=lambda x: (-x["ce_post_guard"], x["chunk_id"]))
        for idx, item in enumerate(post_sorted, start=1):
            item["post_guard_rank"] = idx

        out["scenarios"][mode_key] = {
            "question_id": qid,
            "category": trace["category"],
            "has_distractor": trace["has_distractor"],
            "question": q,
            "gold_doc_ids": trace["relevant_doc_ids"],
            "gold_section": gold_sec,
            "reference_answer": trace["reference_answer"],
            "naive_top5": naive_hits,
            "bm25_top6": [
                {
                    "rank": idx,
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "status": c.status,
                    "score": round(float(sc), 2),
                    "is_gold_section": c.doc_id in gold_docs and c.section == gold_sec,
                }
                for idx, (c, sc) in enumerate(bm25_raw[:6], start=1)
            ],
            "vector_top6": [
                {
                    "rank": idx,
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "section": c.section,
                    "status": c.status,
                    "score": round(float(sc), 4),
                    "is_gold_section": c.doc_id in gold_docs and c.section == gold_sec,
                }
                for idx, (c, sc) in enumerate(vec_raw[:6], start=1)
            ],
            "pool_12": candidates,
            "baseline_live": {
                "answer": trace["baseline"]["answer"],
                "recall_at_1": trace["baseline"]["recall_at_1"],
                "section_recall_at_1": trace["baseline"]["section_recall_at_1"],
                "distractor_at_1": trace["baseline"]["distractor_at_1"],
                "gen_latency_ms": trace["baseline"]["gen_latency_ms"],
                "gen_prompt_tokens": trace["baseline"]["gen_prompt_tokens"],
                "faithfulness": trace["baseline"]["ragas"]["faithfulness"],
                "context_precision": trace["baseline"]["ragas"]["context_precision"],
                "supported_claims": trace["baseline"]["ragas"]["supported_claims"],
                "total_claims": trace["baseline"]["ragas"]["total_claims"],
                "claim_verdicts": trace["baseline"]["ragas"]["claim_verdicts"],
            },
            "system_live": {
                "answer": trace["system"]["answer"],
                "recall_at_1": trace["system"]["recall_at_1"],
                "section_recall_at_1": trace["system"]["section_recall_at_1"],
                "distractor_at_1": trace["system"]["distractor_at_1"],
                "gen_latency_ms": trace["system"]["gen_latency_ms"],
                "gen_prompt_tokens": trace["system"]["gen_prompt_tokens"],
                "faithfulness": trace["system"]["ragas"]["faithfulness"],
                "context_precision": trace["system"]["ragas"]["context_precision"],
                "supported_claims": trace["system"]["ragas"]["supported_claims"],
                "total_claims": trace["system"]["ragas"]["total_claims"],
                "claim_verdicts": trace["system"]["ragas"]["claim_verdicts"],
            },
        }

    store.close()
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    export()
