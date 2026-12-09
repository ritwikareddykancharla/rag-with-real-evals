"""Integration test for the injected failure: stale/deprecated distractor corpus pollution."""

from __future__ import annotations

import json
from pathlib import Path

from rag_evals.api import load_jsonl_documents
from rag_evals.embeddings import OfflineTestEmbedder
from rag_evals.metrics import distractor_rate_at_k, recall_at_k
from rag_evals.reranker import LexicalOverlapReranker
from rag_evals.retrieval import RetrievalEngine
from rag_evals.vector_store import VectorStore

DATASET_DIR = Path(__file__).resolve().parents[2] / "bench" / "dataset"


def test_stale_distractor_pollution_and_deprecation_aware_recovery() -> None:
    active_docs = load_jsonl_documents(DATASET_DIR / "corpus.jsonl")
    distractors = load_jsonl_documents(DATASET_DIR / "distractors.jsonl")
    golden = [
        json.loads(line)
        for line in (DATASET_DIR / "golden_qa.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    targeted = [q for q in golden if q["has_distractor"]]
    assert len(distractors) == 10
    assert len(targeted) >= 15

    store = VectorStore(embedder=OfflineTestEmbedder(), db_path=":memory:")
    store.ingest_documents(active_docs + distractors)
    engine = RetrievalEngine(store=store, reranker=LexicalOverlapReranker())

    naive_d1 = []
    guarded_d1 = []
    guarded_r1 = []
    for q in targeted:
        naive_res = engine.search(q["question"], chunker="fixed-256", pipeline="vector", top_k=5)
        guarded_res = engine.search(
            q["question"],
            chunker="section-aware-semantic",
            pipeline="hybrid_rerank",
            top_k=5,
            penalize_deprecated=True,
        )
        naive_d1.append(distractor_rate_at_k(naive_res.hits, k=1))
        guarded_d1.append(distractor_rate_at_k(guarded_res.hits, k=1))
        guarded_r1.append(recall_at_k([h.doc_id for h in guarded_res.hits], q["relevant_doc_ids"], k=1))

    # Guarded section-aware hybrid+rerank should substantially reduce rank-1 distractor pollution
    assert sum(guarded_d1) <= sum(naive_d1)
    assert (sum(guarded_r1) / len(guarded_r1)) >= 0.75
    store.close()
