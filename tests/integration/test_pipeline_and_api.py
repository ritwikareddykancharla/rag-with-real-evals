"""Integration tests for VectorStore, RetrievalEngine, NaiveVectorRAG, and FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from rag_evals.api import app_factory, load_jsonl_documents
from rag_evals.baseline.naive_rag import NaiveVectorRAG
from rag_evals.embeddings import OfflineTestEmbedder
from rag_evals.llm import FakeLLMClient
from rag_evals.reranker import LexicalOverlapReranker
from rag_evals.retrieval import RetrievalEngine
from rag_evals.vector_store import VectorStore

DATASET_DIR = Path(__file__).resolve().parents[2] / "bench" / "dataset"


def test_sqlite_persistence_and_all_four_pipelines(tmp_path: Path) -> None:
    db_file = tmp_path / "rag.sqlite3"
    docs = load_jsonl_documents(DATASET_DIR / "corpus.jsonl")
    assert len(docs) == 28

    emb = OfflineTestEmbedder()
    store = VectorStore(embedder=emb, db_path=db_file)
    counts = store.ingest_documents(docs)
    assert counts["fixed-256"] > 28
    assert counts["recursive-512"] >= 28
    assert counts["section-aware-semantic"] > counts["fixed-256"]
    store.close()

    # Re-open from disk and confirm chunks & vectors reload identically
    reopened = VectorStore(embedder=emb, db_path=db_file)
    engine = RetrievalEngine(store=reopened, reranker=LexicalOverlapReranker())
    baseline = NaiveVectorRAG(engine=engine)

    q = "What does ERR_SHARD_EPOCH_MISMATCH mean in ledger-core?"
    for pipe in ("bm25", "vector", "hybrid", "hybrid_rerank"):
        res = engine.search(q, chunker="section-aware-semantic", pipeline=pipe, top_k=5)
        assert len(res.hits) > 0
        assert res.hits[0].doc_id == "RFC-001"

    base_res = baseline.search(q, top_k=5)
    assert base_res.chunker == "fixed-256"
    assert base_res.pipeline == "vector"
    assert len(base_res.hits) == 5
    reopened.close()


def test_fastapi_endpoints_end_to_end() -> None:
    app = app_factory(
        db_path=":memory:",
        embedder=OfflineTestEmbedder(),
        reranker=LexicalOverlapReranker(),
        gen_llm=FakeLLMClient(),
        eval_llm=FakeLLMClient(),
        preload_corpus=True,
    )
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["documents"] == 28

    docs_resp = client.get("/v1/documents")
    assert docs_resp.status_code == 200
    assert docs_resp.json()["count"] == 28

    search_resp = client.post(
        "/v1/search",
        json={
            "query": "Which port does ledger-core listen on and what is --wal-sync-interval-ms?",
            "chunker": "section-aware-semantic",
            "pipeline": "hybrid_rerank",
            "top_k": 5,
        },
    )
    assert search_resp.status_code == 200
    s_data = search_resp.json()
    assert len(s_data["hits"]) == 5
    assert s_data["hits"][0]["doc_id"] == "RFC-001"

    query_resp = client.post(
        "/v1/query",
        json={
            "query": "Which port does ledger-core listen on?",
            "chunker": "section-aware-semantic",
            "pipeline": "hybrid_rerank",
            "top_k": 3,
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert "9443" in q_data["answer"]
    assert q_data["model"] == "fake-test-llm"

    eval_resp = client.post(
        "/v1/eval/run",
        json={
            "question": "Which port does ledger-core listen on?",
            "answer": "Ledger Core listens on port 9443.",
            "contexts": ["The gRPC listener binds to port 9443 with mutual TLS."],
        },
    )
    assert eval_resp.status_code == 200
    e_data = eval_resp.json()
    assert e_data["faithfulness"] == 1.0
    assert e_data["context_precision"] == 1.0

    # Verify static UI and bundled benchmark artifact endpoints
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "RAG With Real Evals" in ui_resp.text

    res_resp = client.get("/v1/results")
    assert res_resp.status_code == 200
    assert res_resp.json()["live_ragas_eval"]["executed"] is True

    tr_resp = client.get("/v1/traces")
    assert tr_resp.status_code == 200
    assert tr_resp.json()["count"] == 50

    svg_resp = client.get("/architecture.svg")
    assert svg_resp.status_code == 200
    assert "<svg" in svg_resp.text
