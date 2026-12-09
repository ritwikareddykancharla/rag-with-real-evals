"""Unit tests for Okapi BM25 tokenizer/index, RRF fusion, and reranker."""

from __future__ import annotations

from rag_evals.bm25 import BM25Index, tokenize
from rag_evals.models import Chunk, RetrievalHit
from rag_evals.reranker import LexicalOverlapReranker
from rag_evals.retrieval import reciprocal_rank_fusion


def _make_chunk(cid: str, doc_id: str, text: str, status: str = "active") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=doc_id,
        title=f"Doc {doc_id}",
        service="svc",
        status=status,
        section="Section",
        strategy="section-aware-semantic",
        chunk_index=0,
        token_count=len(text.split()),
        text=text,
    )


def test_tokenizer_preserves_exact_identifiers_and_subtokens() -> None:
    toks = tokenize("Clients receiving ERR_SHARD_EPOCH_MISMATCH use --wal-sync-interval-ms=250 on /v2/shards/topology.")
    assert "err_shard_epoch_mismatch" in toks
    assert "shard" in toks
    assert "epoch" in toks
    assert "--wal-sync-interval-ms=250" in toks
    assert "/v2/shards/topology" in toks


def test_bm25_ranks_exact_error_code_first() -> None:
    c1 = _make_chunk("c1", "RFC-001", "When leader leases expire storage returns ERR_SHARD_EPOCH_MISMATCH.")
    c2 = _make_chunk("c2", "RFC-002", "Rate limits return HTTP 429 with ERR_EDGE_QUOTA_EXCEEDED.")
    c3 = _make_chunk("c3", "RFC-003", "Kafka consumer rebalancing uses CooperativeStickyAssignor.")
    idx = BM25Index()
    idx.build([c1, c2, c3])

    hits = idx.search("What causes ERR_SHARD_EPOCH_MISMATCH?", top_k=3)
    assert hits[0][0].chunk_id == "c1"
    assert hits[0][1] > 0.0


def test_rrf_combines_bm25_and_vector_rankings() -> None:
    c1 = _make_chunk("c1", "D1", "alpha")
    c2 = _make_chunk("c2", "D2", "beta")
    c3 = _make_chunk("c3", "D3", "gamma")
    # c2 appears rank 2 in both -> 2/(60+2) = 0.032258 > rank 1 in only one -> 1/(60+1) = 0.016393
    bm25 = [(c1, 8.0), (c2, 6.0)]
    vec = [(c3, 0.91), (c2, 0.88)]
    fused = reciprocal_rank_fusion(bm25, vec, k=60)
    assert fused[0].chunk_id == "c2"
    assert fused[0].bm25_score == 6.0
    assert fused[0].vector_score == 0.88
    assert abs(fused[0].rrf_score - (2.0 / 62.0)) < 1e-5


def test_rrf_and_reranker_penalize_deprecated_when_enabled() -> None:
    active = _make_chunk("c_act", "RFC-001", "ledger-core uses port 9443 and --wal-sync-interval-ms=250", status="active")
    stale = _make_chunk("c_old", "RFC-001-LEGACY", "ledger-core uses port 8441 and --wal-sync-interval-ms=1000", status="deprecated")

    fused = reciprocal_rank_fusion([(stale, 9.0), (active, 8.9)], [(stale, 0.9), (active, 0.89)], penalize_deprecated=True)
    assert fused[0].chunk_id == "c_act"

    reranker = LexicalOverlapReranker()
    candidates = [
        RetrievalHit(chunk_id=stale.chunk_id, doc_id=stale.doc_id, title=stale.title, service="ledger", status="deprecated", section="Cfg", text=stale.text, score=0.9, rrf_score=0.03),
        RetrievalHit(chunk_id=active.chunk_id, doc_id=active.doc_id, title=active.title, service="ledger", status="active", section="Cfg", text=active.text, score=0.89, rrf_score=0.029),
    ]
    out = reranker.rerank("ledger-core port --wal-sync-interval-ms", candidates, top_k=2, penalize_deprecated=True)
    assert out[0].chunk_id == "c_act"
