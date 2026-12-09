"""Four retrieval pipelines: BM25-only, Vector-only, Hybrid (RRF), and Hybrid + Cross-Encoder Reranker."""

from __future__ import annotations

import time

from rag_evals.models import Chunk, ChunkerName, PipelineName, RetrievalHit, SearchResponse
from rag_evals.reranker import Reranker
from rag_evals.vector_store import VectorStore

RRF_K = 60


def reciprocal_rank_fusion(
    bm25_results: list[tuple[Chunk, float]],
    vector_results: list[tuple[Chunk, float]],
    k: int = RRF_K,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    penalize_deprecated: bool = False,
) -> list[RetrievalHit]:
    """Fuse BM25 and dense vector rankings via Reciprocal Rank Fusion (RRF)."""
    by_id: dict[str, dict[str, object]] = {}

    for rank, (chunk, score) in enumerate(bm25_results, start=1):
        entry = by_id.setdefault(
            chunk.chunk_id,
            {"chunk": chunk, "bm25": None, "vec": None, "rrf": 0.0},
        )
        entry["bm25"] = float(score)
        entry["rrf"] = float(entry["rrf"]) + bm25_weight / (k + rank)

    for rank, (chunk, score) in enumerate(vector_results, start=1):
        entry = by_id.setdefault(
            chunk.chunk_id,
            {"chunk": chunk, "bm25": None, "vec": None, "rrf": 0.0},
        )
        entry["vec"] = float(score)
        entry["rrf"] = float(entry["rrf"]) + vector_weight / (k + rank)

    hits: list[RetrievalHit] = []
    for entry in by_id.values():
        chunk = entry["chunk"]
        assert isinstance(chunk, Chunk)
        rrf = float(entry["rrf"])
        if penalize_deprecated and chunk.status.lower() == "deprecated":
            rrf *= 0.45
        hits.append(
            RetrievalHit(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                title=chunk.title,
                service=chunk.service,
                status=chunk.status,
                section=chunk.section,
                text=chunk.text,
                score=round(rrf, 6),
                bm25_score=round(float(entry["bm25"]), 6) if entry["bm25"] is not None else None,
                vector_score=round(float(entry["vec"]), 6) if entry["vec"] is not None else None,
                rrf_score=round(rrf, 6),
            )
        )

    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    for idx, hit in enumerate(hits, start=1):
        hit.rank = idx
    return hits


class RetrievalEngine:
    """Unified search engine exposing all 4 pipelines across all 3 chunking strategies."""

    def __init__(
        self,
        store: VectorStore,
        reranker: Reranker | None = None,
        rrf_k: int = RRF_K,
        candidate_pool: int = 12,
    ) -> None:
        self.store = store
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.candidate_pool = candidate_pool

    def search(
        self,
        query: str,
        chunker: ChunkerName = "section-aware-semantic",
        pipeline: PipelineName = "hybrid_rerank",
        top_k: int = 5,
        penalize_deprecated: bool = False,
    ) -> SearchResponse:
        t0 = time.perf_counter()

        if pipeline == "bm25":
            raw = self.store.search_bm25(query, strategy=chunker, top_k=top_k)
            hits = [
                RetrievalHit(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    service=c.service,
                    status=c.status,
                    section=c.section,
                    text=c.text,
                    score=round(sc, 6),
                    bm25_score=round(sc, 6),
                    rank=idx,
                )
                for idx, (c, sc) in enumerate(raw, start=1)
            ]
        elif pipeline == "vector":
            raw = self.store.search_vector(query, strategy=chunker, top_k=top_k)
            hits = [
                RetrievalHit(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    title=c.title,
                    service=c.service,
                    status=c.status,
                    section=c.section,
                    text=c.text,
                    score=round(sc, 6),
                    vector_score=round(sc, 6),
                    rank=idx,
                )
                for idx, (c, sc) in enumerate(raw, start=1)
            ]
        elif pipeline == "hybrid":
            pool = max(self.candidate_pool, top_k * 3)
            bm25_res = self.store.search_bm25(query, strategy=chunker, top_k=pool)
            vec_res = self.store.search_vector(query, strategy=chunker, top_k=pool)
            fused = reciprocal_rank_fusion(
                bm25_res,
                vec_res,
                k=self.rrf_k,
                penalize_deprecated=penalize_deprecated,
            )
            hits = fused[:top_k]
            for idx, h in enumerate(hits, start=1):
                h.rank = idx
        elif pipeline == "hybrid_rerank":
            if self.reranker is None:
                raise RuntimeError("hybrid_rerank requires a Reranker instance")
            pool = max(self.candidate_pool, top_k * 2)
            bm25_res = self.store.search_bm25(query, strategy=chunker, top_k=pool)
            vec_res = self.store.search_vector(query, strategy=chunker, top_k=pool)
            fused = reciprocal_rank_fusion(
                bm25_res,
                vec_res,
                k=self.rrf_k,
                penalize_deprecated=False,
            )
            hits = self.reranker.rerank(
                query,
                fused[:pool],
                top_k=top_k,
                penalize_deprecated=penalize_deprecated,
            )
        else:
            raise ValueError(f"Unknown pipeline: {pipeline}")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SearchResponse(
            query=query,
            chunker=chunker,
            pipeline=pipeline,
            latency_ms=round(latency_ms, 3),
            hits=hits,
        )
