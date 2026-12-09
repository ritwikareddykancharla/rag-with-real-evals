"""Naive RAG baseline: fixed-256 chunking + dense vector-only cosine search, no reranking.

This is the reference baseline measured against the section-aware hybrid + cross-encoder
reranking system across retrieval metrics, stale-corpus pollution, and live Ragas evals.
"""

from __future__ import annotations

from rag_evals.models import SearchResponse
from rag_evals.retrieval import RetrievalEngine


class NaiveVectorRAG:
    """Fixed-256 window chunking with single-stage dense vector retrieval only."""

    chunker = "fixed-256"
    pipeline = "vector"

    def __init__(self, engine: RetrievalEngine) -> None:
        self._engine = engine

    def search(self, query: str, top_k: int = 5) -> SearchResponse:
        return self._engine.search(
            query=query,
            chunker="fixed-256",
            pipeline="vector",
            top_k=top_k,
            penalize_deprecated=False,
        )
