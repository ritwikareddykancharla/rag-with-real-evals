"""Pydantic models and typed data structures for RAG With Real Evals."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ChunkerName = Literal["fixed-256", "recursive-512", "section-aware-semantic"]
PipelineName = Literal["bm25", "vector", "hybrid", "hybrid_rerank"]


class Document(BaseModel):
    doc_id: str
    title: str
    service: str = "general"
    doc_type: str = "RFC"
    version: str = "v1.0"
    status: str = "active"
    updated: str = ""
    owner: str = ""
    content: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    service: str
    status: str
    section: str
    strategy: ChunkerName
    chunk_index: int
    token_count: int
    text: str


class RetrievalHit(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    service: str
    status: str
    section: str
    text: str
    score: float
    bm25_score: float | None = None
    vector_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rank: int = 0


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chunker: ChunkerName = "section-aware-semantic"
    pipeline: PipelineName = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    penalize_deprecated: bool = False


class SearchResponse(BaseModel):
    query: str
    chunker: ChunkerName
    pipeline: PipelineName
    latency_ms: float
    hits: list[RetrievalHit]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    chunker: ChunkerName = "section-aware-semantic"
    pipeline: PipelineName = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=10)
    penalize_deprecated: bool = False


class QueryResponse(BaseModel):
    query: str
    chunker: ChunkerName
    pipeline: PipelineName
    answer: str
    model: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    hits: list[RetrievalHit]


class ClaimVerdict(BaseModel):
    claim: str
    supported: bool
    evidence_chunk_id: str | None = None
    reason: str = ""


class ChunkRelevanceVerdict(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    relevant: bool
    reason: str = ""


class RagasResult(BaseModel):
    faithfulness: float
    answer_relevancy: float
    answer_relevancy_llm: float
    context_precision: float
    total_claims: int
    supported_claims: int
    claim_verdicts: list[ClaimVerdict] = Field(default_factory=list)
    chunk_verdicts: list[ChunkRelevanceVerdict] = Field(default_factory=list)
    reverse_questions: list[str] = Field(default_factory=list)
    eval_model: str = ""
    eval_latency_ms: float = 0.0
    eval_prompt_tokens: int = 0
    eval_completion_tokens: int = 0
    eval_cost_usd: float = 0.0


class EvalRequest(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    contexts: list[str] = Field(..., min_length=1)
    reference_answer: str | None = None


class IngestRequest(BaseModel):
    documents: list[Document] = Field(..., min_length=1)
    strategies: list[ChunkerName] = Field(
        default_factory=lambda: ["fixed-256", "recursive-512", "section-aware-semantic"]
    )


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_by_strategy: dict[str, int]


class DatasetManifest(BaseModel):
    seed: int
    corpus_docs: int
    distractor_docs: int
    golden_questions: int
    metadata: dict[str, Any] = Field(default_factory=dict)
