"""FastAPI HTTP service for hybrid RAG search, grounded generation, evaluation, and static UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from rag_evals.embeddings import Embedder, make_embedder
from rag_evals.generator import generate_grounded_answer
from rag_evals.llm import LLMClient, LLMError, make_llm_from_env
from rag_evals.metrics import RagasEvaluator
from rag_evals.models import (
    Document,
    EvalRequest,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RagasResult,
    RetrievalHit,
    SearchRequest,
    SearchResponse,
)
from rag_evals.reranker import Reranker, make_reranker
from rag_evals.retrieval import RetrievalEngine
from rag_evals.vector_store import VectorStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UI_DIR = REPO_ROOT / "ui"
DEFAULT_DOC_DIR = REPO_ROOT / "doc"
DEFAULT_RESULTS_PATH = REPO_ROOT / "bench" / "results" / "results.json"
DEFAULT_TRACES_PATH = REPO_ROOT / "bench" / "results" / "live_eval_traces.jsonl"
DEFAULT_CORPUS_PATH = REPO_ROOT / "bench" / "dataset" / "corpus.jsonl"


def load_jsonl_documents(path: Path) -> list[Document]:
    if not path.exists():
        return []
    docs: list[Document] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            docs.append(Document.model_validate_json(line))
    return docs


def app_factory(
    db_path: str | Path | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    gen_llm: LLMClient | None = None,
    eval_llm: LLMClient | None = None,
    preload_corpus: bool | None = None,
    ui_dir: Path | None = None,
    results_path: Path | None = None,
    traces_path: Path | None = None,
) -> FastAPI:
    """Create and wire the FastAPI application."""
    resolved_db = db_path or os.getenv("RAG_DB_PATH", ":memory:")
    emb = embedder or make_embedder(os.getenv("RAG_EMBEDDER", "fastembed"))
    rr = reranker or make_reranker(os.getenv("RAG_RERANKER", "cross-encoder"))
    store = VectorStore(embedder=emb, db_path=resolved_db)
    engine = RetrievalEngine(store=store, reranker=rr)

    should_preload = (
        preload_corpus
        if preload_corpus is not None
        else os.getenv("RAG_PRELOAD_CORPUS", "1") == "1"
    )
    if should_preload and not store.list_documents() and DEFAULT_CORPUS_PATH.exists():
        store.ingest_documents(load_jsonl_documents(DEFAULT_CORPUS_PATH))

    app = FastAPI(
        title="RAG With Real Evals",
        version="0.1.0",
        description="Hybrid search (BM25 + dense embeddings + RRF + cross-encoder reranking) with chunking ablations and live Ragas evaluation.",
    )
    app.state.store = store
    app.state.engine = engine
    app.state.gen_llm = gen_llm
    app.state.eval_llm = eval_llm

    resolved_ui = ui_dir or DEFAULT_UI_DIR
    resolved_results = results_path or DEFAULT_RESULTS_PATH
    resolved_traces = traces_path or DEFAULT_TRACES_PATH

    def _get_gen_llm() -> LLMClient:
        if app.state.gen_llm is None:
            app.state.gen_llm = make_llm_from_env(role="generator")
        return app.state.gen_llm

    def _get_eval_llm() -> LLMClient:
        if app.state.eval_llm is None:
            app.state.eval_llm = make_llm_from_env(role="evaluator")
        return app.state.eval_llm

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "embedder": emb.model_name,
            "reranker": rr.model_name,
            "documents": len(store.list_documents()),
            "chunks_by_strategy": store.chunk_counts(),
        }

    @app.post("/v1/documents", response_model=IngestResponse)
    def ingest_documents(req: IngestRequest) -> IngestResponse:
        counts = store.ingest_documents(req.documents, strategies=req.strategies)
        return IngestResponse(
            documents_ingested=len(req.documents),
            chunks_by_strategy=counts,
        )

    @app.get("/v1/documents")
    def list_documents() -> dict[str, Any]:
        docs = store.list_documents()
        return {
            "count": len(docs),
            "chunks_by_strategy": store.chunk_counts(),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "title": d.title,
                    "service": d.service,
                    "doc_type": d.doc_type,
                    "version": d.version,
                    "status": d.status,
                    "updated": d.updated,
                    "owner": d.owner,
                }
                for d in docs
            ],
        }

    @app.post("/v1/search", response_model=SearchResponse)
    def search(req: SearchRequest) -> SearchResponse:
        return engine.search(
            query=req.query,
            chunker=req.chunker,
            pipeline=req.pipeline,
            top_k=req.top_k,
            penalize_deprecated=req.penalize_deprecated,
        )

    @app.post("/v1/query", response_model=QueryResponse)
    def query_rag(req: QueryRequest) -> QueryResponse:
        search_res = engine.search(
            query=req.query,
            chunker=req.chunker,
            pipeline=req.pipeline,
            top_k=req.top_k,
            penalize_deprecated=req.penalize_deprecated,
        )
        try:
            llm = _get_gen_llm()
            gen_res = generate_grounded_answer(req.query, search_res.hits, llm)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return QueryResponse(
            query=req.query,
            chunker=req.chunker,
            pipeline=req.pipeline,
            answer=gen_res.text,
            model=gen_res.model,
            retrieval_latency_ms=search_res.latency_ms,
            generation_latency_ms=gen_res.latency_ms,
            prompt_tokens=gen_res.prompt_tokens,
            completion_tokens=gen_res.completion_tokens,
            hits=search_res.hits,
        )

    @app.post("/v1/eval/run", response_model=RagasResult)
    def eval_run(req: EvalRequest) -> RagasResult:
        try:
            llm = _get_eval_llm()
            evaluator = RagasEvaluator(llm=llm, embedder=emb)
            synthetic_hits = [
                RetrievalHit(
                    chunk_id=f"ctx-{i}",
                    doc_id=f"ctx-{i}",
                    title="Provided Context",
                    service="eval",
                    status="active",
                    section="Provided",
                    text=ctx,
                    score=1.0,
                    rank=i,
                )
                for i, ctx in enumerate(req.contexts, start=1)
            ]
            return evaluator.evaluate(req.question, req.answer, synthetic_hits)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/v1/results")
    def get_results() -> JSONResponse:
        candidate = resolved_results
        if not candidate.exists():
            candidate = resolved_ui / "data" / "results.json"
        if not candidate.exists():
            raise HTTPException(status_code=404, detail="Benchmark results.json not found")
        return JSONResponse(content=json.loads(candidate.read_text(encoding="utf-8")))

    @app.get("/v1/traces")
    def get_traces() -> JSONResponse:
        if resolved_traces.exists():
            rows = [
                json.loads(line)
                for line in resolved_traces.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return JSONResponse(content={"count": len(rows), "traces": rows})
        bundled = resolved_ui / "data" / "traces.json"
        if bundled.exists():
            return JSONResponse(content=json.loads(bundled.read_text(encoding="utf-8")))
        raise HTTPException(status_code=404, detail="Evaluation traces not found")

    @app.get("/architecture.svg")
    def architecture_svg() -> FileResponse:
        for path in (DEFAULT_DOC_DIR / "architecture.svg", resolved_ui / "architecture.svg"):
            if path.exists():
                return FileResponse(path, media_type="image/svg+xml")
        raise HTTPException(status_code=404, detail="architecture.svg not found")

    if resolved_ui.exists():
        app.mount("/", StaticFiles(directory=str(resolved_ui), html=True), name="ui")

    return app
