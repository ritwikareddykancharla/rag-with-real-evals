# API Specification

Base URL (local): `http://localhost:8000`
OpenAPI interactive docs: `http://localhost:8000/docs`
Static Inspector UI: `http://localhost:8000/`

## Endpoints

### `GET /health`
Returns service readiness, active embedder/reranker model names, and document/chunk counts.

**Response `200 OK`**
```json
{
  "status": "ok",
  "embedder": "BAAI/bge-small-en-v1.5",
  "reranker": "Xenova/ms-marco-MiniLM-L-6-v2",
  "documents": 28,
  "chunks_by_strategy": {
    "fixed-256": 88,
    "recursive-512": 56,
    "section-aware-semantic": 168
  }
}
```

---

### `POST /v1/documents`
Ingest one or more documents, chunking and embedding them into SQLite across the requested chunking strategies.

**Request Body**
```json
{
  "documents": [
    {
      "doc_id": "RFC-099",
      "title": "Example Service Spec",
      "service": "example-svc",
      "doc_type": "RFC",
      "version": "v1.0",
      "status": "active",
      "updated": "2026-11-01",
      "owner": "Core Platform",
      "content": "# Example Service Spec\n\n## Configuration\nPort 8443..."
    }
  ],
  "strategies": ["fixed-256", "recursive-512", "section-aware-semantic"]
}
```

**Response `200 OK`**
```json
{
  "documents_ingested": 1,
  "chunks_by_strategy": {
    "fixed-256": 1,
    "recursive-512": 1,
    "section-aware-semantic": 1
  }
}
```

**Errors**: `422 Unprocessable Entity` on invalid schema or empty document list.

---

### `GET /v1/documents`
List metadata for all indexed documents and per-strategy chunk totals.

**Response `200 OK`**
```json
{
  "count": 28,
  "chunks_by_strategy": {
    "fixed-256": 88,
    "recursive-512": 56,
    "section-aware-semantic": 168
  },
  "documents": [
    {
      "doc_id": "RFC-001",
      "title": "Ledger Core Raft Sharding and Epoch Fencing",
      "service": "ledger-core",
      "doc_type": "RFC",
      "version": "v3.2",
      "status": "active",
      "updated": "2026-10-14",
      "owner": "Payments Infra"
    }
  ]
}
```

---

### `POST /v1/search`
Run retrieval against a specific chunking strategy and retrieval pipeline.

**Request Body**
```json
{
  "query": "What does ERR_SHARD_EPOCH_MISMATCH mean in ledger-core?",
  "chunker": "section-aware-semantic",
  "pipeline": "hybrid_rerank",
  "top_k": 5,
  "penalize_deprecated": true
}
```

- `chunker`: `"fixed-256" | "recursive-512" | "section-aware-semantic"`
- `pipeline`: `"bm25" | "vector" | "hybrid" | "hybrid_rerank"`
- `top_k`: integer `1..20` (default `5`)
- `penalize_deprecated`: boolean (default `false`); attenuates chunks whose `status == "deprecated"`.

**Response `200 OK`**
```json
{
  "query": "What does ERR_SHARD_EPOCH_MISMATCH mean in ledger-core?",
  "chunker": "section-aware-semantic",
  "pipeline": "hybrid_rerank",
  "latency_ms": 48.2,
  "hits": [
    {
      "chunk_id": "RFC-001::section-aware-semantic::02",
      "doc_id": "RFC-001",
      "title": "Ledger Core Raft Sharding and Epoch Fencing",
      "service": "ledger-core",
      "status": "active",
      "section": "Error Codes and Fencing",
      "text": "[RFC-001 | ...] When a partitioned former leader...",
      "score": 0.9964,
      "bm25_score": 21.84,
      "vector_score": 0.812,
      "rrf_score": 0.032787,
      "rerank_score": 0.9964,
      "rank": 1
    }
  ]
}
```

---

### `POST /v1/query`
Run retrieval followed by grounded answer generation via the configured `LLMClient` (`HF_TOKEN` for Hugging Face Router, or `RAG_LLM_PROVIDER=bedrock` for Amazon Bedrock).

**Request Body**
```json
{
  "query": "Which gRPC port does ledger-core listen on?",
  "chunker": "section-aware-semantic",
  "pipeline": "hybrid_rerank",
  "top_k": 5,
  "penalize_deprecated": true
}
```

**Response `200 OK`**
```json
{
  "query": "Which gRPC port does ledger-core listen on?",
  "chunker": "section-aware-semantic",
  "pipeline": "hybrid_rerank",
  "answer": "Ledger Core binds its gRPC listener to port 9443 with mutual TLS enforced via SPIFFE workload certificates [RFC-001::section-aware-semantic::01].",
  "model": "meta-llama/Llama-3.1-8B-Instruct",
  "retrieval_latency_ms": 49.1,
  "generation_latency_ms": 412.5,
  "prompt_tokens": 810,
  "completion_tokens": 38,
  "hits": [...]
}
```

**Errors**: `503 Service Unavailable` if `HF_TOKEN` is missing or the upstream inference provider fails after retries.

---

### `POST /v1/eval/run`
Evaluate a `(question, answer, contexts)` triple with the live Ragas-style evaluator (`Faithfulness`, `Answer Relevancy`, `Context Precision`).

**Request Body**
```json
{
  "question": "Which port does ledger-core listen on?",
  "answer": "Ledger Core listens on gRPC port 9443 with mutual TLS.",
  "contexts": [
    "The gRPC listener binds to port 9443 with mutual TLS enforced via SPIFFE workload certificates."
  ]
}
```

**Response `200 OK`**: `RagasResult` JSON containing `faithfulness`, `answer_relevancy`, `answer_relevancy_llm`, `context_precision`, `claim_verdicts`, `chunk_verdicts`, `reverse_questions`, token usage, and cost.

**Errors**: `503 Service Unavailable` if evaluator LLM credentials are missing or upstream fails.

---

### `GET /v1/results`
Returns the latest benchmark summary (`bench/results/results.json`).

### `GET /v1/traces`
Returns all per-query live evaluation traces (`bench/results/live_eval_traces.jsonl`).

### `GET /architecture.svg`
Returns the rendered Excalidraw architecture SVG (`doc/architecture.svg`).
