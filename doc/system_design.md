# System Design — RAG With Real Evals

## 1. Problem Statement and Goals

Retrieval-augmented generation (RAG) pipelines degrade silently when chunk boundaries sever headers from operational parameters, when dense embeddings miss exact error codes or CLI flags, or when deprecated documentation accumulates in the index alongside active specifications.

This repository implements a standalone, inspectable RAG retrieval and evaluation service designed to measure each design choice quantitatively:

1. **Three document chunking strategies** (`fixed-256`, `recursive-512`, `section-aware-semantic`) stored side by side in SQLite so retrieval ablations run over identical source documents.
2. **Four retrieval pipelines** (`bm25`, `vector`, `hybrid`, `hybrid_rerank`) combining Okapi BM25, real 384-dimensional ONNX dense embeddings (`BAAI/bge-small-en-v1.5`), Reciprocal Rank Fusion (`RRF(k=60)`), and a real ONNX cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`).
3. **One deliberately injected corpus failure**: injecting 10 near-duplicate contradictory `deprecated` documents covering 22 of the 50 golden questions to measure retrieval degradation (`Distractor@1`, `Distractor@5`, `Recall@1`, `MRR@5`) and mitigation via section provenance breadcrumbs and deprecation-aware reranking.
4. **Two-stage evaluation**: deterministic IR metrics paired with live Ragas-style generation evaluation (`Faithfulness`, `Answer Relevancy`, `Context Precision`) executed against real models on Hugging Face Inference Router (`meta-llama/Llama-3.1-8B-Instruct` for grounded generation; `Qwen/Qwen2.5-72B-Instruct` as judge).

## 2. Architecture and Component Responsibilities

See [`architecture.svg`](architecture.svg) (source: [`architecture.excalidraw`](architecture.excalidraw)).

| Module | Responsibility |
|---|---|
| `src/rag_evals/chunking.py` | Implements `fixed-256`, `recursive-512`, and `section-aware-semantic` chunkers with token estimation and provenance breadcrumbs. |
| `src/rag_evals/bm25.py` | From-scratch Okapi BM25 (`k1=1.5`, `b=0.75`) with dual-granularity technical tokenization preserving error codes (`ERR_*`), CLI flags (`--flag=val`), paths, and alphanumeric sub-tokens. |
| `src/rag_evals/embeddings.py` | `Embedder` protocol, `FastEmbedder` (`BAAI/bge-small-en-v1.5`, 384-d L2-normalized ONNX), and `OfflineTestEmbedder` (strictly for offline CI tests). |
| `src/rag_evals/vector_store.py` | SQLite persistence for documents, chunks, and float32 vector blobs; builds per-strategy in-memory numpy matrices and BM25 indexes. |
| `src/rag_evals/reranker.py` | `CrossEncoderReranker` (`Xenova/ms-marco-MiniLM-L-6-v2`) scoring `(query, chunk)` pairs with sigmoid calibration and optional `deprecated` status attenuation (`* 0.35`). |
| `src/rag_evals/retrieval.py` | Orchestrates `bm25`, `vector`, `hybrid` (RRF `k=60`), and `hybrid_rerank` (top-12 RRF pool -> cross-encoder top-k). |
| `src/rag_evals/baseline/naive_rag.py` | Explicit naive baseline (`fixed-256` + `vector`-only) isolated for reproducible comparison. |
| `src/rag_evals/llm.py` | `LLMClient` protocol with `HFRouterClient` (`router.huggingface.co`), optional `BedrockClient` (`boto3` Converse), and `FakeLLMClient` (tests only). |
| `src/rag_evals/generator.py` | Grounded prompt formatter and answer generator requiring inline `[chunk_id]` citations and active-doc preference. |
| `src/rag_evals/metrics.py` | Deterministic IR metrics (`Recall@1/3/5`, `Section Recall@1/5`, `MRR@5`, `NDCG@5`, `Distractor@1/5`) and two-call blind `RagasEvaluator`. |
| `src/rag_evals/api.py` | FastAPI HTTP service exposing ingest, search, RAG query, eval, artifact endpoints, and the static inspector UI. |

## 3. Data Model (SQLite)

Two tables persisted in SQLite (`PRAGMA foreign_keys = ON`):

- `documents(doc_id PK, title, service, doc_type, version, status, updated, owner, content)`
- `chunks(chunk_id PK, doc_id FK, title, service, status, section, strategy, chunk_index, token_count, text, embedding BLOB, dim)`

Embeddings are stored as little-endian float32 byte buffers (`dim = 384`, 1,536 bytes per chunk). On startup or ingest, each strategy's vectors are loaded into a contiguous L2-normalized `numpy.ndarray`, making cosine similarity a single BLAS matrix-vector product (`matrix @ q_vec`).

## 4. Request and Evaluation Sequence

```mermaid
sequenceDiagram
    participant C as Client / Benchmark
    participant API as FastAPI Service
    participant ST as SQLite + Indexes
    participant CE as Cross-Encoder ONNX
    participant GEN as HF Router (Llama-3.1-8B)
    participant EV as HF Router (Qwen2.5-72B)

    C->>API: POST /v1/query (query, chunker, pipeline)
    par Lexical + Dense Retrieval
        API->>ST: Okapi BM25 top-12
        API->>ST: Dense Cosine top-12 (bge-small-en-v1.5)
    end
    API->>API: Reciprocal Rank Fusion (k=60)
    API->>CE: Rerank top-12 (query, chunk) pairs (+ deprecation guard)
    CE-->>API: Ranked top-5 chunks
    API->>GEN: Grounded prompt with [chunk_id] excerpts
    GEN-->>API: Cited technical answer + usage
    API-->>C: QueryResponse

    opt Live Ragas Evaluation
        C->>EV: Call 1 (blind to context): extract atomic claims + 2 reverse questions
        EV-->>C: claims[], reverse_questions[], direct_relevancy
        C->>ST: Embed reverse_questions & original question -> Answer Relevancy
        C->>EV: Call 2 (with top-5 chunks): verify claims + judge per-chunk relevance
        EV-->>C: Faithfulness = supported/total, Context Precision@5
    end
```

## 5. Evaluation Methodology

### Deterministic IR Metrics
- **Recall@k** (`k in {1, 3, 5}`): Fraction of ground-truth relevant document IDs retrieved in the top `k` hits.
- **Section Recall@k**: `1.0` if any hit in top `k` matches both a ground-truth `doc_id` and exact `relevant_section`.
- **MRR@5**: Reciprocal rank (`1 / rank`) of the first relevant document in top 5.
- **NDCG@5**: Binary-relevance NDCG deduplicated by `doc_id` so multiple chunks from the same document cannot inflate DCG above `1.0`.
- **Distractor@k**: Share of top-`k` hits whose document `status == "deprecated"`.

### Live Ragas Metrics (Unbiased Two-Call Protocol)
1. **Call 1 (Blind to retrieved context)**: `Qwen/Qwen2.5-72B-Instruct` receives only `(question, generated_answer)`. It extracts 1–6 atomic factual claims, generates 2 reverse questions that the answer addresses, and assigns a direct relevancy score. Keeping Call 1 blind to context prevents claim extraction from omitting hallucinated statements.
2. **Answer Relevancy**: Computes mean cosine similarity between the original question and the generated reverse questions using `BAAI/bge-small-en-v1.5`, gated by non-refusal check.
3. **Call 2 (Context-grounded verification)**: `Qwen/Qwen2.5-72B-Instruct` receives `(question, numbered top-5 chunks, atomic claims)`. It verifies each claim strictly against the chunks (`Faithfulness = supported_claims / total_claims`) and assigns binary relevance `v_i` to each chunk rank `1..5`, from which authentic rank-weighted `Context Precision@5 = sum(Precision@i * v_i) / sum(v_i)` is computed.

## 6. Failure Modes and Mitigations

| Failure Mode | Trigger | Observable Impact | Mitigation in This Repo |
|---|---|---|---|
| **Chunk header loss** | Fixed-window chunking (`fixed-256`) slices mid-document | Chunks 2–4 lose service name, doc ID, and `status` | `section-aware-semantic` prepends `[doc_id \| title \| service \| status \| section]` to every chunk |
| **Identifier vocabulary gap** | Pure dense embeddings on rare error codes (`ERR_*`) or CLI flags | Embedding model conflates neighboring services | Hybrid RRF fuses dual-granularity Okapi BM25 with dense cosine rankings |
| **Stale / deprecated corpus pollution** | Superseded v1/v2 RFCs remain indexed alongside active v3 docs | High lexical & semantic overlap causes deprecated flags/ports to outrank active docs | Breadcrumbs preserve `status: deprecated` in text + cross-encoder reranker with deprecation attenuation (`* 0.35`) |
| **Upstream LLM rate limits (429/5xx)** | Concurrent benchmark evaluation against HF Router | Transient HTTP failures or timeouts | `HFRouterClient` implements exponential backoff with jitter and `Retry-After` handling |
| **Judge JSON formatting drift** | Evaluator model wraps JSON in Markdown code fences | Naive `json.loads` crashes | `parse_json_object()` strips fences and locates balanced root JSON object |
