# System Design — RAG With Real Evals

## 1. Problem Statement, Requirements, and Non-Goals

Retrieval-augmented generation (RAG) pipelines degrade silently when chunk boundaries sever headings from operational parameters, when dense embeddings miss exact error codes or CLI flags, or when deprecated documentation accumulates in the index alongside active specifications.

### Functional Requirements
1. **Side-by-side chunking ablation:** Index identical documents under `fixed-256`, `recursive-512`, and `section-aware-semantic` in SQLite so retrieval comparisons run on identical corpora.
2. **Composable retrieval pipelines:** Expose `bm25`, `vector`, `hybrid` (`RRF(k=60)`), and `hybrid_rerank` (top-12 RRF pool scored by ONNX cross-encoder `Xenova/ms-marco-MiniLM-L-6-v2` with optional `0.35x` deprecation guard).
3. **Controlled corpus-pollution stress test:** Inject 10 near-duplicate contradictory `deprecated` documents targeting 22 of 50 golden questions and measure `Recall@1`, `Section Recall@1`, `MRR@5`, `Distractor@1`, and `Distractor@5`.
4. **Two-stage evaluation:** Pair deterministic IR metrics with a live, reimplemented Ragas-style evaluator (`Faithfulness`, `Answer Relevancy`, `Context Precision@5`) and persist full per-query traces for inspection.
5. **Static & local inspectability:** Serve the inspector UI both from FastAPI (`/`) and as zero-backend static assets (e.g., AWS S3 + CloudFront) using relative `./data/...` and `./architecture.svg` paths.

### Non-Goals
- **Horizontal / million-doc ANN indexing:** In-memory numpy exact cosine scan targets small-to-medium internal engineering corpora (`<50k` chunks); larger corpora require HNSW (`pgvector` / Qdrant).
- **Online synchronous LLM judging:** Two-call `Qwen2.5-72B` evaluation (`~17.7 s` p50) is an offline regression/CI gate, never a live user-request path.
- **Multi-tenant RBAC or ACL-filtered retrieval:** Out of scope for this standalone evaluation harness.
- **Automatic staleness detection on unlabeled docs:** The deprecation guard relies on explicit document `status` metadata; detecting unflagged stale docs requires temporal/citation graph analysis outside this implementation.

## 2. Architecture and Component Responsibilities

See [`architecture.svg`](architecture.svg) (source: [`architecture.excalidraw`](architecture.excalidraw)).

| Module | Responsibility |
|---|---|
| `src/rag_evals/chunking.py` | Implements `fixed-256`, `recursive-512`, and `section-aware-semantic` chunkers with token estimation and provenance breadcrumbs `[doc_id \| title \| service \| status \| version \| section]`. |
| `src/rag_evals/bm25.py` | From-scratch Okapi BM25 (`k1=1.5`, `b=0.75`) with dual-granularity technical tokenization preserving error codes (`ERR_*`), CLI flags (`--flag=val`), paths, and alphanumeric sub-tokens. |
| `src/rag_evals/embeddings.py` | `Embedder` protocol, `FastEmbedder` (`BAAI/bge-small-en-v1.5`, 384-d L2-normalized ONNX), and `OfflineTestEmbedder` (offline CI tests only). |
| `src/rag_evals/vector_store.py` | SQLite persistence for documents, chunks, and float32 vector blobs; builds per-strategy in-memory numpy matrices and BM25 indexes. |
| `src/rag_evals/reranker.py` | `CrossEncoderReranker` (`Xenova/ms-marco-MiniLM-L-6-v2`) scoring `(query, chunk)` pairs with sigmoid calibration and optional `deprecated` status attenuation (`* 0.35`). |
| `src/rag_evals/retrieval.py` | Orchestrates `bm25`, `vector`, `hybrid` (RRF `k=60`), and `hybrid_rerank` (top-12 RRF pool -> cross-encoder top-k). |
| `src/rag_evals/baseline/naive_rag.py` | Explicit naive baseline (`fixed-256` + `vector`-only) isolated for reproducible comparison. |
| `src/rag_evals/llm.py` | `LLMClient` protocol with `HFRouterClient` (`router.huggingface.co`), optional `BedrockClient` (`boto3` Converse), and `FakeLLMClient` (tests only). |
| `src/rag_evals/generator.py` | Grounded prompt formatter and answer generator requiring inline `[<chunk_id>]` citations and active-doc preference. |
| `src/rag_evals/metrics.py` | Deterministic IR metrics (`Recall@1/3/5`, `Section Recall@1/5`, `MRR@5`, `NDCG@5`, `Distractor@1/5`) and two-call blind `RagasEvaluator` (Ragas-style, reimplemented). |
| `src/rag_evals/api.py` | FastAPI HTTP service exposing ingest, search, RAG query, eval, artifact endpoints, and the static inspector UI. |

## 3. Data Model, Schema Evolution, and Status Lifecycle

Two tables are persisted in SQLite (`PRAGMA foreign_keys = ON`):

- `documents(doc_id PK, title, service, doc_type, version, status, updated, owner, content)`
- `chunks(chunk_id PK, doc_id FK, title, service, status, section, strategy, chunk_index, token_count, text, embedding BLOB, dim)`

Embeddings are stored as little-endian float32 byte buffers (`dim = 384`, 1,536 bytes per chunk). On startup or ingest, each strategy's vectors are loaded into a contiguous L2-normalized `numpy.ndarray`, making cosine similarity a single BLAS matrix-vector product (`matrix @ q_vec`).

### Known Schema & Lifecycle Constraints
- **Embedding model provenance:** The `chunks` table stores `dim` (`384`) but not `embedder_model`. Switching to another 384-d model against an existing SQLite file would silently mix incompatible vector spaces; production deployments should add an `embedder_model TEXT NOT NULL` column (or key tables by `(strategy, embedder_model)`) and fail fast on mismatch.
- **Document status lifecycle:** Because `section-aware-semantic` bakes `status` and `version` into each chunk's breadcrumb prefix (`[doc_id | title | service | status | version | section]`), transitioning a document from `active` to `deprecated` cannot be done with a metadata-only `UPDATE documents SET status = 'deprecated'`. It requires deleting/re-chunking the document, re-embedding its chunks, and rebuilding the in-memory BM25 index so lexical/dense representations and `chunks.status` stay consistent.

## 4. Request and Evaluation Sequence

```mermaid
sequenceDiagram
    participant C as Client / Benchmark
    participant API as FastAPI Service
    participant EMB as Embedder (bge-small-en-v1.5)
    participant ST as SQLite + BM25/NumPy Indexes
    participant CE as Cross-Encoder ONNX
    participant GEN as HF Router (Llama-3.1-8B)
    participant EV as HF Router (Qwen2.5-72B)

    C->>API: POST /v1/query (query, chunker, pipeline)
    API->>EMB: Encode query -> 384-d L2 vector
    EMB-->>API: q_vec
    par Lexical + Dense Retrieval
        API->>ST: Okapi BM25 top-12
        API->>ST: Dense Cosine top-12 (matrix @ q_vec)
    end
    API->>API: Reciprocal Rank Fusion (k=60)
    API->>CE: Rerank top-12 (query, chunk) pairs (+ 0.35x deprecation guard)
    CE-->>API: Ranked top-5 chunks
    API->>GEN: Grounded prompt with [chunk_id] + status headers
    GEN-->>API: Cited technical answer + usage
    API-->>C: QueryResponse

    opt Offline Ragas-Style Evaluation
        C->>EV: Call 1 (blind to context): extract atomic claims + 2 reverse questions
        EV-->>C: claims[], reverse_questions[], direct_relevancy
        C->>EMB: Embed reverse_questions & original question -> Answer Relevancy
        EMB-->>C: cosine similarities
        C->>EV: Call 2 (with top-5 chunks): verify claims + judge per-chunk relevance
        EV-->>C: Faithfulness = supported/total, Context Precision@5
    end
```

## 5. Alternatives Considered

| Decision | Chosen Approach | Alternatives Considered | Why Chosen / Trade-off |
|---|---|---|---|
| **Handling deprecated docs** | Soft score attenuation (`* 0.35` on cross-encoder sigmoid) | (1) Hard filter `status == "active"`, (2) Recency decay by `updated` timestamp, (3) Ingest-time deduplication / tombstone | Hard filtering makes historical/migration questions unanswerable; recency decay penalizes stable long-lived RFCs; ingest-time dedup requires reliable supersession links. Soft attenuation demotes stale docs out of rank 1 (`0/22`) while leaving them retrievable, at the cost of still keeping some stale chunks in ranks 2–5 (`10.0%` targeted `Distractor@5`) and requiring accurate `status` tags. |
| **Chunking strategy** | Markdown `section-aware-semantic` with provenance breadcrumb | Fixed sliding windows (`fixed-256`), recursive paragraph split (`recursive-512`), section boundaries without breadcrumbs | Preserves section coherence and keeps chunk length short (`112.7` avg tokens vs `214.1` / `335.8`), cutting CPU cross-encoder latency `3.6x` vs `recursive-512` and generator prompt tokens by `34.9%`. Trade-off: couples boundary and breadcrumb effects and requires re-embedding on metadata updates. |
| **Two-stage fusion** | Top-12 RRF (`k=60`) -> ONNX cross-encoder (`ms-marco-MiniLM-L-6-v2`) | BM25-only, dense-only, linear score interpolation | `k=60` RRF compresses 12-deep lists into a narrow `1/61..1/72` range and does not beat BM25 alone on this corpus, but acts as a recall-oriented candidate union feeding the cross-encoder, which delivers the actual precision lift (`Section R@1` `82.0%` clean, `90.9%` targeted) at `+445 ms` p50 CPU cost. |

## 6. Evaluation Methodology and Caveats

### Deterministic IR Metrics
- **Recall@k** (`k in {1, 3, 5}`): Fraction of ground-truth relevant document IDs retrieved in the top `k` hits.
- **Section Recall@k**: `1.0` if any hit in top `k` matches both a ground-truth `doc_id` and exact `relevant_section`. *Caveat:* `_infer_section_for_slice` assigns each fixed-window slice one heading by midpoint, which penalizes `fixed-256` even when the answer span sits inside the slice. A chunker-independent answer-span Recall@k metric is recommended for future runs.
- **MRR@5**: Reciprocal rank (`1 / rank`) of the first relevant document in top 5.
- **NDCG@5**: Binary-relevance NDCG deduplicated by `doc_id` so multiple chunks from the same document cannot inflate DCG above `1.0`.
- **Distractor@k**: Share of top-`k` hits whose document `status == "deprecated"`.

### Live Ragas-Style Metrics (Reimplemented Two-Call Protocol)
1. **Call 1 (Blind to retrieved context):** `Qwen/Qwen2.5-72B-Instruct` receives only `(question, generated_answer)`. It extracts 1–6 atomic factual claims, generates 2 reverse questions, and assigns a direct relevancy score. Keeping Call 1 blind to context prevents claim extraction from omitting ungrounded statements.
2. **Answer Relevancy:** Mean cosine similarity between the original question and the generated reverse questions via `BAAI/bge-small-en-v1.5`, gated by non-refusal check.
3. **Call 2 (Context-grounded verification):** `Qwen/Qwen2.5-72B-Instruct` receives `(question, numbered top-5 chunks, atomic claims)`. It verifies each claim against the chunks (`Faithfulness = supported_claims / total_claims`) and assigns binary relevance `v_i` to ranks `1..5`, computing rank-weighted `Context Precision@5 = sum(Precision@i * v_i) / sum(v_i)`.
4. **Known methodological limitations:** Faithfulness measures grounding against retrieved context, not factual correctness against active ground truth (a model faithfully quoting a stale chunk scores `100%` faithful). Furthermore, `generator.py` passes `status={hit.status}` in both arms, which prevented baseline stale rank-1 hits from turning into wrong answers in the recorded run.

## 7. Failure Modes and Mitigations

| Failure Mode | Trigger | Observable Impact | Mitigation / Current State |
|---|---|---|---|
| **Chunk header loss** | Fixed-window chunking (`fixed-256`) slices mid-document | Chunks 2–4 lose service name, doc ID, version, and `status` | `section-aware-semantic` prepends `[doc_id \| title \| service \| status \| version \| section]` to every chunk |
| **Identifier vocabulary gap** | Pure dense embeddings on rare error codes (`ERR_*`) or CLI flags | Dense model conflates neighboring services or legacy docs | Dual-granularity Okapi BM25 fused into top-12 pool + cross-encoder reranking |
| **Stale / deprecated corpus pollution** | Superseded v1/v2 RFCs remain indexed alongside active v3 docs | High lexical & semantic overlap causes deprecated docs to tie or outrank active docs (e.g., `q002` `0.9971` vs `0.9972`) | Cross-encoder reranker + `0.35x` deprecation guard demotes stale chunks (`Distractor@1` `0/22`, targeted `Distractor@5` `18.2% -> 10.0%`) |
| **Mislabeled / missing `status` metadata** | Legacy doc ingested as `status="active"` | Deprecation guard does not trigger | **Unmitigated** in current version; requires ingest-time schema/staleness checks or supersession links |
| **Cross-encoder sequence truncation** | Long chunks (`recursive-512`, `335.8` avg tokens) risk exceeding MiniLM's 512-token input window on tail-heavy sections | Tail tokens can be silently truncated during `(query, chunk)` scoring | `section-aware-semantic` keeps chunks compact (`112.7` avg tokens), staying well under the 512-token limit |
| **Prompt example citation leakage** | Concrete chunk ID in system prompt (`[RFC-001::section-aware-semantic::01]`) | Baseline `q004` hallucinated a `section-aware-semantic` citation ID | Replaced concrete example with generic placeholder `[<chunk_id>]` in `generator.py` |
| **Zero-claim abstention false positive** | Judge extracts `0` claims from a non-refusal answer containing `"note"` / `"another"` | Old `"not" in answer.lower()` falsely scored faithfulness `1.0` | Replaced with word-boundary abstention regex in `metrics.py` (`test_ragas_zero_claim_refusal_avoids_substring_false_positive`) |
| **Upstream LLM rate limits (429/5xx)** | Concurrent evaluation against external inference router | Transient HTTP failures or tail latency spikes | `HFRouterClient` applies exponential backoff with jitter and `Retry-After` handling |
| **Judge JSON formatting drift / parse failure** | Evaluator wraps JSON in code fences or emits malformed JSON | Naive `json.loads` crashes; unparseable output raises `ValueError` and fails the sample rather than silently scoring `1.0` | `parse_json_object()` strips fences and locates the balanced root JSON object; CI gates should fail on parse errors |

## 8. CI and Release Gate Policy

- **Every PR (fast, deterministic, offline — `.github/workflows/ci.yml`):**
  - `uv run ruff check .` (zero lint errors)
  - `HF_TOKEN="" uv run pytest -v` (unit + integration + corpus-pollution regression tests using `OfflineTestEmbedder`, `LexicalOverlapReranker`, and `FakeLLMClient`)
- **Proposed pre-release / nightly benchmark gate (policy design, not yet wired in CI):**
  - Targeted `Distractor@1 == 0.0%` (`0/22`) and `Distractor@5 <= 12.0%`
  - Polluted `Recall@1 >= 98.0%`, `Section Recall@1 >= 80.0%`, `Context Precision@5 >= 95.0%`
  - Micro claim faithfulness `>= 98.0%` and `0` invalid/hallucinated `[chunk_id]` citations
  - Zero judge JSON parse failures across the golden suite
