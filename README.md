# RAG with Real Evals

**Design:** [doc/system_design.md](doc/system_design.md) · **API:** [doc/api.md](doc/api.md) · **External Review:** [doc/fable52_review.md](doc/fable52_review.md)

On a 38-document synthetic engineering corpus with 10 planted stale/deprecated docs (`n=50` single run, 22 distractor-targeted questions, no confidence intervals), naive `fixed-256 + vector` RAG ranks a deprecated doc first on **3 of 22 targeted questions (13.6%)** (`3/50`, `6.0%` overall). Pairing `section-aware-semantic` chunks with an ONNX cross-encoder reranker brings rank-1 stale hits to **0 of 22 (0.0%)**, and a `0.35x` deprecation guard reduces stale chunks inside the top 5 from **18.2% to 10.0%** on targeted queries (**8.0% to 4.4%** overall; naive baseline is **20.9%** targeted / **10.4%** overall). Generated answer faithfulness did not measurably change (`194/196 = 99.0%` vs `189/190 = 99.5%` micro claim faithfulness; `98.3%` vs `99.7%` macro mean — 2 vs 1 unsupported claims, none on stale rank-1 queries). The measured wins are retrieval precision (`Context Precision@5`: `93.4% -> 97.2%`; `Section Recall@1`: `16.0% -> 82.0%`) and **34.9% fewer generator prompt tokens** (`81,876 -> 53,298`), for **~445 ms** more retrieval latency at p50 on CPU (`23.5 ms -> 469.0 ms`).

The service indexes every document under three chunking strategies in SQLite (`fixed-256`, `recursive-512`, `section-aware-semantic`), exposes four retrieval pipelines (`bm25`, `vector`, `hybrid` RRF `k=60`, `hybrid_rerank` using `BAAI/bge-small-en-v1.5` + `Xenova/ms-marco-MiniLM-L-6-v2` via ONNX), includes an isolated naive baseline (`src/rag_evals/baseline/naive_rag.py`), a two-call Ragas-style (reimplemented) evaluator (`meta-llama/Llama-3.1-8B-Instruct` generator, `Qwen/Qwen2.5-72B-Instruct` judge), an optional `BedrockClient` behind the shared `LLMClient` protocol, and a CloudFront-ready static web inspector in `ui/`.

## What this benchmark does not show

- **End-to-end wrong answers from stale docs:** Both arms used `src/rag_evals/generator.py`, which prints `status={hit.status}` on every excerpt header and instructs the model to prefer active documentation. As a result, even on the 3 queries where naive retrieval ranked a deprecated doc first (`q001`, `q002`, `q004`), the generator still emitted the active parameters from lower-ranked chunks (`0` wrong stale-value answers in this run).
- **Large-scale or non-templated retrieval:** Document-level `Recall@5` saturates at `100.0%` across every configuration on 28 distinct services. Single run (`n=50`, `n=22` targeted) with no bootstrap confidence intervals or human-agreement calibration on the LLM judge.
- **Chunker-independent section boundaries:** `Section Recall@1` (`16.0% -> 82.0%`) is partly a midpoint-labeling artifact on fixed-window chunks (`_infer_section_for_slice` assigns one heading per slice, which is why `fixed-256` `Section R@5` is `20–22%` despite `100%` doc `Recall@5`).
- **Isolated RRF or breadcrumb-only wins:** On this corpus, hybrid RRF alone (`64.0%` clean Section R@1; `25.4%` targeted Distractor@5) does not beat BM25 alone (`72.0%` clean Section R@1). The ONNX cross-encoder and deprecation guard drive the ranking improvements, and `section-aware-semantic` changes chunk boundaries and metadata breadcrumbs together (not yet split into separate rows).

## Architecture

![Architecture: ingest across 3 chunkers, hybrid RRF + cross-encoder retrieval, live Ragas-style evaluation, and red dashed stale-corpus pollution failure and mitigation path](doc/architecture.svg)

Drawn in Excalidraw. Source: [`doc/architecture.excalidraw`](doc/architecture.excalidraw); regenerate with `python3 doc/make_architecture.py` and render with `render.mjs`.

- Low-level design, requirements, alternatives, status lifecycle, SQLite schema, sequence diagram, failure modes, and CI gates: [`doc/system_design.md`](doc/system_design.md)
- HTTP API specification: [`doc/api.md`](doc/api.md)
- Staff SWE / AI Hiring Manager review & resolution log: [`doc/fable52_review.md`](doc/fable52_review.md)

## Quickstart

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/). Unit and integration tests run offline without API keys.

```bash
uv sync
HF_TOKEN="" uv run pytest -v                                    # offline unit & integration tests
uv run ruff check .                                             # lint
uv run uvicorn rag_evals.api:app_factory --factory --port 8000
# inspector UI:  http://localhost:8000/      OpenAPI:  http://localhost:8000/docs
```

The static inspector in `ui/` also runs with zero backend (for example on AWS S3 + CloudFront or `python3 -m http.server -d ui 8080`) using bundled `./data/results.json`, `./data/flow.json`, `./data/traces.json`, and `./architecture.svg`.

Search the preloaded 28-document corpus over HTTP:

```bash
curl -s -X POST http://localhost:8000/v1/search \
  -H 'content-type: application/json' \
  -d '{
    "query": "What does ERR_SHARD_EPOCH_MISMATCH mean in ledger-core?",
    "chunker": "section-aware-semantic",
    "pipeline": "hybrid_rerank",
    "top_k": 5
  }'
```

Reproduce the benchmark (requires `HF_TOKEN` for Hugging Face Inference Router):

```bash
export HF_TOKEN="<your-huggingface-token>"
uv run python -m bench.generate_dataset          # deterministic seed 20261209
uv run python -m bench.run_benchmark             # writes bench/results/ & ui/data/
uv run python -m bench.export_flow               # exports 12-candidate ONNX flow replay -> ui/data/flow.json
uv run python -m bench.render_readme             # rewrites the Results block below from results.json
```

To use Amazon Bedrock instead of Hugging Face Inference Router for `/v1/query` or `/v1/eval/run`, install the `aws` extra (`uv sync --extra aws`) and set `RAG_LLM_PROVIDER=bedrock` with `BEDROCK_LLM_MODEL_ID` and `AWS_REGION`.

## Results

All tables below are generated from [`bench/results/results.json`](bench/results/results.json) by `bench/render_readme.py`, with per-query traces in [`bench/results/live_eval_traces.jsonl`](bench/results/live_eval_traces.jsonl).

<!-- results:start -->
Generated by `bench/render_readme.py` from `bench/results/results.json` (single run, finished 2026-12-09T06:32:21Z, 881.5 s, macOS-26.6.2-arm64-arm-64bit-Mach-O, Python 3.13.15; no confidence intervals).

Dataset: 28 active engineering docs (12,909 words), 10 injected stale/deprecated distractor docs (1,718 words), 50 labeled golden questions (22 distractor-targeted), seed `20261209`.
Models: dense embedder `BAAI/bge-small-en-v1.5` (384-d ONNX), cross-encoder reranker `Xenova/ms-marco-MiniLM-L-6-v2` (ONNX).

### 1. Retrieval and chunking ablation (clean corpus, n=50)

| Chunker | Pipeline | Chunks | Avg tokens | Recall@1 | Recall@5 | Sec R@1 | Sec R@5 | MRR@5 | NDCG@5 | p50 / p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed-256` | `bm25` | 88 | 216.6 | 100.0% (50/50) | 100.0% | 16.0% (8/50) | 22.0% | 100.0% | 100.0% | 0.2 / 0.5 |
| `fixed-256` | `vector` | 88 | 216.6 | 98.0% (49/50) | 100.0% | 16.0% (8/50) | 20.0% | 99.0% | 99.3% | 30.2 / 46.3 |
| `fixed-256` | `hybrid` | 88 | 216.6 | 100.0% (50/50) | 100.0% | 14.0% (7/50) | 22.0% | 100.0% | 100.0% | 24.1 / 32.2 |
| `fixed-256` | `hybrid_rerank` | 88 | 216.6 | 100.0% (50/50) | 100.0% | 18.0% (9/50) | 20.0% | 100.0% | 100.0% | 911.6 / 1477.6 |
| `recursive-512` | `bm25` | 56 | 335.8 | 100.0% (50/50) | 100.0% | 32.0% (16/50) | 34.0% | 100.0% | 100.0% | 0.2 / 0.8 |
| `recursive-512` | `vector` | 56 | 335.8 | 98.0% (49/50) | 100.0% | 34.0% (17/50) | 34.0% | 99.0% | 99.3% | 29.3 / 52.6 |
| `recursive-512` | `hybrid` | 56 | 335.8 | 100.0% (50/50) | 100.0% | 34.0% (17/50) | 34.0% | 100.0% | 100.0% | 19.9 / 52.3 |
| `recursive-512` | `hybrid_rerank` | 56 | 335.8 | 98.0% (49/50) | 100.0% | 32.0% (16/50) | 34.0% | 99.0% | 99.3% | 1389.4 / 2052.2 |
| `section-aware-semantic` | `bm25` | 168 | 120.0 | 100.0% (50/50) | 100.0% | 72.0% (36/50) | 98.0% | 100.0% | 100.0% | 0.4 / 0.8 |
| `section-aware-semantic` | `vector` | 168 | 120.0 | 98.0% (49/50) | 100.0% | 64.0% (32/50) | 98.0% | 99.0% | 99.3% | 17.5 / 24.1 |
| `section-aware-semantic` | `hybrid` | 168 | 120.0 | 98.0% (49/50) | 100.0% | 64.0% (32/50) | 100.0% | 99.0% | 99.3% | 21.4 / 31.0 |
| `section-aware-semantic` | `hybrid_rerank` | 168 | 120.0 | 100.0% (50/50) | 100.0% | 82.0% (41/50) | 100.0% | 100.0% | 100.0% | 389.8 / 556.4 |

### 2. Injected failure: stale/deprecated corpus pollution (+10 contradictory docs)

Subset of 22 questions directly targeted by near-duplicate stale distractors (primary stress set):

| Configuration | Recall@1 | Sec R@1 | MRR@5 | Distractor@1 | Distractor@5 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Naive baseline (fixed-256 + vector) | 86.4% (19/22) | 13.6% (3/22) | 93.2% | 13.6% (3/22) | 20.9% | 23.6 |
| fixed-256 + hybrid_rerank (no guard) | 90.9% (20/22) | 18.2% (4/22) | 95.5% | 9.1% (2/22) | 20.9% | 763.3 |
| section-aware + vector (no guard) | 95.5% (21/22) | 63.6% (14/22) | 97.7% | 4.5% (1/22) | 24.6% | 16.2 |
| section-aware + hybrid RRF (no guard) | 95.5% (21/22) | 77.3% (17/22) | 97.7% | 4.5% (1/22) | 25.4% | 19.6 |
| section-aware + hybrid_rerank (no guard) | 100.0% (22/22) | 90.9% (20/22) | 100.0% | 0.0% (0/22) | 18.2% | 505.5 |
| section-aware + hybrid_rerank + deprecation guard | 100.0% (22/22) | 90.9% (20/22) | 100.0% | 0.0% (0/22) | 10.0% | 665.3 |

All 50 questions (38 indexed documents: 28 active + 10 stale/deprecated):

| Configuration | Recall@1 | Sec R@1 | MRR@5 | Distractor@1 | Distractor@5 | p50 ms |
|---|---:|---:|---:|---:|---:|---:|
| Naive baseline (fixed-256 + vector) | 92.0% (46/50) | 16.0% (8/50) | 96.0% | 6.0% (3/50) | 10.4% | 23.5 |
| fixed-256 + hybrid_rerank (no guard) | 96.0% (48/50) | 18.0% (9/50) | 98.0% | 4.0% (2/50) | 10.0% | 806.9 |
| section-aware + vector (no guard) | 96.0% (48/50) | 62.0% (31/50) | 98.0% | 2.0% (1/50) | 10.8% | 17.9 |
| section-aware + hybrid RRF (no guard) | 96.0% (48/50) | 66.0% (33/50) | 98.0% | 4.0% (2/50) | 11.6% | 20.6 |
| section-aware + hybrid_rerank (no guard) | 100.0% (50/50) | 82.0% (41/50) | 100.0% | 0.0% (0/50) | 8.0% | 441.6 |
| section-aware + hybrid_rerank + deprecation guard | 100.0% (50/50) | 82.0% (41/50) | 100.0% | 0.0% (0/50) | 4.4% | 469.0 |

### 3. Live Ragas-style (reimplemented) generation and faithfulness evaluation

Provider: `Hugging Face Inference Router (https://router.huggingface.co/v1/chat/completions)`. Generator: `meta-llama/Llama-3.1-8B-Instruct`. Judge: `Qwen/Qwen2.5-72B-Instruct`. Corpus mode: `polluted` (`n=50` questions, single run). Per-query traces saved in `bench/results/live_eval_traces.jsonl`.

| Metric | Naive baseline (`fixed-256 + vector-only (top-5)`) | System (`section-aware-semantic + hybrid_rerank + deprecation guard (top-5)`) | Delta |
|---|---:|---:|---:|
| Recall@1 | 92.0% (46/50) | 100.0% (50/50) | +8.0 pp |
| Recall@5 | 100.0% | 100.0% | 0.0 pp |
| Section Recall@1 | 16.0% (8/50) | 82.0% (41/50) | +66.0 pp |
| MRR@5 | 96.0% | 100.0% | +4.0 pp |
| Distractor@1 (lower is better) | 6.0% (3/50) | 0.0% (0/50) | -6.0 pp |
| Faithfulness (macro mean) | 98.3% | 99.7% | +1.3 pp |
| Micro claim faithfulness | 99.0% (194/196) | 99.5% (189/190) | +0.5 pp |
| Answer Relevancy (embedding) | 84.5% | 84.5% | +0.1 pp |
| Answer Relevancy (LLM judge) | 99.4% | 99.4% | 0.0 pp |
| Context Precision@5 | 93.4% | 97.2% | +3.8 pp |
| Generator prompt tokens | 81,876 | 53,298 | -34.9% |
| Generator latency p50 / p95 | 801 / 6169 ms | 735 / 1168 ms | — |
| Total tokens (gen + judge) | 229,653 | 169,071 | — |
| Upstream HF Router cost (USD) | $0.0573 | $0.0444 | — |
<!-- results:end -->

### Reading the numbers honestly

- **Where the ranking win actually comes from (Cross-Encoder + Guard, not RRF alone).** On the clean corpus, `section-aware-semantic` + `bm25` achieves `100.0%` (50/50) doc Recall@1 and `72.0%` (36/50) Section R@1 in `0.4 ms` p50, outperforming `hybrid` RRF (`98.0%` R@1, `64.0%` Section R@1). With `k=60` over 12-deep lists, RRF scores compress into `1/61..1/72` (close to a tie-breaking vote), and under pollution `hybrid` RRF without reranking has the highest targeted `Distractor@5` (`25.4%`). The ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) is what lifts `Section R@1` to `82.0%` (41/50 clean; `90.9%` = 20/22 targeted) and eliminates rank-1 stale hits (`0/22`).
- **Why the deprecation guard matters despite identical rank-1 scores.** On `q002` (`--wal-sync-interval-ms` and gRPC port for `ledger-core`), BM25 actually scores the deprecated doc higher (`40.15` vs `36.65`), and the unguarded cross-encoder is a `0.0001` coin flip (`0.9972` active vs `0.9971` stale). Multiplying `status == "deprecated"` scores by `0.35` demotes `RFC-001-LEGACY` to `0.3490` (still present at rank 2, dimmed — demoted rather than deleted) and cuts `Distractor@5` from `18.2%` to `10.0%` on targeted queries (`8.0%` to `4.4%` overall).
- **Generation faithfulness, token budget, and citations.** Across 50 polluted queries, macro faithfulness moves `98.3% -> 99.7%` and micro claim faithfulness moves `99.0% (194/196) -> 99.5% (189/190)` — just 2 unsupported claims in baseline (`q013`, `q032`) vs 1 in system (`q047`), none caused by rank-1 stale hits. Shorter section chunks (`112.7` vs `214.1` avg tokens) cut generator prompt tokens by `34.9%` (`81,876 -> 53,298`) and upstream HF Router cost from `$0.0573` to `$0.0444`. A post-hoc citation audit of the recorded traces also found 1 hallucinated chunker-name citation on baseline `q004` (`[RFC-003::section-aware-semantic::01]`, mimicking the `::section-aware-semantic::` format from the old prompt example, now replaced with `[<chunk_id>]` for future runs) plus 4 multi-ID bracketed citations on baseline vs `0` on system.
- **Latency caveats and measurement noise.** Pure BM25 runs in `0.2–0.4 ms` p50 and dense vector runs in `17.5–30.2 ms` p50 on CPU (`fixed-256` hybrid `24.1 ms` < vector `30.2 ms` reflects run-order warm-up). ONNX cross-encoder reranking over top-12 candidates adds `389.8 ms` p50 on `section-aware-semantic` (`911.6 ms` on `fixed-256`, `1,389.4 ms` on `recursive-512`); shorter chunks make CPU cross-encoder scoring `3.6x` faster than `recursive-512`. On targeted queries, the `505.5 -> 665.3 ms` difference with vs without the guard is CPU measurement noise for a single scalar multiply, `clean_ingest_ms` (`133.3 s` for 312 chunks) includes cold ONNX model loading/initialization, and generator p95 (`6,169 -> 1,168 ms`, vs p50 `801 -> 735 ms`) at `n=50` on a shared external inference router reflects tail jitter/retries rather than prompt length alone.

## Injected failure: stale/deprecated corpus pollution

| Dimension | Details |
|---|---|
| Failure injected | 10 near-duplicate `deprecated` engineering documents (`bench/dataset/distractors.jsonl`) mirroring 10 active services with outdated ports (`8441` vs `9443`), flags (`--wal-sync-interval-ms=1000` vs `250`), thresholds, and procedures. |
| Why naive retrieval degrades | `fixed-256` strips document headers from chunks 2–4, and dense cosine similarity ranks near-duplicate legacy phrasing above active specs on `3/22` targeted queries (`q001`, `q002`, `q004`; `6/9` `exact_identifier` R@1 on targeted queries). |
| How the system mitigates it | `section-aware-semantic` prepends `[doc_id \| title \| service \| status \| version \| section]` to every chunk; `hybrid_rerank` jointly scores `(query, chunk)` via ONNX cross-encoder and attenuates `status == "deprecated"` chunks (`* 0.35`) when `penalize_deprecated=True`. |
| Measured retrieval outcome (22 targeted queries) | `Recall@1`: `86.4% (19/22) -> 100.0% (22/22)`; `Distractor@1`: `13.6% (3/22) -> 0.0% (0/22)`; `Distractor@5`: `20.9%` (naive) / `18.2%` (unguarded rerank) `-> 10.0%` (guarded). |
| Measured generation caveat | Because `generator.py` passes `status={hit.status}` in both arms, baseline answers still returned active values on `q001`, `q002`, and `q004`. |

## Engineering trade-offs

- **SQLite float32 blobs + in-memory numpy scan instead of an external vector database.** Exact cosine similarity over L2-normalized float32 matrices keeps deployment zero-dependency and retrieval deterministic (`17.5–30.2 ms` p50 across chunkers including query embedding). At hundreds of thousands of chunks, linear scan latency grows linearly and should be replaced by HNSW (`pgvector` or Qdrant) with int8 quantization + float32 rescoring.
- **CPU ONNX cross-encoder reranking (`top-12` pool) instead of `top-50`.** Cross-encoder latency scales linearly with candidate count and sequence length (`~390–469 ms` p50 at pool=12 on `section-aware-semantic`). For strict `<100 ms` CPU latency SLOs, serve `bm25` (`0.4 ms`) or `hybrid` RRF (`21.4 ms`), or offload cross-encoder inference to GPU/batched workers.
- **Two-call blind Ragas-style judge instead of single-prompt grading.** Extracting atomic claims from `(question, answer)` without showing retrieved context prevents the judge from skipping ungrounded statements during decomposition. The trade-off is two judge calls per query (`~17.7 s` p50 on `Qwen2.5-72B-Instruct`), making it strictly an offline CI/release-gate tool rather than a synchronous request-path check.
- **Metadata attenuation (`* 0.35`) instead of hard-deleting deprecated documents.** Soft attenuation aims to keep historical/migration queries answerable while preventing deprecated specs from outranking active ones. Caveat: `0.35` has not yet been swept against a historical-intent query set, and the guard relies on accurate `status` metadata (unlabeled stale docs bypass it).

## Not verified & next ablations

- **Docker**: `Dockerfile` and `docker-compose.yml` have not been built or run (no local Docker daemon in the build environment).
- **Amazon Bedrock path**: `BedrockClient` (`src/rag_evals/llm.py`) follows standard `boto3` Converse conventions and is unit-checked structurally, but all live benchmark runs used Hugging Face Inference Router (`HF_TOKEN`).
- **Next ablations (not yet run, not fabricated):** (1) baseline generation arm with `status` stripped from context headers + deterministic stale-value check (`8441` / `1000`), (2) `bm25` and `recursive-512` rows in the pollution table, (3) section boundaries without provenance breadcrumbs, (4) chunker-independent answer-span Recall@k, (5) `penalize_deprecated` multiplier sweep `{1.0, 0.7, 0.5, 0.35, 0.1, hard-filter}` with historical-intent and unanswerable stress queries, and (6) 30-claim human-agreement calibration on the LLM judge.

## Repository layout

```
src/rag_evals/              api, chunking, bm25, embeddings, vector_store, reranker, retrieval, llm, generator, metrics, models
src/rag_evals/baseline/     naive_rag.py (fixed-256 + dense vector-only baseline)
tests/unit/                 chunking, bm25/rrf, IR metrics & Ragas-style math, dataset & LLM client tests
tests/integration/          SQLite persistence, FastAPI endpoints, stale-corpus pollution tests
bench/generate_dataset.py   seeded generator (seed 20261209) -> bench/dataset/
bench/run_benchmark.py      ONNX retrieval/pollution + live HF Router Ragas-style benchmark
bench/export_flow.py        exports 12-candidate ONNX flow replay for q002 & q013 -> ui/data/flow.json
bench/render_readme.py      writes the Results tables in README.md from bench/results/results.json
bench/dataset/              corpus.jsonl (28), distractors.jsonl (10), golden_qa.jsonl (50), manifest.json
bench/results/              results.json, live_eval_traces.jsonl
ui/                         CloudFront-ready static inspector (index.html, app.js, styles.css, architecture.svg, data/)
doc/                        system_design.md, api.md, fable52_review.md, architecture.excalidraw, architecture.svg
```

## License

MIT. See [`LICENSE`](LICENSE).
