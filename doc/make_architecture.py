"""Generates doc/architecture.excalidraw. Run from the repository root:

    python3 doc/make_architecture.py
    node ../scripts/excalidraw-render/render.mjs doc/architecture.excalidraw doc/architecture.svg

Layout rules enforced:
- All boxes sit on a clean grid with generous spacing.
- Arrows are strictly horizontal or vertical (with clean orthogonal elbows).
- Zero arrow crossings over boxes or other arrows; labels placed beside arrows.
- Failure injection and mitigation path drawn in red dashed style.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from excal import (  # noqa: E402
    BG_BLUE,
    BG_GRAY,
    BG_GREEN,
    BG_ORANGE,
    BG_RED,
    BG_VIOLET,
    BG_YELLOW,
    RED,
    STROKE_BLUE,
    STROKE_GREEN,
    STROKE_VIOLET,
    STROKE_YELLOW,
    Diagram,
)

d = Diagram()
d.title(
    "RAG With Real Evals — Hybrid Retrieval & Live Ragas Pipeline",
    "Black arrows: ingest, hybrid search, generation, and live eval.   Red dashed arrows: stale-corpus pollution failure and mitigation.",
)

# --- Left column: Client & FastAPI ---
d.box("client", 40, 390, 170, 95, "Caller / Eval Runner\nHTTP + CLI", bg=BG_GRAY, size=15)
d.box("api", 270, 375, 210, 125, "FastAPI Service\n/v1/documents\n/v1/search  /v1/query\n/v1/eval/run  / (UI)", bg=BG_GRAY, size=15)
d.arrow([(210, 437), (270, 437)], start="client", end="api", label="HTTP", label_at=(222, 412))

# --- Top row: Offline / Ingest Path ---
d.group(550, 130, 740, 195, "Ingest Path: POST /v1/documents (3 chunking strategies)")
d.box("chunk", 570, 185, 210, 115, "Chunkers\nfixed-256\nrecursive-512\nsection-aware-semantic", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=14)
d.box("embed", 820, 185, 210, 115, "Dense Embedder\nBAAI/bge-small-en-v1.5\n384-d L2-norm ONNX", bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("store", 1070, 185, 200, 115, "SQLite + Index\nchunks + float32 blobs\nOkapi BM25 + Cosine", bg=BG_VIOLET, stroke=STROKE_VIOLET, size=14)

d.arrow([(375, 375), (375, 242), (570, 242)], start="api", end="chunk", label="ingest docs", label_at=(430, 216))
d.arrow([(780, 242), (820, 242)], start="chunk", end="embed")
d.arrow([(1030, 242), (1070, 242)], start="embed", end="store")

# --- Middle row: Retrieval & Rerank Path ---
d.group(550, 375, 740, 210, "Retrieval Path: POST /v1/search (4 pipelines)")
d.box("bm25", 570, 420, 180, 62, "Okapi BM25\ntech tokenizer", bg=BG_YELLOW, stroke=STROKE_YELLOW, size=14)
d.box("vec", 570, 502, 180, 62, "Dense Vector\ncosine similarity", bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("rrf", 815, 452, 185, 78, "Hybrid RRF\n1/(60+r_b)+1/(60+r_v)\ntop-12 candidates", bg=BG_GREEN, stroke=STROKE_GREEN, size=14)
d.box("rerank", 1060, 444, 210, 94, "Cross-Encoder Rerank\nms-marco-MiniLM-L-6\n+ deprecation guard", bg=BG_GREEN, stroke=STROKE_GREEN, size=14)

# Route API -> BM25 & Vector cleanly
d.arrow([(480, 451), (570, 451)], start="api", end="bm25", label="query", label_at=(495, 426))
d.arrow([(525, 451), (525, 533), (570, 533)], end="vec")

# BM25 & Vector -> RRF
d.arrow([(750, 451), (782, 451), (782, 476), (815, 476)], start="bm25", end="rrf")
d.arrow([(750, 533), (782, 533), (782, 506), (815, 506)], start="vec", end="rrf")

# RRF -> Rerank
d.arrow([(1000, 491), (1060, 491)], start="rrf", end="rerank", label="top-12", label_at=(1008, 466))

# Store feeds retrieval (clean vertical arrow from store bottom into group top)
d.arrow([(1170, 300), (1170, 375)], start="store", label="indexed chunks", label_at=(1180, 328))

# --- Right column: Live Generation & Ragas Eval ---
d.group(1360, 130, 310, 455, "Live LLM & Ragas Evaluation")
d.box("gen", 1385, 185, 260, 115, "Grounded Generator\nLlama-3.1-8B-Instruct\nHF Inference Router\n(BedrockClient optional)", bg=BG_ORANGE, stroke=STROKE_YELLOW, size=14)
d.box("ragas", 1385, 345, 260, 125, "Live Ragas Judge\nQwen2.5-72B-Instruct\nFaithfulness (claims)\nAnswer Relevancy\nContext Precision", bg=BG_BLUE, stroke=STROKE_BLUE, size=14)
d.box("artifacts", 1385, 500, 260, 68, "Artifacts & UI\nresults.json + traces.jsonl", bg=BG_GRAY, size=14)

d.arrow([(1270, 491), (1325, 491), (1325, 242), (1385, 242)], start="rerank", end="gen", label="top-5", label_at=(1278, 466))
d.arrow([(1515, 300), (1515, 345)], start="gen", end="ragas", label="answer + ctx", label_at=(1530, 312))
d.arrow([(1515, 470), (1515, 500)], start="ragas", end="artifacts")

# --- Bottom row: Injected Failure & Mitigation Path (Red Dashed) ---
d.box(
    "fail",
    550,
    655,
    440,
    98,
    "Injected Failure: Stale Corpus Pollution\n+10 near-duplicate deprecated docs injected\nFixed-256 vector drops headers -> high Distractor@1",
    bg=BG_RED,
    stroke=RED,
    size=13,
)
d.box(
    "mitigate",
    1070,
    655,
    440,
    98,
    "Mitigation & Release Gate Verification\nBreadcrumbs preserve status: deprecated\nCross-encoder + guard cuts Distractor@1; Ragas checks claims",
    bg=BG_RED,
    stroke=RED,
    size=13,
)

# Red dashed arrows (no crossing any box or black arrow)
d.arrow(
    [(550, 704), (375, 704), (375, 500)],
    start="fail",
    end="api",
    color=RED,
    dashed=True,
    label="inject 10 stale docs",
    label_at=(388, 678),
)
d.arrow(
    [(990, 704), (1070, 704)],
    start="fail",
    end="mitigate",
    color=RED,
    dashed=True,
    label="caught",
    label_at=(1004, 678),
)
d.arrow(
    [(1165, 655), (1165, 538)],
    start="mitigate",
    end="rerank",
    color=RED,
    dashed=True,
    label="penalize stale",
    label_at=(1176, 608),
)

d.save(str(pathlib.Path(__file__).resolve().parent / "architecture.excalidraw"))
print("Wrote doc/architecture.excalidraw")
