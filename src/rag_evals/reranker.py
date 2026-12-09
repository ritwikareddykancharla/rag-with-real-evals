"""Reranker implementations for second-stage retrieval refinement.

`CrossEncoderReranker` uses the real ONNX cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`)
through `fastembed.rerank.cross_encoder.TextCrossEncoder` to jointly score `(query, chunk)`
pairs from the top-N RRF candidate pool.

`LexicalOverlapReranker` is a deterministic offline fallback used strictly in offline unit
tests (`RAG_RERANKER=test`).
"""

from __future__ import annotations

import math
from typing import Protocol

from rag_evals.bm25 import tokenize
from rag_evals.models import RetrievalHit

DEFAULT_RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


class Reranker(Protocol):
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalHit],
        top_k: int = 5,
        penalize_deprecated: bool = False,
    ) -> list[RetrievalHit]: ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class CrossEncoderReranker:
    """Real ONNX cross-encoder reranker (`Xenova/ms-marco-MiniLM-L-6-v2`)."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, threads: int = 4) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._model = TextCrossEncoder(model_name=model_name, threads=threads)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalHit],
        top_k: int = 5,
        penalize_deprecated: bool = False,
    ) -> list[RetrievalHit]:
        if not candidates:
            return []
        texts = [c.text for c in candidates]
        raw_logits = [float(s) for s in self._model.rerank(query, texts, batch_size=len(texts))]

        scored: list[RetrievalHit] = []
        for hit, logit in zip(candidates, raw_logits, strict=True):
            prob = _sigmoid(logit)
            adjusted = prob * 0.35 if (penalize_deprecated and hit.status.lower() == "deprecated") else prob
            updated = hit.model_copy(
                update={
                    "rerank_score": round(adjusted, 6),
                    "score": round(adjusted, 6),
                }
            )
            scored.append(updated)

        scored.sort(key=lambda h: (-h.score, h.chunk_id))
        out = scored[:top_k]
        for idx, item in enumerate(out, start=1):
            item.rank = idx
        return out


class LexicalOverlapReranker:
    """Deterministic lexical + bigram + RRF fusion reranker for offline tests only."""

    def __init__(self) -> None:
        self.model_name = "offline-lexical-reranker"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalHit],
        top_k: int = 5,
        penalize_deprecated: bool = False,
    ) -> list[RetrievalHit]:
        if not candidates:
            return []
        q_toks = tokenize(query)
        q_set = set(q_toks)
        q_bigrams = set(zip(q_toks, q_toks[1:], strict=False)) if len(q_toks) > 1 else set()

        scored: list[RetrievalHit] = []
        for hit in candidates:
            c_toks = tokenize(hit.text)
            c_set = set(c_toks)
            c_bigrams = set(zip(c_toks, c_toks[1:], strict=False)) if len(c_toks) > 1 else set()
            uni_cov = (len(q_set & c_set) / len(q_set)) if q_set else 0.0
            bi_cov = (len(q_bigrams & c_bigrams) / len(q_bigrams)) if q_bigrams else 0.0
            prior = hit.rrf_score if hit.rrf_score is not None else hit.score
            val = 0.55 * uni_cov + 0.25 * bi_cov + 0.20 * min(1.0, prior * 25.0)
            if penalize_deprecated and hit.status.lower() == "deprecated":
                val *= 0.35
            scored.append(
                hit.model_copy(
                    update={
                        "rerank_score": round(val, 6),
                        "score": round(val, 6),
                    }
                )
            )
        scored.sort(key=lambda h: (-h.score, h.chunk_id))
        out = scored[:top_k]
        for idx, item in enumerate(out, start=1):
            item.rank = idx
        return out


def make_reranker(kind: str = "cross-encoder", model_name: str = DEFAULT_RERANKER_MODEL) -> Reranker:
    if kind == "test":
        return LexicalOverlapReranker()
    return CrossEncoderReranker(model_name=model_name)
