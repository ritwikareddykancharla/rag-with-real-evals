"""Deterministic IR retrieval metrics and live Ragas-style LLM-as-judge evaluation.

Stage 1 (Deterministic IR Metrics):
  - Recall@1, Recall@3, Recall@5 (document-level)
  - Section Recall@1, Section Recall@5 (exact relevant section chunk retrieved)
  - MRR@5 (Mean Reciprocal Rank)
  - NDCG@5 (Normalized Discounted Cumulative Gain)
  - Distractor@1, Distractor@5 (fraction of retrieved hits from deprecated/stale distractors)

Stage 2 (Live Ragas-Style Generation Evaluation):
  - Faithfulness:
      (1) Blind claim decomposition from generated answer alone -> atomic factual claims.
      (2) Context-only claim verification -> supported_claims / total_claims.
  - Answer Relevancy:
      Mean cosine similarity (via real dense Embedder) between the original question and
      2 reverse-engineered questions inferred solely from the generated answer, paired with
      a direct LLM relevancy rubric score.
  - Context Precision@K:
      Rank-weighted precision over LLM-verified per-chunk relevance flags v_i in {0, 1}:
      sum_{i=1..K} (Precision@i * v_i) / total_relevant_in_top_K.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np

from rag_evals.embeddings import Embedder
from rag_evals.llm import LLMClient
from rag_evals.models import ChunkRelevanceVerdict, ClaimVerdict, RagasResult, RetrievalHit

# --------------------------------------------------------------------------- Stage 1: IR Metrics


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int) -> float:
    """Fraction of relevant documents appearing anywhere in top-k retrieved hits."""
    if not relevant_doc_ids:
        return 0.0
    rel = set(relevant_doc_ids)
    top_docs = set(retrieved_doc_ids[:k])
    return len(rel & top_docs) / len(rel)


def section_recall_at_k(
    hits: list[RetrievalHit],
    relevant_doc_ids: list[str],
    relevant_section: str,
    k: int,
) -> float:
    """1.0 if a chunk matching both a relevant doc_id and the target section appears in top-k."""
    rel_docs = set(relevant_doc_ids)
    target = relevant_section.strip().lower()
    for h in hits[:k]:
        if h.doc_id in rel_docs and h.section.strip().lower() == target:
            return 1.0
    return 0.0


def mrr_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Reciprocal rank of the first relevant document in top-k (0.0 if absent)."""
    rel = set(relevant_doc_ids)
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 5) -> float:
    """Binary-relevance NDCG@k deduplicated by doc_id so repeated chunks cannot inflate DCG."""
    rel = set(relevant_doc_ids)
    if not rel:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for idx, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in rel and doc_id not in seen:
            dcg += 1.0 / math.log2(idx + 1)
            seen.add(doc_id)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0.0 else 0.0


def distractor_rate_at_k(hits: list[RetrievalHit], k: int) -> float:
    """Fraction of top-k hits whose document status is `deprecated` (injected stale distractors)."""
    top = hits[:k]
    if not top:
        return 0.0
    stale = sum(1 for h in top if h.status.lower() == "deprecated")
    return stale / len(top)


def compute_context_precision(relevance_flags: list[bool]) -> float:
    """Authentic Ragas Context Precision@K: sum_{i=1..K}(Precision@i * v_i) / sum(v_i)."""
    total_rel = sum(1 for v in relevance_flags if v)
    if total_rel == 0:
        return 0.0
    running_rel = 0
    weighted_sum = 0.0
    for rank, is_rel in enumerate(relevance_flags, start=1):
        if is_rel:
            running_rel += 1
            weighted_sum += running_rel / rank
    return weighted_sum / total_rel


# --------------------------------------------------------------------------- Stage 2: Live Ragas Evaluator


def parse_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from an LLM response (handling markdown fences)."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    return {}


_STAGE1_SYSTEM = (
    "You are an impartial RAG evaluation judge. Return ONLY valid JSON with no markdown commentary."
)

_STAGE2_SYSTEM = (
    "You are a strict factual grounding verifier for RAG evaluation. A claim is supported ONLY if "
    "every specific number, command, error code, threshold, and assertion in the claim is directly "
    "entailed by the provided context chunks. Return ONLY valid JSON with no markdown commentary."
)


class RagasEvaluator:
    """Live Ragas-style evaluator measuring Faithfulness, Answer Relevancy, and Context Precision."""

    def __init__(self, llm: LLMClient, embedder: Embedder) -> None:
        self.llm = llm
        self.embedder = embedder

    def evaluate(
        self,
        question: str,
        answer: str,
        hits: list[RetrievalHit],
    ) -> RagasResult:
        # Call 1 (Blind to retrieved context): extract atomic claims + reverse questions + direct relevancy
        prompt_1 = (
            "TASK: DECOMPOSE_AND_RELEVANCY\n"
            "Given the QUESTION and GENERATED_ANSWER below (do not judge factual truth against outside knowledge):\n"
            "1. Decompose GENERATED_ANSWER into 1 to 6 concise, self-contained atomic factual claims "
            "(ignore pure hedging sentences like 'the context does not mention X'; if the answer only refuses, return claims: []).\n"
            "2. Generate 2 realistic engineering questions that GENERATED_ANSWER directly answers.\n"
            "3. Score how directly and completely GENERATED_ANSWER addresses QUESTION from 0.0 to 1.0 "
            "(0.0 = off-topic or refusal, 0.5 = partial, 1.0 = directly and completely answers).\n\n"
            f"QUESTION:\n{question}\n\n"
            f"GENERATED_ANSWER:\n{answer}\n\n"
            'Return strict JSON: {"claims": ["..."], "reverse_questions": ["...", "..."], "answer_relevancy_score": 0.0}'
        )
        r1 = self.llm.complete(system=_STAGE1_SYSTEM, prompt=prompt_1, max_tokens=550, temperature=0.0)
        d1 = parse_json_object(r1.text)
        claims = [str(c).strip() for c in (d1.get("claims") or []) if str(c).strip()][:8]
        reverse_qs = [str(q).strip() for q in (d1.get("reverse_questions") or []) if str(q).strip()][:3]
        llm_rel = float(d1.get("answer_relevancy_score", 0.0) or 0.0)
        llm_rel = max(0.0, min(1.0, llm_rel))

        # Compute embedding-based Ragas Answer Relevancy via real dense cosine similarity
        if reverse_qs and llm_rel > 0.05:
            q_vec = self.embedder.embed_query(question)
            rev_vecs = self.embedder.embed_documents(reverse_qs)
            sims = np.clip(rev_vecs @ q_vec, 0.0, 1.0)
            embed_rel = float(np.mean(sims))
            # Scale by non-refusal factor so an off-topic refusal never gets high embedding overlap
            answer_relevancy = round(embed_rel if llm_rel >= 0.25 else embed_rel * llm_rel, 4)
        else:
            answer_relevancy = round(llm_rel * 0.5, 4)

        # Call 2 (Context-grounded verification): verify each atomic claim + judge each chunk's relevance
        ctx_lines = []
        for idx, h in enumerate(hits, start=1):
            ctx_lines.append(f"[CHUNK {idx} | id={h.chunk_id} | doc={h.doc_id} | status={h.status}]\n{h.text}")
        ctx_block = "\n\n".join(ctx_lines)

        claims_json = json.dumps(claims, ensure_ascii=False)
        prompt_2 = (
            "TASK: VERIFY_CLAIMS_AND_CONTEXTS\n"
            "Given the QUESTION, numbered CONTEXT CHUNKS, and ATOMIC CLAIMS:\n"
            "1. For EACH atomic claim in order, determine if it is strictly supported by the CONTEXT CHUNKS "
            "(true ONLY if every technical detail/number/command is entailed by the chunks; false if contradicted, "
            "fabricated, or unsupported). Record the supporting chunk rank number (e.g. '1') or null.\n"
            "2. For EACH context chunk 1..N in order, determine whether that chunk contains concrete information "
            "useful for answering QUESTION (relevant: true/false).\n\n"
            f"QUESTION:\n{question}\n\n"
            f"CONTEXT CHUNKS:\n{ctx_block}\n\n"
            f"ATOMIC CLAIMS:\n{claims_json}\n\n"
            'Return strict JSON: {"claim_verdicts": [{"claim": "...", "supported": true, "evidence_chunk_id": "1", "reason": "..."}], '
            '"chunk_verdicts": [{"rank": 1, "relevant": true, "reason": "..."}]}'
        )
        r2 = self.llm.complete(system=_STAGE2_SYSTEM, prompt=prompt_2, max_tokens=900, temperature=0.0)
        d2 = parse_json_object(r2.text)

        raw_claim_verdicts = d2.get("claim_verdicts") or []
        claim_verdicts: list[ClaimVerdict] = []
        for idx, claim_text in enumerate(claims):
            item = raw_claim_verdicts[idx] if idx < len(raw_claim_verdicts) and isinstance(raw_claim_verdicts[idx], dict) else {}
            ev = item.get("evidence_chunk_id")
            ev_chunk_id: str | None = None
            if ev is not None:
                ev_str = str(ev).strip()
                if ev_str.isdigit() and 1 <= int(ev_str) <= len(hits):
                    ev_chunk_id = hits[int(ev_str) - 1].chunk_id
                elif ev_str:
                    ev_chunk_id = ev_str
            claim_verdicts.append(
                ClaimVerdict(
                    claim=claim_text,
                    supported=bool(item.get("supported", False)),
                    evidence_chunk_id=ev_chunk_id,
                    reason=str(item.get("reason", ""))[:220],
                )
            )

        total_claims = len(claim_verdicts)
        supported_claims = sum(1 for cv in claim_verdicts if cv.supported)
        if total_claims > 0:
            faithfulness = round(supported_claims / total_claims, 4)
        else:
            # Explicit refusal with zero factual claims is neither hallucinated nor informative
            is_refusal = bool(
                re.search(
                    r"\b(cannot|can't|do not|don't|does not|doesn't|insufficient|missing|no information|not provided|not mentioned|unable)\b",
                    answer.lower(),
                )
            )
            faithfulness = 1.0 if is_refusal else 0.0

        raw_chunk_verdicts = d2.get("chunk_verdicts") or []
        by_rank: dict[int, dict[str, Any]] = {}
        for cv in raw_chunk_verdicts:
            if isinstance(cv, dict) and "rank" in cv:
                try:
                    by_rank[int(cv["rank"])] = cv
                except (TypeError, ValueError):
                    pass

        chunk_verdicts: list[ChunkRelevanceVerdict] = []
        rel_flags: list[bool] = []
        for idx, h in enumerate(hits, start=1):
            item = by_rank.get(idx, {})
            is_rel = bool(item.get("relevant", False))
            rel_flags.append(is_rel)
            chunk_verdicts.append(
                ChunkRelevanceVerdict(
                    rank=idx,
                    chunk_id=h.chunk_id,
                    doc_id=h.doc_id,
                    relevant=is_rel,
                    reason=str(item.get("reason", ""))[:220],
                )
            )

        context_precision = round(compute_context_precision(rel_flags), 4)

        return RagasResult(
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            answer_relevancy_llm=round(llm_rel, 4),
            context_precision=context_precision,
            total_claims=total_claims,
            supported_claims=supported_claims,
            claim_verdicts=claim_verdicts,
            chunk_verdicts=chunk_verdicts,
            reverse_questions=reverse_qs,
            eval_model=self.llm.model_name,
            eval_latency_ms=round(r1.latency_ms + r2.latency_ms, 2),
            eval_prompt_tokens=r1.prompt_tokens + r2.prompt_tokens,
            eval_completion_tokens=r1.completion_tokens + r2.completion_tokens,
            eval_cost_usd=round(r1.cost_usd + r2.cost_usd, 6),
        )
