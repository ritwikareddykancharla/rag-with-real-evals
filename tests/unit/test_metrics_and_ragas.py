"""Unit tests for deterministic IR metrics and Ragas evaluation math."""

from __future__ import annotations

import json
import math

from rag_evals.embeddings import OfflineTestEmbedder
from rag_evals.llm import FakeLLMClient
from rag_evals.metrics import (
    RagasEvaluator,
    compute_context_precision,
    distractor_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    parse_json_object,
    recall_at_k,
    section_recall_at_k,
)
from rag_evals.models import RetrievalHit


def _hit(cid: str, doc_id: str, section: str = "Cfg", status: str = "active", rank: int = 1) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=cid,
        doc_id=doc_id,
        title=doc_id,
        service="svc",
        status=status,
        section=section,
        text="sample text",
        score=0.9,
        rank=rank,
    )


def test_ir_metrics_exact_values() -> None:
    retrieved = ["RFC-002", "RFC-001", "RFC-001", "RFC-003", "RFC-004"]
    relevant = ["RFC-001"]
    assert recall_at_k(retrieved, relevant, k=1) == 0.0
    assert recall_at_k(retrieved, relevant, k=3) == 1.0
    assert recall_at_k(retrieved, relevant, k=5) == 1.0
    assert mrr_at_k(retrieved, relevant, k=5) == 0.5
    # Deduplicated binary NDCG@5: single relevant doc first appears at rank 2 -> (1/log2(3)) / (1/log2(2))
    expected_ndcg = (1.0 / math.log2(3)) / 1.0
    assert abs(ndcg_at_k(retrieved, relevant, k=5) - expected_ndcg) < 1e-9


def test_section_recall_and_distractor_rate() -> None:
    hits = [
        _hit("c1", "RFC-001-LEGACY", "Configuration and Limits", status="deprecated", rank=1),
        _hit("c2", "RFC-001", "Configuration and Limits", status="active", rank=2),
    ]
    assert section_recall_at_k(hits, ["RFC-001"], "Configuration and Limits", k=1) == 0.0
    assert section_recall_at_k(hits, ["RFC-001"], "Configuration and Limits", k=2) == 1.0
    assert distractor_rate_at_k(hits, k=1) == 1.0
    assert distractor_rate_at_k(hits, k=2) == 0.5


def test_context_precision_formula() -> None:
    # Relevant at ranks 1 and 3: Precision@1=1.0, Precision@3=2/3 -> mean = (1 + 2/3)/2 = 5/6
    cp = compute_context_precision([True, False, True, False, False])
    assert abs(cp - (5.0 / 6.0)) < 1e-9
    assert compute_context_precision([False, False, False]) == 0.0
    assert compute_context_precision([True, True, False]) == 1.0


def test_parse_json_object_handles_fences() -> None:
    raw = '```json\n{"claims": ["a", "b"], "answer_relevancy_score": 0.9}\n```'
    parsed = parse_json_object(raw)
    assert parsed["claims"] == ["a", "b"]
    assert parsed["answer_relevancy_score"] == 0.9


def test_ragas_evaluator_computes_faithfulness_relevancy_and_precision() -> None:
    stage1 = json.dumps(
        {
            "claims": ["Ledger Core listens on port 9443.", "Ledger Core uses port 9999 for HTTP."],
            "reverse_questions": ["Which port does ledger-core listen on?"],
            "answer_relevancy_score": 0.9,
        }
    )
    stage2 = json.dumps(
        {
            "claim_verdicts": [
                {"claim": "Ledger Core listens on port 9443.", "supported": True, "evidence_chunk_id": "1", "reason": "In chunk 1"},
                {"claim": "Ledger Core uses port 9999 for HTTP.", "supported": False, "evidence_chunk_id": None, "reason": "Unsupported"},
            ],
            "chunk_verdicts": [
                {"rank": 1, "relevant": True, "reason": "Port 9443 stated."},
                {"rank": 2, "relevant": False, "reason": "Unrelated section."},
            ],
        }
    )
    fake_llm = FakeLLMClient(responses=[stage1, stage2])
    evaluator = RagasEvaluator(llm=fake_llm, embedder=OfflineTestEmbedder())
    hits = [
        _hit("RFC-001::01", "RFC-001", "Configuration", rank=1),
        _hit("RFC-002::00", "RFC-002", "Overview", rank=2),
    ]
    res = evaluator.evaluate(
        question="Which port does ledger-core listen on?",
        answer="Ledger Core listens on port 9443 and port 9999 for HTTP.",
        hits=hits,
    )
    assert res.total_claims == 2
    assert res.supported_claims == 1
    assert res.faithfulness == 0.5
    assert res.context_precision == 1.0
    assert res.answer_relevancy > 0.5
    assert res.claim_verdicts[0].evidence_chunk_id == "RFC-001::01"


def test_ragas_zero_claim_refusal_avoids_substring_false_positive() -> None:
    stage1 = json.dumps({"claims": [], "reverse_questions": [], "answer_relevancy_score": 0.0})
    stage2 = json.dumps({"claim_verdicts": [], "chunk_verdicts": [{"rank": 1, "relevant": False, "reason": ""}]})
    hits = [_hit("RFC-001::01", "RFC-001", "Configuration", rank=1)]

    # Contains "note" (substring "not") but is NOT a refusal -> faithfulness 0.0
    ev1 = RagasEvaluator(llm=FakeLLMClient(responses=[stage1, stage2]), embedder=OfflineTestEmbedder())
    r1 = ev1.evaluate("What port?", "Note: check another doc.", hits)
    assert r1.faithfulness == 0.0

    # Explicit refusal -> faithfulness 1.0
    ev2 = RagasEvaluator(llm=FakeLLMClient(responses=[stage1, stage2]), embedder=OfflineTestEmbedder())
    r2 = ev2.evaluate("What port?", "The provided excerpts do not contain this port.", hits)
    assert r2.faithfulness == 1.0
