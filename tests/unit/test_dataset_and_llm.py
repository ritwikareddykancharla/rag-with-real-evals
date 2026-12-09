"""Unit tests for dataset determinism, manifest integrity, and LLM client validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bench.generate_dataset import build_active_corpus, build_golden_qa, build_stale_distractors
from rag_evals.generator import format_context_block, generate_grounded_answer
from rag_evals.llm import FakeLLMClient, HFRouterClient, LLMError
from rag_evals.models import RetrievalHit

DATASET_DIR = Path(__file__).resolve().parents[2] / "bench" / "dataset"


def test_checked_in_dataset_matches_generator() -> None:
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    corpus = build_active_corpus()
    distractors = build_stale_distractors()
    qa = build_golden_qa()
    assert manifest["corpus_docs"] == len(corpus) == 28
    assert manifest["distractor_docs"] == len(distractors) == 10
    assert manifest["golden_questions"] == len(qa) == 50
    assert manifest["seed"] == 20261209


def test_hf_router_requires_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(LLMError, match="HF_TOKEN"):
        HFRouterClient(token="")


def test_generator_formats_context_and_calls_llm() -> None:
    hits = [
        RetrievalHit(
            chunk_id="RFC-001::section-aware-semantic::01",
            doc_id="RFC-001",
            title="Ledger Core",
            service="ledger-core",
            status="active",
            section="Configuration",
            text="gRPC port 9443 with mutual TLS.",
            score=0.95,
            rank=1,
        )
    ]
    block = format_context_block(hits)
    assert "RFC-001::section-aware-semantic::01" in block
    assert "status=active" in block
    llm = FakeLLMClient()
    resp = generate_grounded_answer("Which port?", hits, llm)
    assert "9443" in resp.text
    assert len(llm.calls) == 1
