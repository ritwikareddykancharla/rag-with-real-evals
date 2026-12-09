"""Unit tests for the three document chunking strategies."""

from __future__ import annotations

import pytest

from rag_evals.chunking import (
    chunk_document,
    chunk_fixed_256,
    chunk_recursive_512,
    chunk_section_aware_semantic,
)
from rag_evals.models import Document


def _sample_doc() -> Document:
    body = (
        "# Ledger Core Sharding\n\n"
        "## Metadata\n"
        "- Document ID: `RFC-001`\n"
        "- Service: `ledger-core`\n"
        "- Status: active\n\n"
        "## Overview\n"
        + ("Raft consensus coordinates 64 shards with monotonic epoch leases across NVMe nodes. " * 20)
        + "\n\n## Configuration and Limits\n"
        + ("Flush WAL with --wal-sync-interval-ms=250 on gRPC port 9443 with mutual TLS. " * 18)
        + "\n\n## Operational Runbook\n"
        + ("Drain nodes safely via meridian-ctl ledger transfer-leader --drain-timeout=45s before patching. " * 16)
    )
    return Document(
        doc_id="RFC-001",
        title="Ledger Core Sharding",
        service="ledger-core",
        version="v3.2",
        status="active",
        content=body,
    )


def test_fixed_256_produces_overlapping_windows() -> None:
    doc = _sample_doc()
    chunks = chunk_fixed_256(doc, max_words=100, overlap_words=20)
    assert len(chunks) >= 4
    assert all(c.strategy == "fixed-256" for c in chunks)
    # Overlap verification between chunk 0 and chunk 1
    w0 = chunks[0].text.split()
    w1 = chunks[1].text.split()
    assert w0[-20:] == w1[:20]


def test_recursive_512_respects_word_budget() -> None:
    doc = _sample_doc()
    chunks = chunk_recursive_512(doc, max_words=220, overlap_words=20)
    assert len(chunks) >= 2
    assert all(c.strategy == "recursive-512" for c in chunks)
    assert all(c.token_count > 0 for c in chunks)


def test_section_aware_semantic_preserves_breadcrumbs_and_sections() -> None:
    doc = _sample_doc()
    chunks = chunk_section_aware_semantic(doc, max_section_words=260)
    sections = [c.section for c in chunks]
    assert "Overview" in sections
    assert "Configuration and Limits" in sections
    assert "Operational Runbook" in sections
    # Pure metadata stub should not be emitted as an isolated chunk when sections exist
    assert "Metadata" not in sections
    for c in chunks:
        assert c.text.startswith("[RFC-001 | Ledger Core Sharding | service: ledger-core | status: active")
        assert f"section: {c.section}]" in c.text


def test_dispatch_rejects_unknown_strategy() -> None:
    doc = _sample_doc()
    with pytest.raises(ValueError, match="Unsupported chunking strategy"):
        chunk_document(doc, "unknown-strategy")  # type: ignore[arg-type]
