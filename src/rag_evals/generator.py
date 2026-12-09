"""Grounded RAG answer generation using an LLMClient and retrieved context chunks."""

from __future__ import annotations

from rag_evals.llm import LLMClient, LLMResponse
from rag_evals.models import RetrievalHit

_SYSTEM_PROMPT = (
    "You are a senior platform engineer answering questions strictly from the provided "
    "Meridian internal engineering documentation excerpts. "
    "Rules:\n"
    "1. Use ONLY facts explicitly present in the provided context excerpts. Do not invent flags, ports, numbers, or commands.\n"
    "2. Cite supporting excerpts inline as [chunk_id] (for example, [RFC-001::section-aware-semantic::01]).\n"
    "3. If the context does not contain enough information to answer, state explicitly what is missing.\n"
    "4. Prefer active documentation over deprecated/legacy documentation when both appear.\n"
    "5. Keep the answer concise, precise, and technical (3-5 sentences maximum)."
)


def format_context_block(hits: list[RetrievalHit]) -> str:
    blocks: list[str] = []
    for hit in hits:
        header = f"--- EXCERPT {hit.rank} | id={hit.chunk_id} | doc={hit.doc_id} | status={hit.status} ---"
        blocks.append(f"{header}\n{hit.text}")
    return "\n\n".join(blocks)


def generate_grounded_answer(
    question: str,
    hits: list[RetrievalHit],
    llm: LLMClient,
    max_tokens: int = 320,
) -> LLMResponse:
    """Generate a grounded technical answer strictly from the retrieved hits."""
    context_block = format_context_block(hits)
    prompt = (
        f"CONTEXT EXCERPTS:\n{context_block}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER (concise, grounded strictly in the excerpts above, citing [chunk_id]):"
    )
    return llm.complete(system=_SYSTEM_PROMPT, prompt=prompt, max_tokens=max_tokens, temperature=0.0)
