"""Three document chunking strategies for controlled RAG ablations.

1. `fixed-256`:
   Fixed sliding window of 256 approximate tokens (~180 words) with 24-word overlap.
   Ignores Markdown headings and paragraph boundaries; later chunks lose document title
   and metadata context.

2. `recursive-512`:
   Recursive structural splitter targeting 512 approximate tokens (~360 words) with
   48-word overlap, trying separators in order: double newline, single newline,
   sentence boundary, whitespace.

3. `section-aware-semantic`:
   Markdown heading-aware chunker that splits along `#`/`##`/`###` boundaries, merges
   tiny metadata/header stubs only when under 30 words, splits oversized sections (>260
   words) at sentence boundaries, and prepends a structured breadcrumb header
   `[doc_id | title | service | status: <status> | section]` to every chunk so every
   embedding and BM25 document retains full provenance and section identity.
"""

from __future__ import annotations

import re

from rag_evals.models import Chunk, ChunkerName, Document

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    """Deterministic fast token estimator (~1.33 tokens per whitespace word)."""
    words = text.split()
    return max(1, int(round(len(words) * 1.33))) if words else 0


def _infer_section_for_slice(full_content: str, chunk_text: str) -> str:
    """Best-effort section attribution for fixed/recursive chunks."""
    headings: list[tuple[int, str]] = []
    pos = 0
    for line in full_content.splitlines(keepends=True):
        m = _HEADING_RE.match(line.strip())
        if m and m.group(1) == "##":
            headings.append((pos, m.group(2).strip()))
        pos += len(line)
    # Match first 60 chars of chunk inside full_content
    probe = chunk_text[:60].strip()
    idx = full_content.find(probe) if probe else -1
    if idx < 0 or not headings:
        return "Document"
    best = headings[0][1]
    for h_pos, h_title in headings:
        if h_pos <= idx + len(chunk_text) // 2:
            best = h_title
        else:
            break
    return best


def chunk_fixed_256(doc: Document, max_words: int = 180, overlap_words: int = 24) -> list[Chunk]:
    """Fixed sliding-window chunker (~256 tokens per window, ignoring structure)."""
    words = doc.content.split()
    if not words:
        return []
    step = max(1, max_words - overlap_words)
    chunks: list[Chunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        slice_words = words[start : start + max_words]
        if not slice_words:
            break
        text = " ".join(slice_words)
        section = _infer_section_for_slice(doc.content, text)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::fixed-256::{idx:02d}",
                doc_id=doc.doc_id,
                title=doc.title,
                service=doc.service,
                status=doc.status,
                section=section,
                strategy="fixed-256",
                chunk_index=idx,
                token_count=estimate_tokens(text),
                text=text,
            )
        )
        if start + max_words >= len(words):
            break
    return chunks


def _recursive_split(text: str, max_words: int, separators: list[str]) -> list[str]:
    """Split text recursively until every piece has <= max_words."""
    if len(text.split()) <= max_words or not separators:
        words = text.split()
        if len(words) <= max_words:
            return [text.strip()] if text.strip() else []
        return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]

    sep = separators[0]
    parts = [p.strip() for p in re.split(sep, text) if p.strip()]
    if len(parts) <= 1:
        return _recursive_split(text, max_words, separators[1:])

    merged: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for part in parts:
        pw = len(part.split())
        if pw > max_words:
            if buf:
                merged.append("\n\n".join(buf))
                buf, buf_words = [], 0
            merged.extend(_recursive_split(part, max_words, separators[1:]))
            continue
        if buf_words + pw > max_words and buf:
            merged.append("\n\n".join(buf))
            buf = [part]
            buf_words = pw
        else:
            buf.append(part)
            buf_words += pw
    if buf:
        merged.append("\n\n".join(buf))
    return merged


def chunk_recursive_512(doc: Document, max_words: int = 340, overlap_words: int = 44) -> list[Chunk]:
    """Recursive paragraph/sentence splitter (~512 tokens target) with trailing-word overlap."""
    raw_pieces = _recursive_split(
        doc.content,
        max_words=max_words,
        separators=[r"\n\n+", r"\n", r"(?<=[.!?])\s+"],
    )
    chunks: list[Chunk] = []
    prev_tail: list[str] = []
    for idx, piece in enumerate(raw_pieces):
        words = piece.split()
        if prev_tail and overlap_words > 0:
            combined = " ".join(prev_tail + words)
        else:
            combined = piece
        prev_tail = words[-overlap_words:] if len(words) > overlap_words else words
        section = _infer_section_for_slice(doc.content, piece)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}::recursive-512::{idx:02d}",
                doc_id=doc.doc_id,
                title=doc.title,
                service=doc.service,
                status=doc.status,
                section=section,
                strategy="recursive-512",
                chunk_index=idx,
                token_count=estimate_tokens(combined),
                text=combined,
            )
        )
    return chunks


def _split_long_section(body: str, max_words: int = 240) -> list[str]:
    """Split an oversized section along sentence boundaries."""
    if len(body.split()) <= max_words:
        return [body.strip()]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body.strip()) if s.strip()]
    out: list[str] = []
    buf: list[str] = []
    count = 0
    for sent in sentences:
        sw = len(sent.split())
        if count + sw > max_words and buf:
            out.append(" ".join(buf))
            buf = [sent]
            count = sw
        else:
            buf.append(sent)
            count += sw
    if buf:
        out.append(" ".join(buf))
    return out


def chunk_section_aware_semantic(doc: Document, max_section_words: int = 240) -> list[Chunk]:
    """Markdown section-aware chunker with explicit provenance & status breadcrumbs."""
    sections: list[tuple[str, list[str]]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    for line in doc.content.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            if level == 1:
                continue
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = heading_text
            current_lines = []
        else:
            if line.strip():
                current_lines.append(line.strip())

    if current_lines:
        sections.append((current_heading, current_lines))

    if not sections:
        sections = [("Document", [doc.content.strip()])]

    chunks: list[Chunk] = []
    idx = 0
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        # Skip pure Metadata-only block by merging its key fields into the breadcrumb of all chunks
        # Wait: keep Metadata if it's the only section, otherwise let every section carry full breadcrumb!
        if heading.lower() == "metadata" and len(sections) > 1:
            continue
        breadcrumb = (
            f"[{doc.doc_id} | {doc.title} | service: {doc.service} | "
            f"status: {doc.status} | version: {doc.version} | section: {heading}]"
        )
        for sub_body in _split_long_section(body, max_words=max_section_words):
            enriched_text = f"{breadcrumb}\n{sub_body}"
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}::section-aware-semantic::{idx:02d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    service=doc.service,
                    status=doc.status,
                    section=heading,
                    strategy="section-aware-semantic",
                    chunk_index=idx,
                    token_count=estimate_tokens(enriched_text),
                    text=enriched_text,
                )
            )
            idx += 1
    return chunks


def chunk_document(doc: Document, strategy: ChunkerName) -> list[Chunk]:
    """Dispatch document to the requested chunking strategy."""
    if strategy == "fixed-256":
        return chunk_fixed_256(doc)
    if strategy == "recursive-512":
        return chunk_recursive_512(doc)
    if strategy == "section-aware-semantic":
        return chunk_section_aware_semantic(doc)
    raise ValueError(f"Unsupported chunking strategy: {strategy}")
