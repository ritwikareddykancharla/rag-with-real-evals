"""From-scratch Okapi BM25 lexical retriever with technical-identifier-preserving tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter

from rag_evals.models import Chunk

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will",
        "with", "this", "these", "those", "which", "what", "when", "where", "how", "why",
        "do", "does", "did", "can", "should", "must", "if", "then", "than", "into", "their",
    }
)

# Preserve CLI flags (--wal-sync-interval-ms), error codes (ERR_SHARD_EPOCH_MISMATCH),
# paths (/v2/shards/topology), decimals (0.965), and dotted names (partition.assignment.strategy)
_RAW_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:=-]+")
_SUBTOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Dual-granularity technical tokenizer.

    Emits both exact compound technical tokens (e.g. `err_shard_epoch_mismatch`,
    `--wal-sync-interval-ms=250`, `--wal-sync-interval-ms`, `ledger-core`) and their
    alphanumeric sub-tokens so exact-identifier queries score very high while
    natural-language queries still match.
    """
    lowered = text.lower()
    tokens: list[str] = []
    for raw in _RAW_TOKEN_RE.findall(lowered):
        cleaned = raw.strip(".,:;()[]{}\"'`")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        tokens.append(cleaned)
        if "=" in cleaned:
            lhs = cleaned.split("=", 1)[0]
            if lhs and lhs not in _STOPWORDS:
                tokens.append(lhs)
        if any(ch in cleaned for ch in ("_", "-", "/", ".", ":", "=")):
            for sub in _SUBTOKEN_RE.findall(cleaned):
                if len(sub) > 1 and sub not in _STOPWORDS and sub != cleaned:
                    tokens.append(sub)
    return tokens


class BM25Index:
    """In-memory Okapi BM25 index over a list of Chunks."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = []
        self._doc_freqs: dict[str, int] = {}
        self._doc_term_counts: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    @property
    def size(self) -> int:
        return len(self._chunks)

    def build(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._doc_freqs = {}
        self._doc_term_counts = []
        self._doc_lengths = []
        for chunk in self._chunks:
            toks = tokenize(chunk.text)
            counts = Counter(toks)
            self._doc_term_counts.append(counts)
            self._doc_lengths.append(len(toks))
            for term in counts:
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1

        n = len(self._chunks)
        self._avgdl = (sum(self._doc_lengths) / n) if n else 0.0
        self._idf = {
            term: math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            for term, df in self._doc_freqs.items()
        }

    def search(self, query: str, top_k: int = 20) -> list[tuple[Chunk, float]]:
        if not self._chunks:
            return []
        q_terms = tokenize(query)
        if not q_terms:
            return []

        scores: list[tuple[int, float]] = []
        avgdl = self._avgdl or 1.0
        for idx, counts in enumerate(self._doc_term_counts):
            dl = self._doc_lengths[idx]
            score = 0.0
            for term in q_terms:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda pair: (-pair[1], self._chunks[pair[0]].chunk_id))
        return [(self._chunks[idx], sc) for idx, sc in scores[:top_k]]
