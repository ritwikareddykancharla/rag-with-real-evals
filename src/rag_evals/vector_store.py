"""SQLite-backed document & dense vector store with per-strategy in-memory cosine index."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np

from rag_evals.bm25 import BM25Index
from rag_evals.chunking import chunk_document
from rag_evals.embeddings import Embedder
from rag_evals.models import Chunk, ChunkerName, Document

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    service TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    updated TEXT NOT NULL,
    owner TEXT NOT NULL,
    content TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    service TEXT NOT NULL,
    status TEXT NOT NULL,
    section TEXT NOT NULL,
    strategy TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    token_count INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB NOT NULL,
    dim INTEGER NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_strategy ON chunks(strategy);
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
"""


class VectorStore:
    """Stores documents, chunks, dense embeddings in SQLite and maintains fast BM25 + numpy indexes."""

    def __init__(self, embedder: Embedder, db_path: str | Path = ":memory:") -> None:
        self.embedder = embedder
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

        # Per-strategy cached indexes rebuilt incrementally on ingest
        self._chunks_by_strategy: dict[ChunkerName, list[Chunk]] = {}
        self._vectors_by_strategy: dict[ChunkerName, np.ndarray] = {}
        self._bm25_by_strategy: dict[ChunkerName, BM25Index] = {}
        self._load_all_strategies()

    def close(self) -> None:
        self._conn.close()

    def _load_all_strategies(self) -> None:
        cur = self._conn.execute("SELECT DISTINCT strategy FROM chunks")
        for (strat,) in cur.fetchall():
            self._rebuild_memory_index(strat)

    def _rebuild_memory_index(self, strategy: ChunkerName) -> None:
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_id, title, service, status, section, strategy,
                   chunk_index, token_count, text, embedding, dim
            FROM chunks
            WHERE strategy = ?
            ORDER BY doc_id, chunk_index
            """,
            (strategy,),
        ).fetchall()
        chunks: list[Chunk] = []
        vecs: list[np.ndarray] = []
        for r in rows:
            chunks.append(
                Chunk(
                    chunk_id=r[0],
                    doc_id=r[1],
                    title=r[2],
                    service=r[3],
                    status=r[4],
                    section=r[5],
                    strategy=r[6],
                    chunk_index=r[7],
                    token_count=r[8],
                    text=r[9],
                )
            )
            vecs.append(np.frombuffer(r[10], dtype=np.float32).copy())

        self._chunks_by_strategy[strategy] = chunks
        if vecs:
            self._vectors_by_strategy[strategy] = np.vstack(vecs)
        else:
            self._vectors_by_strategy[strategy] = np.zeros((0, self.embedder.dimension), dtype=np.float32)

        bm25 = BM25Index()
        bm25.build(chunks)
        self._bm25_by_strategy[strategy] = bm25

    def ingest_documents(
        self,
        documents: list[Document],
        strategies: list[ChunkerName] | None = None,
    ) -> dict[str, int]:
        """Chunk, embed, and persist documents across all requested strategies."""
        target_strategies: list[ChunkerName] = strategies or [
            "fixed-256",
            "recursive-512",
            "section-aware-semantic",
        ]
        counts: dict[str, int] = {s: 0 for s in target_strategies}

        with self._conn:
            for doc in documents:
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO documents
                        (doc_id, title, service, doc_type, version, status, updated, owner, content)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id,
                        doc.title,
                        doc.service,
                        doc.doc_type,
                        doc.version,
                        doc.status,
                        doc.updated,
                        doc.owner,
                        doc.content,
                    ),
                )

            for strat in target_strategies:
                strat_chunks: list[Chunk] = []
                for doc in documents:
                    self._conn.execute(
                        "DELETE FROM chunks WHERE doc_id = ? AND strategy = ?",
                        (doc.doc_id, strat),
                    )
                    strat_chunks.extend(chunk_document(doc, strat))

                if strat_chunks:
                    embeddings = self.embedder.embed_documents([c.text for c in strat_chunks])
                    dim = embeddings.shape[1]
                    for chunk, vec in zip(strat_chunks, embeddings, strict=True):
                        self._conn.execute(
                            """
                            INSERT OR REPLACE INTO chunks
                                (chunk_id, doc_id, title, service, status, section, strategy,
                                 chunk_index, token_count, text, embedding, dim)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                chunk.chunk_id,
                                chunk.doc_id,
                                chunk.title,
                                chunk.service,
                                chunk.status,
                                chunk.section,
                                chunk.strategy,
                                chunk.chunk_index,
                                chunk.token_count,
                                chunk.text,
                                vec.astype(np.float32).tobytes(),
                                dim,
                            ),
                        )
                counts[strat] = len(strat_chunks)

        for strat in target_strategies:
            self._rebuild_memory_index(strat)
        return counts

    def list_documents(self) -> list[Document]:
        rows = self._conn.execute(
            "SELECT doc_id, title, service, doc_type, version, status, updated, owner, content "
            "FROM documents ORDER BY doc_id"
        ).fetchall()
        return [
            Document(
                doc_id=r[0],
                title=r[1],
                service=r[2],
                doc_type=r[3],
                version=r[4],
                status=r[5],
                updated=r[6],
                owner=r[7],
                content=r[8],
            )
            for r in rows
        ]

    def chunk_counts(self) -> dict[str, int]:
        rows = self._conn.execute("SELECT strategy, COUNT(*) FROM chunks GROUP BY strategy").fetchall()
        return {str(r[0]): int(r[1]) for r in rows}

    def get_chunks(self, strategy: ChunkerName) -> list[Chunk]:
        return list(self._chunks_by_strategy.get(strategy, []))

    def search_bm25(self, query: str, strategy: ChunkerName, top_k: int = 20) -> list[tuple[Chunk, float]]:
        index = self._bm25_by_strategy.get(strategy)
        if index is None:
            return []
        return index.search(query, top_k=top_k)

    def search_vector(self, query: str, strategy: ChunkerName, top_k: int = 20) -> list[tuple[Chunk, float]]:
        chunks = self._chunks_by_strategy.get(strategy, [])
        matrix = self._vectors_by_strategy.get(strategy)
        if not chunks or matrix is None or matrix.shape[0] == 0:
            return []
        q_vec = self.embedder.embed_query(query)
        sims = matrix @ q_vec  # both L2-normalized -> exact cosine similarity
        k = min(top_k, len(chunks))
        top_indices = np.argsort(-sims)[:k]
        return [(chunks[int(i)], float(sims[int(i)])) for i in top_indices]
