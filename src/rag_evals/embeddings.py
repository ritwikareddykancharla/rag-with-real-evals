"""Embedding interface with real ONNX dense embeddings (BAAI/bge-small-en-v1.5).

`FastEmbedder` is the production and benchmark embedder, producing real 384-dimensional
L2-normalized dense vectors via ONNX Runtime (`fastembed`).

`OfflineTestEmbedder` is a deterministic character/word n-gram projection used strictly
inside offline CI unit tests when downloading ONNX weights is disabled (`RAG_EMBEDDER=test`).
Benchmarks never use `OfflineTestEmbedder`.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32)


class FastEmbedder:
    """Real dense embedder backed by fastembed ONNX models (default BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, threads: int = 4) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, threads=threads)
        probe = next(iter(self._model.embed(["dimension probe"])))
        self.dimension = int(len(probe))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vecs = np.vstack([np.asarray(v, dtype=np.float32) for v in self._model.embed(texts, batch_size=16)])
        return _l2_normalize(vecs)

    def embed_query(self, query: str) -> np.ndarray:
        # BGE models perform best with the standard query instruction prefix on short retrieval queries
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        vec = np.asarray(next(iter(self._model.embed([prefixed], batch_size=1))), dtype=np.float32)
        return _l2_normalize(vec)


class OfflineTestEmbedder:
    """Fast deterministic feature-projected embedder for offline unit tests only."""

    def __init__(self, dimension: int = 128) -> None:
        self.model_name = "offline-test-projection"
        self.dimension = dimension

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        words = re.findall(r"[a-z0-9_]+", text.lower())
        for w in words:
            digest = hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
            if len(w) >= 4:
                for i in range(len(w) - 2):
                    tri = w[i : i + 3]
                    td = hashlib.blake2b(tri.encode("utf-8"), digest_size=4).digest()
                    tidx = int.from_bytes(td[:2], "little") % self.dimension
                    tsign = 0.35 if (td[2] & 1) == 0 else -0.35
                    vec[tidx] += tsign
        return _l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode_one(query)


def make_embedder(kind: str = "fastembed", model_name: str = DEFAULT_EMBED_MODEL) -> Embedder:
    if kind == "test":
        return OfflineTestEmbedder()
    return FastEmbedder(model_name=model_name)
