"""Hybrid retrieval: BM25 (exact terms) + TF-IDF cosine (soft term weighting), fused with Reciprocal Rank Fusion.

The "dense" side is pluggable: pass any object with fit(texts) and encode(texts) -> L2-normalised matrix
(e.g. SentenceTransformerEmbedder below) and the rest of the system is unchanged.

Access control is enforced INSIDE retrieval: chunks the caller may not see are never scored, so they can never
leak into a prompt.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ..core.text import tokenize
from .chunking import Chunk


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, docs: list[list[str]]) -> "BM25":
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(len(self.tf))
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in enumerate(self.tf):
                f = c.get(t, 0)
                if f:
                    out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


class TfidfEmbedder:
    """Offline default for the 'dense' side."""

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]):
        return self.vec.transform(texts)


class SentenceTransformerEmbedder:
    """Real semantic embeddings. Needs `pip install llmlab[embed]` and a model download (not available offline)."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self

    def encode(self, texts: list[str]):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


@dataclass
class Hit:
    chunk: Chunk
    score: float
    ranks: dict = field(default_factory=dict)


def _rank(scores: np.ndarray, visible: np.ndarray) -> dict[int, int]:
    idx = [i for i in np.argsort(-scores, kind="stable") if visible[i] and scores[i] > 0]
    return {int(i): r for r, i in enumerate(idx, start=1)}


class HybridIndex:
    def __init__(self, chunks: list[Chunk], embedder=None, rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.bm25 = BM25().fit([tokenize(c.index_text) for c in chunks])
        self.embedder = (embedder or TfidfEmbedder()).fit([c.index_text for c in chunks])
        self.matrix = self.embedder.encode([c.index_text for c in chunks])
        self.by_id = {c.id: c for c in chunks}

    def _visible(self, acl) -> np.ndarray:
        allowed = set(acl or ()) | {"all"}
        return np.array([bool(set(c.acl) & allowed) for c in self.chunks])

    def can_see(self, chunk_id: str, acl=None) -> bool:
        chunk = self.by_id.get(chunk_id)
        return bool(chunk and set(chunk.acl) & (set(acl or ()) | {"all"}))

    def _dense_scores(self, query: str) -> np.ndarray:
        q = self.embedder.encode([query])
        s = self.matrix @ q.T
        return np.asarray(s.todense()).ravel() if hasattr(s, "todense") else np.asarray(s).ravel()

    def search(self, query: str, k: int = 4, acl=None, mode: str = "hybrid") -> list[Hit]:
        visible = self._visible(acl)
        r_bm25 = _rank(self.bm25.scores(tokenize(query)), visible) if mode in ("hybrid", "bm25") else {}
        r_dense = _rank(self._dense_scores(query), visible) if mode in ("hybrid", "dense") else {}
        fused: dict[int, float] = {}
        for ranks in (r_bm25, r_dense):
            for i, r in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + r)
        top = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [Hit(self.chunks[i], s, {"bm25": r_bm25.get(i), "dense": r_dense.get(i)}) for i, s in top]
