"""Local retrieval stack for the FAQ RAG application (no embedding model, no vector DB).

* ``vector``  -- hashing-trick embeddings (word + character 4-gram features, 1024 dims,
  cosine similarity). A stand-in for a dense encoder: fuzzy, robust to inflection, weak on
  rare exact terms.
* ``bm25``    -- classic lexical ranking (k1=1.5, b=0.75). Strong on exact terms and ids.
* ``hybrid``  -- Reciprocal Rank Fusion of both lists: ``score = sum(1 / (60 + rank))``.
* reranker    -- a deterministic cross-scoring of (question, passage) pairs: question-term
  coverage of the passage and its title plus a bigram bonus. Plays the role a cross-encoder
  plays in production: expensive per pair, so it only sees the ``top_k`` candidates.
"""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from evalbench.text import overlap, tokens

DIM = 1024
RRF_K = 60


@dataclass(frozen=True)
class Passage:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def load_knowledge_base(path: Path) -> list[Passage]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    passages: list[Passage] = []
    for doc in raw["documents"]:
        paragraphs = [p.strip() for p in str(doc["text"]).split("\n\n") if p.strip()]
        for i, paragraph in enumerate(paragraphs, start=1):
            passages.append(Passage(f"{doc['id']}#{i}", doc["id"], doc["title"], " ".join(paragraph.split())))
    return passages


def _features(text: str) -> list[str]:
    words = tokens(text)
    grams = [w[i : i + 4] for w in words if len(w) > 4 for i in range(len(w) - 3)]
    return words + grams


def embed(text: str) -> np.ndarray:
    vec = np.zeros(DIM, dtype=np.float64)
    for feature in _features(text):
        h = int(hashlib.md5(feature.encode(), usedforsecurity=False).hexdigest()[:8], 16)
        vec[h % DIM] += 1.0 if (h >> 31) & 1 else -1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


class Retriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages
        self._matrix = np.vstack([embed(f"{p.title}. {p.text}") for p in passages])
        self._docs = [tokens(f"{p.title} {p.text}") for p in passages]
        self._avgdl = sum(len(d) for d in self._docs) / max(1, len(self._docs))
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(set(d))
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self._tf = [Counter(d) for d in self._docs]

    def vector(self, query: str, k: int) -> list[Passage]:
        scores = self._matrix @ embed(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [self.passages[i] for i in order]

    def bm25(self, query: str, k: int, k1: float = 1.5, b: float = 0.75) -> list[Passage]:
        q = tokens(query)
        scores: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            dl = len(self._docs[i])
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if f:
                    s += self._idf[term] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self._avgdl))
            scores.append((s, -i))
        scores.sort(reverse=True)
        return [self.passages[-i] for _, i in scores[:k]]

    def hybrid(self, query: str, k: int) -> list[Passage]:
        pool = max(k, 20)
        fused: dict[str, float] = {}
        by_id = {p.chunk_id: p for p in self.passages}
        for ranking in (self.vector(query, pool), self.bm25(query, pool)):
            for rank, p in enumerate(ranking, start=1):
                fused[p.chunk_id] = fused.get(p.chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        ordered = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [by_id[cid] for cid, _ in ordered]

    def search(self, query: str, k: int, mode: str) -> list[Passage]:
        if mode == "vector":
            return self.vector(query, k)
        if mode == "bm25":
            return self.bm25(query, k)
        if mode == "hybrid":
            return self.hybrid(query, k)
        raise ValueError(f"unknown retrieval mode {mode!r}")


def rerank(query: str, passages: list[Passage], top_n: int) -> list[Passage]:
    q = tokens(query)
    q_bigrams = set(itertools.pairwise(q))

    def score(p: Passage) -> float:
        t = tokens(p.text)
        bigram_hits = len(q_bigrams & set(itertools.pairwise(t)))
        return 0.6 * overlap(query, p.text) + 0.3 * overlap(query, p.title) + 0.1 * min(1, bigram_hits)

    indexed = sorted(enumerate(passages), key=lambda ip: (-score(ip[1]), ip[0]))
    return [p for _, p in indexed[:top_n]]
