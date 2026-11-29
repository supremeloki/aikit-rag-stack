from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Protocol, Sequence

TOKEN_PATTERN: re.Pattern[str] = re.compile(r"[\w‌]+", re.UNICODE)


class RetrievalError(Exception):
    pass


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


@dataclass(frozen=True)
class ScoredDocument:
    document: Document
    score: float


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


class SparseEncoder(Protocol):
    model_id: str

    def encode(self, text: str) -> dict[str, float]: ...


class TfidfEncoder:
    model_id = "tfidf"

    def __init__(self, corpus: Sequence[str]) -> None:
        self._doc_freqs: Counter[str] = Counter()
        self._total_docs = len(corpus)
        for text in corpus:
            self._doc_freqs.update(set(tokenize(text)))

    def idf(self, term: str) -> float:
        occurrences = self._doc_freqs.get(term, 0)
        if occurrences == 0 or self._total_docs == 0:
            return 0.0
        return math.log((1 + self._total_docs) / (1 + occurrences)) + 1.0

    def encode(self, text: str) -> dict[str, float]:
        counts = Counter(tokenize(text))
        total_terms = sum(counts.values())
        if total_terms == 0:
            return {}
        weights = {
            term: (count / total_terms) * self.idf(term)
            for term, count in counts.items()
        }
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0.0:
            return {}
        return {term: weight / norm for term, weight in weights.items()}


class DenseHashEmbedder:
    model_id = "hashing-dense"

    def __init__(self, dimension: int = 64, seed: int = 11) -> None:
        if dimension < 8:
            raise RetrievalError("dimension must be >= 8")
        import random as _random

        self._dimension = dimension
        self._projections: list[dict[str, float]] = []
        rng = _random.Random(seed)
        for _ in range(dimension):
            row: dict[str, float] = {}
            self._projections.append(row)
        self._rng_values: list[tuple[float, float]] = [
            (rng.gauss(0, 1), rng.random()) for _ in range(4096)
        ]

    def encode(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        tokens = tokenize(text)
        if not tokens:
            return vector
        for token in tokens:
            digest = hash(token) % len(self._rng_values)
            weight, sign_bias = self._rng_values[digest]
            bucket = hash(token + "b") % self._dimension
            vector[bucket] += weight * sign_bias
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


DENSE_DIMENSION = DenseHashEmbedder().encode("probe").__len__()


def sparse_dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(right) < len(left):
        left, right = right, left
    return sum(weight * right.get(term, 0.0) for term, weight in left.items())


def dense_cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_l = math.sqrt(sum(a * a for a in left))
    norm_r = math.sqrt(sum(b * b for b in right))
    if norm_l == 0.0 or norm_r == 0.0:
        return 0.0
    return dot / (norm_l * norm_r)


@dataclass(frozen=True)
class HybridScoreWeights:
    sparse_weight: float = 0.6
    dense_weight: float = 0.4

    def __post_init__(self) -> None:
        total = object.__getattribute__(self, "sparse_weight") + \
            object.__getattribute__(self, "dense_weight")
        if abs(total - 1.0) > 1e-9:
            raise RetrievalError("weights must sum to 1.0")


class HybridRetriever:
    def __init__(
        self,
        documents: Sequence[Document],
        sparse_encoder: SparseEncoder | None = None,
        dense_encoder: DenseHashEmbedder | None = None,
        weights: HybridScoreWeights | None = None,
    ) -> None:
        if not documents:
            raise RetrievalError("empty corpus")
        corpus_texts = [doc.text for doc in documents]
        self.sparse = sparse_encoder or TfidfEncoder(corpus_texts)
        self.dense = dense_encoder or DenseHashEmbedder()
        self.weights = weights or HybridScoreWeights()
        self._docs: dict[str, Document] = {d.doc_id: d for d in documents}
        self._sparse_vectors = {
            doc.doc_id: self.sparse.encode(doc.text) for doc in documents
        }
        self._dense_vectors = {
            doc.doc_id: self.dense.encode(doc.text) for doc in documents
        }

    def search(self, query: str, top_k: int = 5,
               candidate_ids: Iterable[str] | None = None) -> list[ScoredDocument]:
        if top_k < 1:
            raise RetrievalError("top_k must be >= 1")
        query_sparse = self.sparse.encode(query)
        query_dense = self.dense.encode(query)
        allowed = set(candidate_ids) if candidate_ids is not None else None
        scored: list[tuple[str, float]] = []
        for doc_id in self._docs:
            if allowed is not None and doc_id not in allowed:
                continue
            sparse_score = sparse_dot(query_sparse, self._sparse_vectors[doc_id])
            dense_score = dense_cosine(query_dense, self._dense_vectors[doc_id])
            combined = (
                self.weights.sparse_weight * sparse_score
                + self.weights.dense_weight * dense_score
            )
            scored.append((doc_id, combined))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            ScoredDocument(document=self._docs[doc_id], score=round(score, 6))
            for doc_id, score in scored[:top_k]
        ]
