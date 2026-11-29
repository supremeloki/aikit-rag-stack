from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

Vector = list[float]


class EmbeddingError(Exception):
    pass


class DimensionMismatchError(EmbeddingError):
    def __init__(self, left: int, right: int) -> None:
        super().__init__(f"dimension mismatch: {left} vs {right}")


class EmptyVectorError(EmbeddingError):
    pass


@dataclass(frozen=True)
class EmbeddingRecord:
    text: str
    vector: tuple[float, ...]
    model: str

    @property
    def dimension(self) -> int:
        return len(self.vector)

    def normalized(self) -> "EmbeddingRecord":
        return EmbeddingRecord(
            text=self.text,
            vector=normalize(self.vector),
            model=self.model,
        )


def validate_vector(vector: Sequence[float], expected_dim: int | None = None) -> None:
    if not vector:
        raise EmptyVectorError("vector is empty")
    if expected_dim is not None and len(vector) != expected_dim:
        raise DimensionMismatchError(expected_dim, len(vector))


def dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    validate_vector(left)
    validate_vector(right)
    if len(left) != len(right):
        raise DimensionMismatchError(len(left), len(right))
    return sum(a * b for a, b in zip(left, right))


def magnitude(vector: Sequence[float]) -> float:
    validate_vector(vector)
    return math.sqrt(sum(value * value for value in vector))


def normalize(vector: Sequence[float]) -> Vector:
    norm = magnitude(vector)
    if norm == 0.0:
        raise EmptyVectorError("cannot normalize zero vector")
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    validate_vector(left)
    validate_vector(right)
    if len(left) != len(right):
        raise DimensionMismatchError(len(left), len(right))
    left_norm = magnitude(left)
    right_norm = magnitude(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot_product(left, right) / (left_norm * right_norm)


def euclidean_distance(left: Sequence[float], right: Sequence[float]) -> float:
    validate_vector(left)
    validate_vector(right)
    if len(left) != len(right):
        raise DimensionMismatchError(len(left), len(right))
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def mean_vector(vectors: Iterable[Sequence[float]]) -> Vector:
    collected = [list(v) for v in vectors]
    if not collected:
        raise EmptyVectorError("no vectors provided")
    dim = len(collected[0])
    for vector in collected[1:]:
        validate_vector(vector, dim)
    count = float(len(collected))
    return [
        sum(column) / count
        for column in zip(*collected)
    ]


def top_k_similar(
    query: Sequence[float],
    candidates: dict[str, Sequence[float]],
    k: int = 5,
) -> list[tuple[str, float]]:
    if k < 1:
        raise EmbeddingError("k must be >= 1")
    scored = [
        (key, cosine_similarity(query, vector))
        for key, vector in candidates.items()
    ]
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]
