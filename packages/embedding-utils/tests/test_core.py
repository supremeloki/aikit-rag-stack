import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from embedding_utils import (
    DimensionMismatchError,
    EmbeddingError,
    EmbeddingRecord,
    EmptyVectorError,
    cosine_similarity,
    dot_product,
    euclidean_distance,
    magnitude,
    mean_vector,
    normalize,
    top_k_similar,
)


def test_dot_product_basic():
    assert dot_product([1, 2, 3], [4, 5, 6]) == 32


def test_cosine_identical_is_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_cosine_orthogonal_is_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_cosine_opposite_is_minus_one():
    assert cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_magnitude_pythagoras():
    assert magnitude([3, 4]) == pytest.approx(5.0)


def test_normalize_produces_unit_vector():
    unit = normalize([3, 4])
    assert magnitude(unit) == pytest.approx(1.0)


def test_normalize_zero_vector_raises():
    with pytest.raises(EmptyVectorError):
        normalize([0, 0, 0])


def test_dimension_mismatch_detected():
    with pytest.raises(DimensionMismatchError):
        dot_product([1, 2], [1, 2, 3])


def test_empty_vectors_rejected():
    with pytest.raises(EmptyVectorError):
        magnitude([])


def test_euclidean_distance():
    assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0)


def test_mean_vector_average():
    result = mean_vector([[1, 3], [3, 5]])
    assert result == [pytest.approx(2.0), pytest.approx(4.0)]


def test_mean_of_none_raises():
    with pytest.raises(EmptyVectorError):
        mean_vector([])


def test_top_k_orders_by_similarity():
    query = [1.0, 0.0]
    candidates = {
        "same": [2.0, 0.0],
        "orthogonal": [0.0, 5.0],
        "opposite": [-1.0, 0.0],
    }
    ranked = top_k_similar(query, candidates, k=3)
    keys = [key for key, _ in ranked]
    assert keys == ["same", "orthogonal", "opposite"]


def test_top_k_invalid_count():
    with pytest.raises(EmbeddingError):
        top_k_similar([1], {"a": [1]}, k=0)


def test_embedding_record_normalizes_copy():
    record = EmbeddingRecord(text="hi", vector=(3.0, 4.0), model="test")
    unit = record.normalized()
    assert record.vector == (3.0, 4.0)
    assert magnitude(unit.vector) == pytest.approx(1.0)
