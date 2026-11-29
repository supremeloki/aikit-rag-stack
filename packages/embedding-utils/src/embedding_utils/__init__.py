from .core import (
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

__all__ = [
    "DimensionMismatchError",
    "EmbeddingError",
    "EmbeddingRecord",
    "EmptyVectorError",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
    "magnitude",
    "mean_vector",
    "normalize",
    "top_k_similar",
]

__version__ = "0.1.0"
