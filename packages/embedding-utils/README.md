# embedding-utils

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Pure-Python vector math for embeddings: cosine similarity, normalization, mean pooling, and top-k search — the arithmetic layer under every retrieval system.

## 🚀 Overview

Embedding workflows need a handful of vector operations done *correctly* with clear failure modes. `embedding-utils` provides exactly that: validated vectors (empty and dimension-mismatch errors are typed, not silent), unit-normalization, cosine/euclidean metrics, mean pooling for sentence bundles, and `top_k_similar` for quick brute-force ranking over small candidate sets.

## ✨ Features

- **Typed failures:** `EmptyVectorError` / `DimensionMismatchError` under one base — no NaN surprises
- **Core metrics:** `dot_product`, `cosine_similarity`, `euclidean_distance`, `magnitude`
- **Normalization:** unit-length projection; zero vectors explicitly rejected
- **Mean pooling:** average any number of same-dimension vectors in one call
- **Top-k search:** ranked nearest candidates by cosine for small/medium collections
- **Immutable records:** `EmbeddingRecord` pairs text + vector + model id; `normalized()` returns a copy
- **Zero dependencies** — pure `math` module

## 🚧 Structure

```
embedding-utils/
├── src/embedding_utils/
│   ├── __init__.py
│   └── core.py
├── tests/
│   └── test_core.py
├── README.md
└── pyproject.toml
```

## 📦 Installation

```bash
git clone https://github.com/supremeloki/embedding-utils.git
cd embedding-utils
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## 📋 Requirements

- Python 3.11+
- No runtime dependencies

## 🏃 Quick Start

```python
from embedding_utils import cosine_similarity, normalize, top_k_similar

query = normalize([1.0, 2.0, 3.0])
doc_a = normalize([0.5, 1.0, 1.5])

print(cosine_similarity(query, doc_a))

ranked = top_k_similar(
    query,
    {"doc_a": doc_a, "doc_b": [0.1, 0.9, 0.2], "doc_c": [-1.0, -2.0, -3.0]},
    k=2,
)
```

## 🔧 Error Handling

```text
EmbeddingError
├── EmptyVectorError         # zero-length or zero-magnitude input
└── DimensionMismatchError   # operands of different dimensions
```

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📝 Code Quality

- Full type hints (`X | None` style), frozen records
- Zero comments — names carry the meaning
- Pure stdlib — deterministic across platforms

## 📄 License

MIT — see [LICENSE](LICENSE).

## 👤 Author

**Kooroush Masoumi**

---

⭐ Star this repo if you find it useful!
