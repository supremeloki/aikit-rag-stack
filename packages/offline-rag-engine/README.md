# offline-rag-engine

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A fully local hybrid RAG engine: TF-IDF sparse + hashing dense retrieval, query reranking, and cited extractive answering — no cloud, no API keys, no model downloads required.

## 🚀 Overview

This is the serious entry into AI systems of the 2025 roadmap: a complete retrieval-augmented generation engine that runs on any laptop. **Hybrid retrieval** blends a TF-IDF sparse encoder (exact term matching) with a deterministic hashing dense embedder (semantic-ish generalization), weighted 60/40 by default. Retrieved candidates are **reranked** by query-term coverage before an **extractive generator** produces answers with explicit citations — and honest "insufficient context" when grounding is weak.

## ✨ Features

- **Hybrid scoring:** sparse TF-IDF + dense hashing vectors combined with configurable weights (validated to sum to 1.0)
- **Deterministic dense encoder:** feature-hashing embedder with seeded projection — same input, same vector, forever
- **Rerank stage:** query-term-coverage rescoring keeps the most grounded candidates
- **Cited answers:** every answer names its source document; low-confidence queries return `insufficient context` instead of hallucinating
- **Query traces:** per-query retrieval/generation timings plus retrieved IDs for debugging
- **Snapshot persistence:** save/load the full index as JSON; corrupt files raise typed errors
- **Zero runtime dependencies** — runs anywhere Python runs

## 🚧 Structure

```
offline-rag-engine/
├── src/rag_engine/
│   ├── __init__.py
│   ├── core.py
│   ├── generation/
│   │   ├── __init__.py
│   │   └── answer.py
│   └── retrieval/
│       ├── __init__.py
│       └── hybrid.py
├── tests/
│   └── test_engine.py
├── README.md
└── pyproject.toml
```

## 📦 Installation

```bash
git clone https://github.com/supremeloki/offline-rag-engine.git
cd offline-rag-engine
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

## 📋 Requirements

- Python 3.11+
- No runtime dependencies

## 🏃 Quick Start

```python
from rag_engine.core import Document, RagEngine

engine = RagEngine()
engine.ingest([
    Document(doc_id="db", text="The database stores rows. Queries hit the index."),
    Document(doc_id="nlp", text="Persian text needs a model for vector retrieval."),
])

trace = engine.ask("persian model retrieval")
print(trace.answer.answer)
print(trace.answer.citations)
print(f"retrieved in {trace.retrieval_ms}ms")
```

### Persistence

```python
engine.save_snapshot(Path("index.json"))
restored = RagEngine.load_snapshot(Path("index.json"))
```

## 🔧 Error Handling

```text
RetrievalError          # empty corpus / bad weights / bad top_k
EngineError
└── IndexEmptyError     # ask() before ingest()
GenerationError
└── EmptyContextError   # generator invoked with zero contexts
```

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📝 Code Quality

- Full type hints (`X | None` style), frozen dataclasses throughout
- Zero comments — names carry the meaning
- Protocol seams (`SparseEncoder`, `AnswerGenerator`) keep stages swappable

## 📄 License

MIT — see [LICENSE](LICENSE).

## 👤 Author

**Kooroush Masoumi**

---

⭐ Star this repo if you find it useful!
