# aikit-rag-stack

Retrieval: chunking, embeddings, vector adapters, BM25 indexing and a local hybrid RAG engine.

8 packages, one repository, one CI, one license. Every package keeps its own `src/` layout, its own tests and its own `pyproject.toml`, so any of them still installs and runs on its own. Importing them side by side is the first step: shared helpers and a common release come next.

Why one repo instead of 8: a dozen separate repositories of one module each gave no shared tests, no CI and no release. Side by side, the suite runs in one job and a change in one package can be tested against the rest.

## Packages

| Package | What it does | Python LOC | Tests |
|---|---|---:|---|
| [`document-processing-pipeline`](packages/document-processing-pipeline) | Document ingestion for RAG: extract text from txt/md/json, strip markdown and HTML noise, normalize whitespace, chunk with overlap, enrich metadata —  | 313 | pass |
| [`embedding-pipeline`](packages/embedding-pipeline) | A batch embedding pipeline: chunking, deterministic hashing embedder, cosine search index, and JSON persistence — the ingestion half of every RAG syst | 326 | pass |
| [`embedding-utils`](packages/embedding-utils) | Pure-Python vector math for embeddings: cosine similarity, normalization, mean pooling, and top-k search — the arithmetic layer under every retrieval  | 242 | pass |
| [`knowledge-indexer`](packages/knowledge-indexer) | A BM25 knowledge indexer: document chunking, full Okapi BM25 ranking with IDF scoring, incremental add/remove with dirty rebuilds, and index statistic | 324 | pass |
| [`offline-rag-engine`](packages/offline-rag-engine) | A fully local hybrid RAG engine: TF-IDF sparse + hashing dense retrieval, query reranking, and cited extractive answering — no cloud, no API keys, no  | 559 | pass |
| [`rag-experiment-v1`](packages/rag-experiment-v1) | A minimal, dependency-free RAG pipeline — chunking, bag-of-words embedding, cosine retrieval, and extractive answering — built to understand every mov | 350 | pass |
| [`vector-db-adapter`](packages/vector-db-adapter) | Swap vector databases without rewriting retrieval code: one `VectorAdapter` over a `VectorBackend` protocol, with in-memory and SQLite reference imple | 349 | pass |
| [`vector-search-playground`](packages/vector-search-playground) | A hands-on vector search sandbox: flat indexes with three distance metrics, k-means clustering, and random-projection dimensionality reduction — the c | 337 | pass |

## Run everything

```bash
make test
```

## Run one package

```bash
PYTHONPATH=packages/<name>/src python -m pytest -q packages/<name>/tests
```

## Layout

```
packages/<name>/
  pyproject.toml
  README.md
  src/<package>/
  tests/
```

Local suite at merge time: 8 of 8 packages passing on Python 3.15, Windows.

Every package is dependency-light on purpose: the standard library carries most of it, and `duckdb` is the only heavier one.

## License

MIT, see [LICENSE](LICENSE).
