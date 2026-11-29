from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .generation.answer import (
    AnswerGenerator,
    CitedAnswer,
    EmptyContextError,
    ExtractiveCitedGenerator,
    Reranker,
)
from .retrieval.hybrid import (
    DenseHashEmbedder,
    Document,
    HybridRetriever,
    RetrievalError,
    TfidfEncoder,
)


class EngineError(Exception):
    pass


class IndexEmptyError(EngineError):
    pass


@dataclass(frozen=True)
class IngestResult:
    documents: int
    duration_ms: float


@dataclass(frozen=True)
class QueryTrace:
    query: str
    retrieved_ids: tuple[str, ...]
    retrieval_ms: float
    generation_ms: float
    answer: CitedAnswer


@dataclass
class EngineConfig:
    top_k: int = 5
    rerank_keep: int = 3
    sparse_weight: float = 0.6
    dense_weight: float = 0.4
    metadata: dict[str, Any] = field(default_factory=dict)


class RagEngine:
    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self._documents: list[Document] = []
        self._retriever: HybridRetriever | None = None
        self._generator: AnswerGenerator = ExtractiveCitedGenerator()
        self._reranker = Reranker()
        self.query_count = 0

    @property
    def indexed_documents(self) -> int:
        return len(self._documents)

    def ingest(self, documents: Sequence[Document]) -> IngestResult:
        if not documents:
            raise IndexEmptyError("no documents to ingest")
        started = time.perf_counter()
        self._documents = list(documents)
        self._retriever = HybridRetriever(
            self._documents,
            weights=self._hybrid_weights(),
        )
        duration = (time.perf_counter() - started) * 1000
        return IngestResult(documents=len(documents), duration_ms=duration)

    def _hybrid_weights(self) -> Any:
        from .retrieval.hybrid import HybridScoreWeights

        return HybridScoreWeights(
            sparse_weight=self.config.sparse_weight,
            dense_weight=self.config.dense_weight,
        )

    def ask(self, query: str) -> QueryTrace:
        if self._retriever is None:
            raise IndexEmptyError("call ingest() before ask()")
        retrieval_started = time.perf_counter()
        candidates = self._retriever.search(query, top_k=self.config.top_k)
        candidate_docs = [scored.document for scored in candidates]
        reranked = self._reranker.rerank(query, candidate_docs, keep=self.config.rerank_keep)
        retrieval_duration = (time.perf_counter() - retrieval_started) * 1000

        generation_started = time.perf_counter()
        context_docs = [doc for doc, _ in reranked] or candidate_docs[:1]
        answer = self._generator.generate(query, context_docs)
        generation_duration = (time.perf_counter() - generation_started) * 1000

        self.query_count += 1
        return QueryTrace(
            query=query,
            retrieved_ids=tuple(scored.document.doc_id for scored in candidates),
            retrieval_ms=round(retrieval_duration, 3),
            generation_ms=round(generation_duration, 3),
            answer=answer,
        )

    def save_snapshot(self, path: Path) -> None:
        payload = {
            "documents": [
                {"doc_id": doc.doc_id, "text": doc.text}
                for doc in self._documents
            ],
            "config": {
                "top_k": self.config.top_k,
                "rerank_keep": self.config.rerank_keep,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    @classmethod
    def load_snapshot(cls, path: Path) -> "RagEngine":
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EngineError(f"cannot load snapshot: {exc}") from exc
        engine = cls(EngineConfig(**payload.get("config", {})))
        docs = [Document(doc_id=d["doc_id"], text=d["text"]) for d in payload["documents"]]
        engine.ingest(docs)
        return engine


__all__ = [
    "DenseHashEmbedder",
    "Document",
    "EngineConfig",
    "EngineError",
    "ExtractiveCitedGenerator",
    "IndexEmptyError",
    "RagEngine",
    "TfidfEncoder",
]
