import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest

from rag_engine.core import (
    Document,
    EngineConfig,
    EngineError,
    IndexEmptyError,
    RagEngine,
)
from rag_engine.retrieval.hybrid import (
    DenseHashEmbedder,
    HybridRetriever,
    RetrievalError,
    TfidfEncoder,
)


@pytest.fixture
def corpus():
    return [
        Document(doc_id="db", text="The database stores rows. Queries hit the index."),
        Document(doc_id="nlp", text="Persian text needs a model for vector retrieval."),
        Document(doc_id="ops", text="Cache warming reduces latency for repeated queries."),
    ]


@pytest.fixture
def engine(corpus):
    app = RagEngine()
    app.ingest(corpus)
    return app


def test_tfidf_encoder_normalizes():
    encoder = TfidfEncoder(["database index", "persian model"])
    vector = encoder.encode("database database index")
    norm = sum(v * v for v in vector.values()) ** 0.5
    assert norm == pytest.approx(1.0, abs=1e-6)


def test_dense_embedder_dimension_stable():
    embedder = DenseHashEmbedder(dimension=32)
    first = embedder.encode("some text")
    second = embedder.encode("some text")
    assert len(first) == 32
    assert first == second


def test_hybrid_weights_must_sum_to_one():
    from rag_engine.retrieval.hybrid import HybridScoreWeights

    with pytest.raises(RetrievalError):
        HybridScoreWeights(sparse_weight=0.8, dense_weight=0.4)


def test_retriever_ranks_relevant_doc_first(engine):
    trace = engine.ask("persian model retrieval")
    assert trace.retrieved_ids[0] == "nlp"
    assert trace.answer.citations


def test_ask_before_ingest_raises():
    with pytest.raises(IndexEmptyError):
        RagEngine().ask("anything")


def test_empty_ingest_rejected():
    with pytest.raises(IndexEmptyError):
        RagEngine().ingest([])


def test_answer_cites_source(engine):
    answer = engine.ask("cache warming latency").answer
    assert answer.answer != "insufficient context to answer"
    assert len(answer.citations) >= 1


def test_low_confidence_returns_insufficient():
    engine = RagEngine()
    engine.ingest([Document("a", "completely unrelated content here")])
    result = engine.ask("quantum entanglement physics deep")
    assert result.answer.confidence < 0.15


def test_trace_timings_present(engine):
    trace = engine.ask("database queries")
    assert trace.retrieval_ms >= 0
    assert trace.generation_ms >= 0


def test_snapshot_roundtrip(tmp_path, corpus):
    snapshot = tmp_path / "snap.json"
    original = RagEngine()
    original.ingest(corpus)
    original.save_snapshot(snapshot)

    restored = RagEngine.load_snapshot(snapshot)
    assert restored.indexed_documents == 3


def test_corrupt_snapshot_raises(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(EngineError):
        RagEngine.load_snapshot(bad)


def test_config_respected():
    config = EngineConfig(top_k=2, rerank_keep=1)
    engine = RagEngine(config=config)
    engine.ingest([
        Document("a", "alpha beta gamma"),
        Document("b", "delta epsilon zeta"),
        Document("c", "eta theta iota"),
    ])
    trace = engine.ask("alpha beta")
    assert len(trace.retrieved_ids) <= 2
