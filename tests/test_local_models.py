"""Tests for ragloop.local_models: device resolution, embedder, reranker.

The heavy backends (FlagEmbedding, sentence-transformers) are stubbed at the
``_load`` seam, so tests run without models or weights, on any machine.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

import ragloop.local_models as local_models
from ragloop.judges import RetrievedDoc
from ragloop.local_models import (
    CrossEncoderReranker,
    M3Embedder,
    ModelBackendError,
    resolve_device,
    sparse_vector_parts,
)


class _FakeTorch:
    """A torch stand-in with configurable backend availability."""

    def __init__(self, mps: bool = False, cuda: bool = False):
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))
        self.cuda = SimpleNamespace(is_available=lambda: cuda)


@pytest.fixture
def fake_torch(monkeypatch):
    def install(mps: bool = False, cuda: bool = False):
        monkeypatch.setattr(local_models, "_torch", lambda: _FakeTorch(mps=mps, cuda=cuda))

    return install


# --- device resolution ----------------------------------------------------------


def test_auto_device_prefers_mps_then_cpu(fake_torch):
    fake_torch(mps=True)
    assert resolve_device("auto") == "mps"
    fake_torch(mps=False)
    assert resolve_device("auto") == "cpu"


def test_explicit_devices_are_honored_or_rejected(fake_torch):
    fake_torch(mps=True)
    assert resolve_device("mps") == "mps"
    assert resolve_device("cpu") == "cpu"
    fake_torch(mps=False)
    with pytest.raises(ModelBackendError, match="no MPS backend"):
        resolve_device("mps")
    fake_torch(cuda=False)
    with pytest.raises(ModelBackendError, match="no CUDA device"):
        resolve_device("cuda")


def test_unknown_device_names_are_rejected():
    with pytest.raises(ModelBackendError, match="unknown device"):
        resolve_device("tpu")


# --- M3 embedder -----------------------------------------------------------------


def _fake_m3_model(calls):
    """A BGEM3FlagModel stand-in that records calls and returns canned output."""

    def encode(texts, batch_size=None, max_length=None, **_kwargs):
        calls.append((list(texts), batch_size, max_length))
        dense = [[float(len(text)), 1.0] for text in texts]
        lexical = [{"10": 0.5 + index, "20": 0.25} for index, text in enumerate(texts)]
        return {"dense_vecs": dense, "lexical_weights": lexical}

    return SimpleNamespace(encode=encode)


def test_embedder_rejects_non_m3_models():
    with pytest.raises(ModelBackendError, match="BGE-M3"):
        M3Embedder(model="sentence-transformers/all-MiniLM-L6-v2")


def test_embedder_encodes_dense_and_sparse_in_one_pass_and_caches_queries():
    calls = []
    embedder = M3Embedder(model="BAAI/bge-m3")
    embedder._load = lambda: None
    embedder._model = _fake_m3_model(calls)

    corpus_result = embedder.encode_corpus(["doc one", "doc two"])
    assert corpus_result[0][0] == [7.0, 1.0]  # len("doc one") == 7
    assert corpus_result[0][1] == [(10, 0.5), (20, 0.25)]
    assert corpus_result[1][1] == [(10, 1.5), (20, 0.25)]
    assert calls[0][1] == embedder.batch_size

    # dense() then sparse() on the same text is one encode.
    dense = embedder.dense("query?")
    sparse_pairs = embedder.sparse("query?")
    assert dense == [6.0, 1.0]
    assert sparse_pairs.indices == [10, 20]
    assert [round(v, 2) for v in sparse_pairs.values] == [0.5, 0.25]
    assert len(calls) == 2  # one corpus batch + one cached query encode


def test_embedder_reports_the_m3_dense_dimension():
    assert M3Embedder.DENSE_DIM == 1024


def test_sparse_vector_parts_pad_empty_weights():
    assert sparse_vector_parts([]) == ([0], [0.0])
    assert sparse_vector_parts([(3, 0.5), (7, 2.0)]) == ([3, 7], [0.5, 2.0])
    # Values pass through as-is; non-positive weights are dropped by the
    # lexical-weight conversion, not here.
    assert sparse_vector_parts([(3, 0.0)]) == ([3], [0.0])


# --- cross-encoder reranker -------------------------------------------------------


class _FakeCrossEncoder:
    def predict(self, pairs, batch_size=None):
        # Score by pair text length, reversed, so ordering changes are visible.
        return [float(-len(text)) for _, text in pairs]


def test_reranker_reorders_by_score_and_squashes_to_unit_interval():
    reranker = CrossEncoderReranker(device="cpu")
    reranker._load = lambda: None
    reranker._model = _FakeCrossEncoder()
    assert reranker.device is None  # loading is stubbed; resolution is tested above
    docs = [
        RetrievedDoc(id="d1", title="short", content="x"),
        RetrievedDoc(id="d2", title="much longer title", content="much longer content"),
    ]
    reranked = reranker("query", docs)
    # Scores are negative lengths, so the shorter document ranks first.
    assert [doc.id for doc in reranked] == ["d1", "d2"]
    for doc in reranked:
        assert 0.0 < doc.score < 1.0
        assert math.isfinite(doc.score)


def test_reranker_passes_empty_pools_through():
    reranker = CrossEncoderReranker()
    assert reranker("query", []) == []


def test_build_rerankers_maps_model_names_to_rerankers():
    rerankers = local_models.build_rerankers(["model-a", "model-b"])
    assert set(rerankers) == {"model-a", "model-b"}
    assert all(isinstance(r, CrossEncoderReranker) for r in rerankers.values())
