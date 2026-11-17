"""Tests for the Qdrant search adapter: config mapping and query construction.

All tests run against a fake client; Qdrant is never contacted.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models

from ragloop.judges import RetrievedDoc
from ragloop.qdrant_adapter import (
    QdrantSearchAdapter,
    QdrantSearchError,
    QueryPlan,
    SearchConfigError,
    SearchParams,
    search_params_from_config,
)


class FakeClient:
    """Captures query_points calls and returns canned points."""

    def __init__(self, points):
        self.calls = []
        self._points = points

    def query_points(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(points=self._points)


def _point(point_id: str, score: float, payload=None):
    return SimpleNamespace(id=point_id, score=score, payload=payload or {})


def _embed(_query: str) -> list[float]:
    return [0.1, 0.2]


def test_search_params_defaults_match_reference_hybrid():
    params = search_params_from_config({})
    assert params.top_k == 5
    assert params.rerank is False
    assert params.rerank_candidates == 20
    assert params.dense_weight == 0.5
    assert params.sparse_weight == 0.5
    assert params.reranker_model == ""


def test_search_params_full_mapping():
    params = search_params_from_config(
        {
            "top_k": 4,
            "rerank": True,
            "rerank_candidates": 10,
            "dense_weight": 0.7,
            "sparse_weight": 0.3,
            "reranker_model": "test-reranker",
        }
    )
    assert params == SearchParams(
        top_k=4,
        rerank=True,
        rerank_candidates=10,
        dense_weight=0.7,
        sparse_weight=0.3,
        reranker_model="test-reranker",
    )


def test_sparse_weight_defaults_to_one_minus_dense_weight():
    params = search_params_from_config({"dense_weight": 0.8})
    assert params.dense_weight == 0.8
    assert params.sparse_weight == pytest.approx(0.2)


@pytest.mark.parametrize(
    "config, message",
    [
        ({"top_k": 0}, "top_k"),
        ({"top_k": True}, "top_k"),
        ({"top_k": 2.5}, "top_k"),
        ({"rerank": "yes"}, "rerank"),
        ({"top_k": 5, "rerank_candidates": 3}, "rerank_candidates"),
        ({"dense_weight": -1}, "dense_weight"),
        ({"dense_weight": 0, "sparse_weight": 0}, "cannot both be zero"),
        ({"reranker_model": 5}, "reranker_model"),
    ],
)
def test_search_params_rejects_invalid_configs(config, message):
    with pytest.raises(SearchConfigError, match=message):
        search_params_from_config(config)


def test_dense_only_query_uses_the_embedded_vector():
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([]), embed=_embed)
    plan = adapter.build_query(search_params_from_config({"top_k": 3, "dense_weight": 1.0}), "q")
    assert isinstance(plan, QueryPlan)
    assert plan.query == models.FusionQuery(fusion=models.Fusion.RRF)
    (leg,) = plan.prefetch
    assert leg.using == "dense"
    assert leg.query == [0.1, 0.2]
    assert leg.limit == 3
    assert plan.limit == 3


def test_hybrid_query_fuses_dense_and_sparse_prefetch_with_rrf():
    adapter = QdrantSearchAdapter(
        "demo-docs",
        client=FakeClient([]),
        embed=_embed,
        sparse_model="test-sparse-model",
    )
    plan = adapter.build_query(search_params_from_config({"top_k": 4}), "q")
    assert plan.query == models.FusionQuery(fusion=models.Fusion.RRF)
    dense, sparse = plan.prefetch
    assert dense.using == "dense"
    assert dense.query == [0.1, 0.2]
    assert sparse.using == "sparse"
    assert sparse.query == models.Document(text="q", model="test-sparse-model")
    # Budget 4 split 50/50 between the two sources.
    assert (dense.limit, sparse.limit) == (2, 2)
    assert plan.limit == 4


def test_prefetch_budget_splits_by_hybrid_weights():
    adapter = QdrantSearchAdapter(
        "demo-docs",
        client=FakeClient([]),
        embed=_embed,
        sparse_model="test-sparse-model",
    )
    params = search_params_from_config({"top_k": 10, "dense_weight": 0.7, "sparse_weight": 0.3})
    dense, sparse = adapter.build_query(params, "q").prefetch
    assert (dense.limit, sparse.limit) == (7, 3)


def test_rerank_fetches_a_larger_candidate_pool():
    adapter = QdrantSearchAdapter(
        "demo-docs",
        client=FakeClient([]),
        embed=_embed,
        sparse_model="test-sparse-model",
    )
    params = search_params_from_config({"top_k": 3, "rerank": True, "rerank_candidates": 10})
    plan = adapter.build_query(params, "q")
    assert plan.limit == 10


def test_search_executes_the_plan_and_maps_points_to_docs():
    client = FakeClient([_point("d1", 0.9, {"title": "T", "content": "C"}), _point("d2", 0.8)])
    adapter = QdrantSearchAdapter("demo-docs", client=client, embed=_embed)
    docs = adapter.search({"top_k": 3, "dense_weight": 1.0}, "q")
    call = client.calls[0]
    assert call["collection_name"] == "demo-docs"
    assert call["limit"] == 3
    assert call["with_payload"] is True
    (leg,) = call["prefetch"]
    assert leg.using == "dense"
    assert leg.limit == 3
    assert docs == [
        RetrievedDoc(id="d1", title="T", content="C", score=0.9),
        RetrievedDoc(id="d2", title="", content="", score=0.8),
    ]


def test_search_with_rerank_reorders_the_pool_then_cuts_to_top_k():
    client = FakeClient(
        [_point("d1", 0.9), _point("d2", 0.8), _point("d3", 0.7), _point("d4", 0.6)]
    )
    adapter = QdrantSearchAdapter(
        "demo-docs",
        client=client,
        embed=_embed,
        rerankers={"test-reranker": lambda query, docs: list(reversed(docs))},
    )
    docs = adapter.search(
        {
            "top_k": 2,
            "rerank": True,
            "rerank_candidates": 4,
            "reranker_model": "test-reranker",
            "dense_weight": 1.0,
        },
        "q",
    )
    assert client.calls[0]["limit"] == 4
    assert [doc.id for doc in docs] == ["d4", "d3"]


def test_search_with_rerank_requires_a_registered_model():
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([]), embed=_embed)
    with pytest.raises(QdrantSearchError, match="no reranker is registered"):
        adapter.search(
            {
                "top_k": 2,
                "rerank": True,
                "rerank_candidates": 4,
                "reranker_model": "unregistered",
                "dense_weight": 1.0,
            },
            "q",
        )


def test_dense_query_needs_an_embed_callable_or_a_model():
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([]))
    with pytest.raises(SearchConfigError, match="dense query"):
        adapter.search({"top_k": 3, "dense_weight": 1.0}, "q")


def test_sparse_query_needs_a_sparse_model():
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([]), embed=_embed)
    with pytest.raises(SearchConfigError, match="sparse query"):
        adapter.search({"top_k": 3, "dense_weight": 0.0}, "q")


def test_dense_model_falls_back_to_server_side_inference():
    adapter = QdrantSearchAdapter(
        "demo-docs", client=FakeClient([]), dense_model="test-dense-model"
    )
    plan = adapter.build_query(search_params_from_config({"dense_weight": 1.0}), "q")
    assert plan.query == models.FusionQuery(fusion=models.Fusion.RRF)
    (leg,) = plan.prefetch
    assert leg.using == "dense"
    assert leg.query == models.Document(text="q", model="test-dense-model")


def test_adapter_builds_a_real_client_by_default():
    adapter = QdrantSearchAdapter("demo-docs")
    assert isinstance(adapter._client, QdrantClient)


def test_client_errors_surface_as_qdrant_search_errors():
    class BrokenClient:
        def query_points(self, **kwargs):
            raise ConnectionError("index down")

    adapter = QdrantSearchAdapter("demo-docs", client=BrokenClient(), embed=_embed)
    with pytest.raises(QdrantSearchError, match="Qdrant query failed"):
        adapter.search({"top_k": 3, "dense_weight": 1.0}, "q")


def test_sparse_embed_callable_takes_precedence_over_the_sparse_model():
    sparse_vectors = []

    def sparse_embed(query):
        sparse_vectors.append(query)
        return models.SparseVector(indices=[3], values=[1.5])

    adapter = QdrantSearchAdapter(
        "demo-docs",
        client=FakeClient([]),
        embed=_embed,
        sparse_embed=sparse_embed,
        sparse_model="unused-server-model",
    )
    plan = adapter.build_query(search_params_from_config({"top_k": 4}), "q")
    dense, sparse = plan.prefetch
    assert sparse.query == models.SparseVector(indices=[3], values=[1.5])
    assert sparse_vectors == ["q"]


def test_payload_id_overrides_the_point_id():
    point = _point("uuid-1", 0.9, {"id": "corpus-doc-7", "title": "T", "content": "C"})
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([point]), embed=_embed)
    docs = adapter.search({"top_k": 3, "dense_weight": 1.0}, "q")
    assert docs[0].id == "corpus-doc-7"


def test_missing_payload_id_falls_back_to_the_point_id():
    point = _point("uuid-1", 0.9, {"title": "T"})
    adapter = QdrantSearchAdapter("demo-docs", client=FakeClient([point]), embed=_embed)
    docs = adapter.search({"top_k": 3, "dense_weight": 1.0}, "q")
    assert docs[0].id == "uuid-1"
