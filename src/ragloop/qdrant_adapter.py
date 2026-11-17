"""Qdrant search adapter: maps a retrieval config to a Qdrant query.

Ported from the reference implementation's search execution
(docs/tasks/0001-extraction-roadmap.md, item 4).

This is the only module in ragloop that knows about Qdrant. Everything else
works against the :class:`ragloop.eval.SearchAdapter` protocol.

The mapping (all keys optional except where noted):

- ``top_k`` (int, default 5): final result count.
- ``rerank`` (bool, default False): two-stage retrieval. When true, Qdrant
  returns a candidate pool of ``rerank_candidates`` results which a reranker
  reorders before the adapter cuts back to ``top_k``.
- ``rerank_candidates`` (int, default 20): candidate pool size; must be at
  least ``top_k``.
- ``dense_weight`` / ``sparse_weight`` (floats, defaults 0.5 / 0.5):
  hybrid search. Both prefetch budgets are split proportionally to the
  weights (Qdrant's RRF fusion has no native weight parameter, so the weights
  control the per-source candidate budget). A weight of 0 drops that source,
  turning hybrid search into single-source search.
- ``reranker_model`` (str, default ""): key of the reranker to use when
  ``rerank`` is true.

Dense query vectors come from an injected ``embed`` callable or from
server-side inference via ``dense_model`` (a :class:`qdrant_client.models.Document`).
Sparse query vectors come from an injected ``sparse_embed`` callable (a
client-side sparse encoder such as BGE-M3 lexical weights), or from
``sparse_model`` (for example a bm25-style model id), checked in that order.

Point payloads may carry their own ``id``; when present it overrides the
point id in the returned :class:`RetrievedDoc`. Indexers use this to hand
back stable external document ids (BEIR corpus ids, say) so downstream
scoring can match them against qrels without a lookup table.

Server-side reranking is not part of qdrant-client 1.20's query models, so
rerank is a client-side second stage: the adapter looks up
``reranker_model`` in the ``rerankers`` mapping passed at construction
(``model name -> callable(query, candidate docs) -> reordered docs``) and
raises :class:`QdrantSearchError` when the model is not registered. This
keeps the adapter thin and the reranker implementation pluggable.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient, models

from ragloop.judges import RetrievedDoc

DEFAULT_TOP_K = 5
DEFAULT_RERANK_CANDIDATES = 20


class SearchConfigError(ValueError):
    """Raised when a retrieval config mapping cannot be mapped to a Qdrant query."""


class QdrantSearchError(RuntimeError):
    """Raised when search execution fails (missing reranker, client error)."""


RerankerFn = Callable[[str, Sequence[RetrievedDoc]], Sequence[RetrievedDoc]]


@dataclass(frozen=True)
class SearchParams:
    """Retrieval parameters extracted from a config mapping."""

    top_k: int = DEFAULT_TOP_K
    rerank: bool = False
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES
    dense_weight: float = 0.5
    sparse_weight: float = 0.5
    reranker_model: str = ""


def search_params_from_config(config: Mapping[str, Any]) -> SearchParams:
    """Extract and validate retrieval parameters from a config mapping.

    ``sparse_weight`` defaults to ``1 - dense_weight`` when absent, so a
    config that only tunes ``dense_weight`` stays a valid hybrid spec.
    """
    top_k = config.get("top_k", DEFAULT_TOP_K)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise SearchConfigError(f"top_k must be an integer >= 1, got {top_k!r}")

    rerank = config.get("rerank", False)
    if not isinstance(rerank, bool):
        raise SearchConfigError(f"rerank must be a boolean, got {rerank!r}")

    rerank_candidates = config.get("rerank_candidates", DEFAULT_RERANK_CANDIDATES)
    if (
        isinstance(rerank_candidates, bool)
        or not isinstance(rerank_candidates, int)
        or rerank_candidates < 1
    ):
        raise SearchConfigError(
            f"rerank_candidates must be an integer >= 1, got {rerank_candidates!r}"
        )
    if rerank_candidates < top_k:
        raise SearchConfigError(
            f"rerank_candidates ({rerank_candidates}) must be at least top_k ({top_k})"
        )

    dense_weight = config.get("dense_weight", 0.5)
    sparse_weight = config.get("sparse_weight", 1.0 - float(dense_weight))
    for name, weight in (("dense_weight", dense_weight), ("sparse_weight", sparse_weight)):
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise SearchConfigError(f"{name} must be a number, got {weight!r}")
        if weight < 0:
            raise SearchConfigError(f"{name} must be >= 0, got {weight}")
    dense_weight = float(dense_weight)
    sparse_weight = float(sparse_weight)
    if dense_weight + sparse_weight <= 0:
        raise SearchConfigError("dense_weight and sparse_weight cannot both be zero")

    reranker_model = config.get("reranker_model", "")
    if not isinstance(reranker_model, str):
        raise SearchConfigError(f"reranker_model must be a string, got {reranker_model!r}")

    return SearchParams(
        top_k=top_k,
        rerank=rerank,
        rerank_candidates=rerank_candidates,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        reranker_model=reranker_model,
    )


@dataclass(frozen=True)
class QueryPlan:
    """The Qdrant query the adapter would execute for a config and query.

    Exposed so tests (and callers) can inspect the mapping without a live
    client: ``query`` is the query vector input or fusion directive,
    ``prefetch`` lists the per-source candidate fetches, and ``limit`` is the
    fetch depth (``top_k``, or ``rerank_candidates`` when reranking).
    """

    query: Any
    prefetch: tuple[models.Prefetch, ...] | None
    limit: int


class QdrantSearchAdapter:
    """Execute golden-set searches against one Qdrant collection."""

    def __init__(
        self,
        collection: str,
        *,
        client: Any | None = None,
        qdrant_url: str = "http://localhost:6333",
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "sparse",
        dense_model: str = "",
        sparse_model: str = "",
        embed: Callable[[str], list[float]] | None = None,
        sparse_embed: Callable[[str], models.SparseVector] | None = None,
        rerankers: Mapping[str, RerankerFn] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.collection = collection
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name
        self.dense_model = dense_model
        self.sparse_model = sparse_model
        self.embed = embed
        self.sparse_embed = sparse_embed
        self.rerankers = dict(rerankers or {})
        self._client = (
            client if client is not None else QdrantClient(url=qdrant_url, timeout=int(timeout_s))
        )

    def search(self, config: Mapping[str, Any], query: str) -> list[RetrievedDoc]:
        """Run one search: build the query, execute it, optionally rerank."""
        params = search_params_from_config(config)
        plan = self.build_query(params, query)
        try:
            response = self._client.query_points(
                collection_name=self.collection,
                query=plan.query,
                prefetch=list(plan.prefetch) if plan.prefetch else None,
                limit=plan.limit,
                with_payload=True,
            )
        except SearchConfigError:
            raise
        except Exception as exc:
            raise QdrantSearchError(
                f"Qdrant query failed for collection {self.collection!r}: {exc}"
            ) from exc
        docs = [self._doc_from_point(point) for point in response.points]
        if params.rerank:
            docs = self._apply_reranker(params.reranker_model, query, docs)
        return docs[: params.top_k]

    def build_query(self, params: SearchParams, query: str) -> QueryPlan:
        """Map search parameters to a Qdrant query plan (testable seam).

        Every path goes through prefetch legs plus an RRF fusion: named-vector
        collections require an explicit ``using`` on each leg, and a fusion
        over a single leg is valid Qdrant (it returns that leg's ranking).
        """
        limit = params.rerank_candidates if params.rerank else params.top_k
        use_dense = params.dense_weight > 0
        use_sparse = params.sparse_weight > 0
        if not use_dense and not use_sparse:
            # search_params_from_config already rejects zero total weight.
            raise SearchConfigError("dense_weight and sparse_weight cannot both be zero")

        if use_dense and not use_sparse:
            dense_limit, sparse_limit = limit, 0
        elif use_sparse and not use_dense:
            dense_limit, sparse_limit = 0, limit
        else:
            dense_limit, sparse_limit = self._split_budget(limit, params)

        prefetch = []
        if dense_limit:
            prefetch.append(
                models.Prefetch(
                    query=self._dense_query(query),
                    using=self.dense_vector_name,
                    limit=dense_limit,
                )
            )
        if sparse_limit:
            prefetch.append(
                models.Prefetch(
                    query=self._sparse_query(query),
                    using=self.sparse_vector_name,
                    limit=sparse_limit,
                )
            )
        return QueryPlan(
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            prefetch=prefetch,
            limit=limit,
        )

    def _split_budget(self, limit: int, params: SearchParams) -> tuple[int, int]:
        """Split the candidate budget between dense and sparse by weight."""
        total = params.dense_weight + params.sparse_weight
        dense_limit = max(1, round(limit * params.dense_weight / total))
        sparse_limit = max(1, limit - dense_limit)
        return dense_limit, sparse_limit

    def _dense_query(self, query: str) -> Any:
        if self.embed is not None:
            return list(self.embed(query))
        if self.dense_model:
            return models.Document(text=query, model=self.dense_model)
        raise SearchConfigError(
            "cannot build a dense query: configure an embed callable or dense_model"
        )

    def _sparse_query(self, query: str) -> Any:
        if self.sparse_embed is not None:
            return self.sparse_embed(query)
        if self.sparse_model:
            return models.Document(text=query, model=self.sparse_model)
        raise SearchConfigError(
            "cannot build a sparse query: configure a sparse_embed callable or sparse_model"
        )

    def _apply_reranker(
        self, model: str, query: str, docs: Sequence[RetrievedDoc]
    ) -> list[RetrievedDoc]:
        reranker = self.rerankers.get(model)
        if reranker is None:
            raise QdrantSearchError(
                f"rerank is enabled but no reranker is registered for model {model!r}; "
                "pass one via QdrantSearchAdapter(rerankers={...})"
            )
        return list(reranker(query, docs))

    def _doc_from_point(self, point: Any) -> RetrievedDoc:
        payload = point.payload if isinstance(point.payload, dict) else {}
        title = payload.get("title", "")
        content = payload.get("content", "")
        # A payload id (stable external document id) wins over the point id so
        # scoring can match retrieved docs against qrels without a lookup.
        doc_id = payload.get("id") or str(point.id)
        return RetrievedDoc(
            id=doc_id if isinstance(doc_id, str) else str(doc_id),
            title=title if isinstance(title, str) else "",
            content=content if isinstance(content, str) else "",
            score=float(point.score),
        )
