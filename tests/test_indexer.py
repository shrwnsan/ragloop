"""Tests for the BEIR indexer: point ids, collection setup, batched upserts.

All tests use a fake Qdrant client and a stubbed embedder; Qdrant is never
contacted and no model weights are loaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from ragloop.beir import BeirDoc
from ragloop.indexer import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    IndexerError,
    build_point,
    count_points,
    ensure_collection,
    index_corpus,
    point_id,
)


@dataclass
class FakeCollectionInfo:
    name: str


class FakeClient:
    """Records create/upsert/count calls, pretends collections exist."""

    def __init__(self, existing=()):
        self.existing = list(existing)
        self.created = []
        self.upserts = []
        self.counts = {}

    def get_collections(self):
        return type("R", (), {"collections": [FakeCollectionInfo(n) for n in self.existing]})

    def get_collection(self, name):
        # A minimal shape: named dense + sparse vector config.
        return type(
            "C",
            (),
            {
                "config": type(
                    "P",
                    (),
                    {
                        "params": type(
                            "V",
                            (),
                            {
                                "vectors": {DENSE_VECTOR_NAME: object()},
                                "sparse_vectors": {SPARSE_VECTOR_NAME: object()},
                            },
                        )()
                    },
                )()
            },
        )()

    def create_collection(self, collection_name, **kwargs):
        self.created.append((collection_name, kwargs))
        self.existing.append(collection_name)

    def upsert(self, collection_name, points, wait=False):
        self.upserts.append((collection_name, points, wait))
        self.counts[collection_name] = self.counts.get(collection_name, 0) + len(points)

    def count(self, collection_name, exact=False):
        return type("N", (), {"count": self.counts.get(collection_name, 0)})()


@dataclass
class StubEmbedder:
    """Deterministic embedder standing in for BGE-M3 (DENSE_DIM = 1024)."""

    DENSE_DIM = 1024
    batch_size: int = 2
    calls: list = field(default_factory=list)

    def encode_corpus(self, texts):
        self.calls.append(list(texts))
        return [([float(len(text)), 1.0], [(10, 0.5)]) for text in texts]


def test_point_ids_are_deterministic_and_dataset_scoped():
    first = point_id("acme/ds", "doc-1")
    assert first == point_id("acme/ds", "doc-1")
    assert first != point_id("other-ds", "doc-1")
    assert first != point_id("acme/ds", "doc-2")


def test_build_point_carries_payload_id_and_both_vectors():
    doc = BeirDoc(id="doc-9", title="Title", text="body text")
    point = build_point("ds", doc, dense=[1.0, 2.0], sparse_pairs=[(3, 0.5)])
    assert point.payload == {"id": "doc-9", "title": "Title", "content": "body text"}
    assert point.vector[DENSE_VECTOR_NAME] == [1.0, 2.0]
    assert point.vector[SPARSE_VECTOR_NAME].indices == [3]
    assert point.vector[SPARSE_VECTOR_NAME].values == [0.5]


def test_ensure_collection_creates_named_dense_and_sparse_vectors():
    client = FakeClient()
    ensure_collection(client, "fresh", dense_dim=1024)
    ((name, kwargs),) = client.created
    assert name == "fresh"
    assert kwargs["vectors_config"][DENSE_VECTOR_NAME].size == 1024
    assert SPARSE_VECTOR_NAME in kwargs["sparse_vectors_config"]


def test_ensure_collection_passes_when_the_config_matches():
    client = FakeClient(existing=["ready"])
    ensure_collection(client, "ready", dense_dim=1024)  # no create, no raise
    assert client.created == []


def test_ensure_collection_rejects_a_collection_without_the_named_vectors():
    class MismatchClient(FakeClient):
        def get_collection(self, name):
            return type(
                "C",
                (),
                {
                    "config": type(
                        "P",
                        (),
                        {
                            "params": type(
                                "V",
                                (),
                                {"vectors": {}, "sparse_vectors": {}},
                            )()
                        },
                    )()
                },
            )()

    with pytest.raises(IndexerError, match="named vectors"):
        ensure_collection(MismatchClient(existing=["old"]), "old", dense_dim=1024)


def test_index_corpus_upserts_in_embed_batches():
    docs = [BeirDoc(id=f"d{i}", title=f"t{i}", text=f"text {i}") for i in range(5)]
    client = FakeClient()
    embedder = StubEmbedder(batch_size=2)
    progress = []

    indexed = index_corpus(
        docs,
        embedder,
        client,
        "demo",
        dataset="acme/ds",
        batch_size=2,
        on_batch=lambda done, batch: progress.append((done, batch)),
    )
    assert indexed == 5
    # 2 + 2 + 1 docs embedded in three calls; all points upserted.
    assert [len(call) for call in embedder.calls] == [2, 2, 1]
    assert sum(len(points) for _, points, _ in client.upserts) == 5
    assert all(wait for _, _, wait in client.upserts)
    assert progress[-1] == (5, 1)
    # Point ids are stable dataset-scoped uuids; payload ids keep corpus ids.
    first_point = client.upserts[0][1][0]
    assert first_point.payload["id"] == "d0"
    assert first_point.id == point_id("acme/ds", "d0")


def test_index_corpus_creates_the_collection_first():
    docs = [BeirDoc(id="d0", title="", text="x")]
    client = FakeClient()
    index_corpus(docs, StubEmbedder(), client, "demo", dataset="ds")
    assert client.created and client.created[0][0] == "demo"


def test_index_corpus_wraps_client_errors():
    class BrokenClient(FakeClient):
        def upsert(self, collection_name, points, wait=False):
            raise ConnectionError("down")

    docs = [BeirDoc(id="d0", title="", text="x")]
    with pytest.raises(IndexerError, match="Qdrant upsert failed"):
        index_corpus(docs, StubEmbedder(), BrokenClient(), "c", dataset="ds")


def test_count_points_uses_the_exact_count():
    client = FakeClient()
    client.counts["demo"] = 5183
    assert count_points(client, "demo") == 5183


def test_index_corpus_skips_already_indexed_docs():
    """Resume: docs whose point ID is already stored are not re-embedded."""
    docs = [BeirDoc(id=f"d{i}", title=f"t{i}", text=f"text {i}") for i in range(4)]

    class ScrollClient(FakeClient):
        def count(self, collection_name, exact=False):
            return type("N", (), {"count": 1})()

        def scroll(
            self, collection_name, with_payload=False, with_vectors=False, limit=256, offset=None
        ):
            assert offset is None
            stored = point_id("acme/ds", "d0"), point_id("acme/ds", "d1")
            return [type("P", (), {"id": pid})() for pid in stored], None

    embedder = StubEmbedder(batch_size=2)
    client = ScrollClient(existing=["demo"])
    indexed = index_corpus(docs, embedder, client, "demo", dataset="acme/ds")
    assert indexed == 2
    # Only the two new docs were embedded and upserted.
    assert [len(call) for call in embedder.calls] == [2]
    assert [p.payload["id"] for p in client.upserts[0][1]] == ["d2", "d3"]


def test_index_corpus_rebuild_reembeds_everything():
    docs = [BeirDoc(id="d0", title="", text="x")]
    stored = point_id("acme/ds", "d0")

    class ScrollClient(FakeClient):
        def count(self, collection_name, exact=False):
            return type("N", (), {"count": 1})()

        def scroll(
            self, collection_name, with_payload=False, with_vectors=False, limit=256, offset=None
        ):
            return [type("P", (), {"id": stored})()], None

    embedder = StubEmbedder(batch_size=2)
    client = ScrollClient(existing=["demo"])
    indexed = index_corpus(docs, embedder, client, "demo", dataset="acme/ds", rebuild=True)
    assert indexed == 1
