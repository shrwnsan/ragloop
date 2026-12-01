"""Index a BEIR corpus into a Qdrant collection for ragloop runs.

The corpus is near-passthrough. BEIR records are already passage-sized, so
indexing embeds each record and upserts it, with no markdown parsing and no
chunking. The collection is created with the named vectors
:class:`ragloop.qdrant_adapter.QdrantSearchAdapter` searches: a dense
``dense`` vector (BGE-M3, 1024 dims, cosine) and a sparse ``sparse`` vector
(BGE-M3 lexical weights).

Upserts are idempotent. Point IDs are deterministic UUIDs derived from the
dataset name and the corpus ``_id``, so re-running the indexer rewrites the
same points in place instead of duplicating them: a completed seed is a
no-op beyond the embedding compute, which lets scripts safely re-verify a
seed before a run.

Each point's payload carries the corpus ``_id`` as ``id`` (plus ``title``
and ``content``); the search adapter prefers the payload id, so retrieved
docs keep their BEIR ids and match qrels directly.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable, Sequence

from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
)

from ragloop.beir import BeirDoc
from ragloop.local_models import M3Embedder, ModelBackendError, sparse_vector_parts

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


class IndexerError(RuntimeError):
    """Raised when indexing fails (collection mismatch, client error)."""


def point_id(dataset: str, corpus_id: str) -> str:
    """Deterministic, upsert-stable point ID for one corpus record.

    Keyed on dataset and corpus ``_id`` so the same record always maps to
    the same Qdrant point, in this collection or a copy of it.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ragloop/beir-index/v1/{dataset}/{corpus_id}"))


def build_point(dataset: str, doc: BeirDoc, dense: Sequence[float], sparse_pairs) -> PointStruct:
    """Build one Qdrant point (payload id, dense + sparse named vectors)."""
    indices, values = sparse_vector_parts(sparse_pairs)
    return PointStruct(
        id=point_id(dataset, doc.id),
        vector={
            DENSE_VECTOR_NAME: list(dense),
            SPARSE_VECTOR_NAME: {"indices": indices, "values": values},
        },
        payload={"id": doc.id, "title": doc.title, "content": doc.text},
    )


def ensure_collection(client, collection: str, dense_dim: int) -> None:
    """Create the collection when missing; verify vector config when present."""
    existing = {info.name for info in client.get_collections().collections}
    if collection in existing:
        info = client.get_collection(collection)
        vectors = getattr(info.config.params, "vectors", None)
        sparse = getattr(info.config.params, "sparse_vectors", None)
        dense_name = DENSE_VECTOR_NAME in (vectors or {})
        sparse_name = SPARSE_VECTOR_NAME in (sparse or {})
        if isinstance(vectors, dict) and dense_name and sparse_name:
            return
        raise IndexerError(
            f"collection {collection!r} exists but does not carry the named vectors "
            f"'{DENSE_VECTOR_NAME}' and '{SPARSE_VECTOR_NAME}'; drop it or pick another name"
        )
    client.create_collection(
        collection_name=collection,
        vectors_config={DENSE_VECTOR_NAME: VectorParams(size=dense_dim, distance=Distance.COSINE)},
        sparse_vectors_config={SPARSE_VECTOR_NAME: SparseVectorParams(index=SparseIndexParams())},
    )


def index_corpus(
    docs: Iterable[BeirDoc],
    embedder: M3Embedder,
    client,
    collection: str,
    dataset: str,
    batch_size: int = 16,
    on_batch: Callable[[int, int], None] | None = None,
    upsert_client_factory: Callable[[], object] | None = None,
    rebuild: bool = False,
) -> int:
    """Embed and upsert a corpus in batches; returns the number of points.

    ``upsert_client_factory`` optionally supplies a fresh QdrantClient per
    upsert attempt. Batch embedding leaves each connection idle for minutes,
    and a forwarded container network path can silently drop such idle
    connections: the pooled socket then times out on every reuse while the
    server never sees the request. A fresh connection per attempt sidesteps
    the stale-socket class entirely; upserts stay idempotent either way.

    When the collection already holds points, previously indexed records are
    skipped: their content-derived point IDs are fetched up front and any doc
    that maps to one is not re-embedded. A run interrupted by sleep, a
    network stall, or a crash resumes where it stopped instead of paying the
    full embedding cost again. Pass ``rebuild=True`` to re-embed anyway.
    """
    ensure_collection(client, collection, embedder.DENSE_DIM)
    done: set[str] = set()
    if not rebuild and count_points(client, collection):
        done = existing_point_ids(client, collection)
    indexed = 0
    batch: list[BeirDoc] = []

    def flush(current: list[BeirDoc]) -> None:
        if not current:
            return
        embeddings = embedder.encode_corpus([doc.text for doc in current])
        points = [
            build_point(dataset, doc, dense, sparse)
            for doc, (dense, sparse) in zip(current, embeddings, strict=True)
        ]
        # Upserts are idempotent (content-derived point IDs, wait=True), so a
        # timed-out batch is safe to retry. Long embedding pauses between
        # batches can stall the host-to-VM network path to a containerized
        # Qdrant or expire a keep-alive connection; the request then never
        # reaches the server and the client times out. Backoff gives the path
        # time to recover; the retry lands on a fresh connection.
        attempts = 4
        for attempt in range(attempts):
            upsert_client = upsert_client_factory() if upsert_client_factory else client
            try:
                upsert_client.upsert(collection_name=collection, points=points, wait=True)
                if upsert_client is not client:
                    upsert_client.close()
                break
            except Exception as exc:
                if upsert_client is not client:
                    try:
                        upsert_client.close()
                    except Exception:
                        pass
                if attempt == attempts - 1:
                    raise IndexerError(
                        f"Qdrant upsert failed for collection {collection!r} "
                        f"after {attempts} attempts: {exc}"
                    ) from exc
                time.sleep((5, 15, 30)[attempt])

    for doc in docs:
        if point_id(dataset, doc.id) in done:
            continue
        batch.append(doc)
        if len(batch) >= batch_size:
            flush(batch)
            indexed += len(batch)
            if on_batch is not None:
                on_batch(indexed, len(batch))
            batch = []
    flush(batch)
    indexed += len(batch)
    if on_batch is not None:
        on_batch(indexed, len(batch))
    return indexed


def count_points(client, collection: str) -> int:
    """Point count via the Qdrant count API (seed verification)."""
    return int(client.count(collection_name=collection, exact=True).count)


def existing_point_ids(client, collection: str) -> set[str]:
    """Every point ID already in the collection (scroll, IDs only)."""
    ids: set[str] = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection,
            with_payload=False,
            with_vectors=False,
            limit=4096,
            offset=offset,
        )
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


def make_embedder(model: str, device: str, batch_size: int) -> M3Embedder:
    """Build an embedder, translating backend errors into indexer errors."""
    try:
        return M3Embedder(model=model, device=device, batch_size=batch_size)
    except ModelBackendError as exc:
        raise IndexerError(str(exc)) from exc
