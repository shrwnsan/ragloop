"""Local embedding and reranking backends for indexing and live runs.

`ragloop index` and live runs need dense and sparse query vectors from one
model. The default backend is BGE-M3 (dense 1024-d cosine plus sparse
lexical weights in a single encode pass) via FlagEmbedding, and the default
reranker is a cross-encoder via sentence-transformers. Both backends are
optional dependencies (the ``embed`` extra): importing :mod:`ragloop.local_models`
is always safe, and the model classes import their heavy dependencies lazily
on first use.

Device handling follows the reference deployment pattern: ``auto`` picks MPS
on Apple silicon (embedding runs there), and reranking defaults to CPU
because sustained cross-encoder inference on MPS wedges the process.

Query embeddings are cached by text: the isolation gate re-evaluates the
same golden questions on every pass, so each distinct query is embedded once
per process instead of once per pass.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence

from ragloop.judges import RetrievedDoc

EMBED_MODEL = "BAAI/bge-m3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

#: Maximum token length for passage embedding. BEIR corpora are
#: passage-sized (well under this), so the model default of 8192 is
#: unnecessary compute.
DEFAULT_MAX_LENGTH = 1024

#: Query-embedding cache cap. Golden sets are bounded, but a runaway cache
#: should never grow without limit.
QUERY_CACHE_LIMIT = 4096


class ModelBackendError(RuntimeError):
    """Raised when a local model backend is missing, misconfigured, or fails."""


def _torch():
    """Import torch lazily; missing torch is a backend configuration problem."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on env install
        raise ModelBackendError(
            "torch is not installed; install the embed extra (`uv sync --extra embed`)"
        ) from exc
    return torch


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``auto`` to the best available torch device.

    Order: ``mps`` (Apple GPU), then ``cpu``. ``cuda`` is honored when
    requested and available. Raises :class:`ModelBackendError` for unknown
    device names or an unavailable explicit device.
    """
    if requested in ("mps", "cpu", "cuda"):
        _require_device(requested)
        return requested
    if requested != "auto":
        raise ModelBackendError(f"unknown device {requested!r}; expected auto, cpu, mps, or cuda")
    torch = _torch()
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _require_device(device: str) -> None:
    torch = _torch()
    if device == "mps" and not torch.backends.mps.is_available():
        raise ModelBackendError("device 'mps' requested but torch reports no MPS backend")
    if device == "cuda" and not torch.cuda.is_available():
        raise ModelBackendError("device 'cuda' requested but torch reports no CUDA device")


class M3Embedder:
    """BGE-M3 embeddings: dense vectors and sparse lexical weights.

    One ``encode`` call produces both vector kinds, which is what makes the
    sparse half of hybrid search usable with a client-side embedder. Dense
    vectors are plain floats for the Qdrant ``dense`` named vector; sparse
    vectors are token-id/weight pairs wrapped for the ``sparse`` named
    vector.

    ``dense(text)`` and ``sparse(text)`` share one cache keyed by text, so a
    hybrid search that asks for both gets a single encode per distinct query.
    """

    DENSE_DIM = 1024

    def __init__(
        self,
        model: str = EMBED_MODEL,
        device: str = "auto",
        batch_size: int = 16,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        if "bge-m3" not in model.lower():
            raise ModelBackendError(
                f"model {model!r} is not supported: M3Embedder requires the "
                "BGE-M3 checkpoint, the only one that yields dense and sparse "
                "vectors in one pass"
            )
        self.model_name = model
        self.device_request = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._threads = int(os.environ.get("RAGLOOP_TORCH_THREADS", "4"))
        self.device: str | None = None
        self._cache: dict[str, tuple[list[float], list[tuple[int, float]]]] = {}

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from FlagEmbedding import BGEM3FlagModel
        except ImportError as exc:  # pragma: no cover - depends on env install
            raise ModelBackendError(
                "FlagEmbedding is not installed; install the embed extra "
                "(`uv sync --extra embed`) to embed locally"
            ) from exc
        self.device = resolve_device(self.device_request)
        # Cap torch's thread pool so sustained corpus embedding leaves CPU
        # headroom for everything sharing the host with this process (a
        # containerized Qdrant's network path included). Lazy: torch is only
        # imported after the embed extra is confirmed present. 0 keeps
        # torch's default; RAGLOOP_TORCH_THREADS overrides.
        if self._threads:
            _torch().set_num_threads(self._threads)
        # fp16 is proven on CUDA only; MPS fp16 was not validated for this model.
        use_fp16 = self.device == "cuda"
        self._model = BGEM3FlagModel(
            self.model_name,
            devices=self.device,
            use_fp16=use_fp16,
            query_max_length=self.max_length,
            passage_max_length=self.max_length,
        )

    def encode_corpus(
        self, texts: Sequence[str]
    ) -> list[tuple[list[float], list[tuple[int, float]]]]:
        """Embed a batch of passages; returns (dense, sparse-token-weights) per text."""
        self._load()
        if not texts:
            return []
        assert self._model is not None
        output = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )
        dense_vecs = output["dense_vecs"]
        lexical = output["lexical_weights"]
        return [
            (_dense_list(dense_vecs[index]), _lexical_pairs(lexical[index]))
            for index in range(len(texts))
        ]

    def dense(self, text: str) -> list[float]:
        """Dense query vector for ``text`` (cached)."""
        return self._embed_one(text)[0]

    def sparse(self, text: str):
        """Qdrant sparse query vector for ``text`` (cached)."""
        from qdrant_client.models import SparseVector

        indices, values = sparse_vector_parts(self._embed_one(text)[1])
        return SparseVector(indices=indices, values=values)

    def _embed_one(self, text: str) -> tuple[list[float], list[tuple[int, float]]]:
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        if len(self._cache) >= QUERY_CACHE_LIMIT:
            self._cache.clear()
        result = self.encode_corpus([text])[0]
        self._cache[text] = result
        return result


class CrossEncoderReranker:
    """Cross-encoder reranker for the adapter's client-side rerank stage.

    Implements the adapter's ``RerankerFn`` contract: given a query and the
    candidate pool, return the pool reordered best-first with scores replaced
    by the cross-encoder's logit squashed through a sigmoid to [0, 1].

    Defaults to CPU on purpose: sustained cross-encoder inference on MPS
    wedges the process, while CPU stays stable (deployment finding).
    """

    def __init__(
        self,
        model: str = RERANKER_MODEL,
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        self.model_name = model
        self.device_request = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self.device: str | None = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - depends on env install
            raise ModelBackendError(
                "sentence-transformers is not installed; install the embed extra "
                "(`uv sync --extra embed`) to rerank with a cross-encoder"
            ) from exc
        self.device = resolve_device(self.device_request)
        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            trust_remote_code=True,
            max_length=self.max_length,
        )

    def __call__(self, query: str, docs: Sequence[RetrievedDoc]) -> list[RetrievedDoc]:
        if not docs:
            return []
        self._load()
        assert self._model is not None
        pairs = [(query, f"{doc.title} {doc.content}".strip()) for doc in docs]
        scores = self._model.predict(pairs, batch_size=self.batch_size)
        scored = sorted(
            ((doc, _sigmoid(float(score))) for doc, score in zip(docs, scores, strict=True)),
            key=lambda pair: pair[1],
            reverse=True,
        )
        return [
            RetrievedDoc(id=doc.id, title=doc.title, content=doc.content, score=score)
            for doc, score in scored
        ]


def build_rerankers(
    models: Sequence[str], device: str = "cpu", batch_size: int = 8
) -> dict[str, CrossEncoderReranker]:
    """Build the adapter's ``rerankers`` mapping (model name -> reranker)."""
    return {
        name: CrossEncoderReranker(name, device=device, batch_size=batch_size) for name in models
    }


def _dense_list(dense_vecs) -> list[float]:
    if hasattr(dense_vecs, "tolist"):
        return [float(value) for value in dense_vecs.tolist()]
    return [float(value) for value in dense_vecs]


def _lexical_pairs(lexical_weights) -> list[tuple[int, float]]:
    """Convert BGE-M3 lexical weights ({token id: weight}) to sorted pairs."""
    pairs = []
    for token, weight in dict(lexical_weights).items():
        value = float(weight)
        if value > 0.0:
            pairs.append((int(token), value))
    return sorted(pairs)


def sparse_vector_parts(pairs: Sequence[tuple[int, float]]) -> tuple[list[int], list[float]]:
    """Split (index, value) pairs into Qdrant SparseVector parts.

    An empty text yields no lexical weights; Qdrant rejects empty sparse
    vectors, so a single zero-valued placeholder keeps the point valid.
    """
    if not pairs:
        return [0], [0.0]
    return [index for index, _ in pairs], [value for _, value in pairs]


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, value))))
