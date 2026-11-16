"""Composite scoring and IR metrics for one golden question.

Ported from the reference implementation's scoring layer
(docs/tasks/0001-extraction-roadmap.md, items 2 and 6).

The composite scorer combines retrieval and relevance metrics with
configurable weights (defaulting to the reference weights: top-1 score at
0.5, position-weighted relevance at 0.3, keyword coverage at 0.2). Golden
entries may carry an optional ``qrels`` mapping of doc id to relevance grade;
recall@k and nDCG@k are computed from it and enter the composite under their
own configured weights (0.0 by default, so a set without ``qrels`` scores
exactly like the reference three-metric composite).

Scoring modes (:class:`ScoringWeights` ``mode``, config ``scoring.mode``):

- ``auto`` (default): a question carrying ``qrels`` is scored entirely from
  its judgments — per-document relevance is the grade lookup (the grade
  divided by the question's maximum grade), coverage reports precision@k
  (fraction of retrieved documents judged relevant), and the judge is
  bypassed. A question without ``qrels`` scores keyword-based, as below.
- ``keywords``: every question scores keyword-based via its judge;
  recall@k and nDCG@k are still computed when ``qrels`` is present.
- ``qrels``: every question scores judgment-based; a question without
  ``qrels`` contributes 0 relevance under every relevance weight.

Composite normalization: the weighted sum is divided by the total configured
weight. A question without ``qrels`` contributes 0 for the qrels metrics
under their full weight, so composites stay comparable across questions and
configurations. Configure qrels weights only when every question carries
``qrels`` (or set ``mode: qrels`` and accept that unjudged questions score
0 for relevance).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ragloop.golden_set import GoldenQuestion
from ragloop.judges import Judge, KeywordJudge, RetrievedDoc

WEIGHT_KEYS = ("top1", "weighted_relevance", "keyword_coverage", "recall_at_k", "ndcg_at_k")

SCORING_MODES = ("auto", "keywords", "qrels")

RELEVANT_GRADE_THRESHOLD = 1


class ScoringWeightsError(ValueError):
    """Raised when scoring weights are missing required keys or hold bad values."""


@dataclass(frozen=True)
class ScoringWeights:
    """Weights for the composite score. All weights are non-negative.

    The composite divides the weighted sum by ``total``, so weights are
    relative: ``ScoringWeights(0.5, 0.3, 0.2)`` and twice those values score
    identically. The defaults are the reference implementation's fixed
    weights. ``recall_at_k`` and ``ndcg_at_k`` default to 0.0 because they
    need ``qrels`` on every question. ``mode`` selects where relevance comes
    from (see the module docstring); it is not a weight and does not enter
    ``total``.
    """

    top1: float = 0.5
    weighted_relevance: float = 0.3
    keyword_coverage: float = 0.2
    recall_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    mode: str = "auto"

    def __post_init__(self) -> None:
        for key in WEIGHT_KEYS:
            value = getattr(self, key)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ScoringWeightsError(f"weight {key!r} must be a number, got {value!r}")
            if not math.isfinite(value) or value < 0:
                raise ScoringWeightsError(f"weight {key!r} must be a finite value >= 0")
        if self.mode not in SCORING_MODES:
            raise ScoringWeightsError(f"mode must be one of {SCORING_MODES}, got {self.mode!r}")
        if self.total <= 0:
            raise ScoringWeightsError("at least one scoring weight must be positive")

    @property
    def total(self) -> float:
        return sum(getattr(self, key) for key in WEIGHT_KEYS)

    @classmethod
    def from_config(cls, data: Mapping[str, Any] | None = None) -> ScoringWeights:
        """Build weights from a config mapping, defaulting omitted keys."""
        data = dict(data or {})
        unknown = sorted(set(data) - set(WEIGHT_KEYS) - {"mode"})
        if unknown:
            raise ScoringWeightsError(f"unknown scoring weight keys: {', '.join(unknown)}")
        defaults = cls()
        values = {key: data.get(key, getattr(defaults, key)) for key in WEIGHT_KEYS}
        return cls(**values, mode=data.get("mode", defaults.mode))

    def as_dict(self) -> dict[str, float]:
        return {key: getattr(self, key) for key in WEIGHT_KEYS}


def top1_score(results: Sequence[RetrievedDoc]) -> float:
    """Retrieval score of the first result, clamped to [0, 1]. 0.0 when empty."""
    if not results:
        return 0.0
    return min(1.0, max(0.0, float(results[0].score)))


def position_weighted_relevance(relevances: Sequence[float]) -> float:
    """Relevance weighted by reciprocal rank over the top k results.

    Position i (1-indexed) gets weight ``1 / i``; the weighted mean is
    normalized by the sum of the weights, so the value stays in [0, 1].
    """
    if not relevances:
        return 0.0
    weighted = sum(rel / (index + 1) for index, rel in enumerate(relevances))
    total_weight = sum(1 / (index + 1) for index in range(len(relevances)))
    return weighted / total_weight


def keyword_coverage(question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> float:
    """Fraction of expected keywords present in the retrieved text.

    Delegates to :class:`ragloop.judges.KeywordJudge` so scoring and judging
    share one keyword-matching rule.
    """
    return KeywordJudge().score(question, results).value


def qrels_relevance(qrels: Mapping[str, int], results: Sequence[RetrievedDoc]) -> tuple[float, ...]:
    """Per-document relevance from a qrels grade lookup, in result order.

    A document's grade is normalized by the question's maximum positive grade
    so the value stays in [0, 1]; documents graded below
    ``RELEVANT_GRADE_THRESHOLD`` or absent from ``qrels`` score 0.0.
    """
    max_grade = max(
        (grade for grade in qrels.values() if grade >= RELEVANT_GRADE_THRESHOLD), default=0
    )
    if max_grade <= 0:
        return tuple(0.0 for _ in results)
    return tuple(
        (
            qrels.get(str(doc.id), 0) / max_grade
            if qrels.get(str(doc.id), 0) >= RELEVANT_GRADE_THRESHOLD
            else 0.0
        )
        for doc in results
    )


def qrels_precision(qrels: Mapping[str, int], results: Sequence[RetrievedDoc]) -> float:
    """Fraction of retrieved documents judged relevant (precision@k).

    This is what the ``keyword_coverage`` metric reports in qrels scoring
    mode: both measure whether what was retrieved is useful, from judgments
    instead of keyword presence.
    """
    if not results:
        return 0.0
    relevant_retrieved = sum(
        1 for doc in results if qrels.get(str(doc.id), 0) >= RELEVANT_GRADE_THRESHOLD
    )
    return relevant_retrieved / len(results)


def recall_at_k(
    qrels: Mapping[str, int],
    results: Sequence[RetrievedDoc],
    k: int | None = None,
    relevant_threshold: int = RELEVANT_GRADE_THRESHOLD,
) -> float | None:
    """Fraction of relevant documents retrieved in the top k, from qrels.

    A document is relevant when its grade is at least
    ``relevant_threshold``. Returns ``None`` when no document in ``qrels`` is
    relevant, since the fraction is undefined for an empty denominator.
    """
    if k is None:
        k = len(results)
    relevant_ids = {doc_id for doc_id, grade in qrels.items() if grade >= relevant_threshold}
    if not relevant_ids:
        return None
    retrieved = {str(doc.id) for doc in results[:k]}
    hits = sum(1 for doc_id in retrieved if doc_id in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(
    qrels: Mapping[str, int],
    results: Sequence[RetrievedDoc],
    k: int | None = None,
) -> float | None:
    """Normalized discounted cumulative gain at k, from qrels grades.

    Uses the standard formulation with exponential gain ``(2**grade - 1)`` and
    logarithmic discount ``log2(position + 1)``. The ideal DCG ranks every
    graded document by grade, best first. Returns ``None`` when no grade in
    ``qrels`` is positive, since the normalizer would be zero.
    """
    if k is None:
        k = len(results)
    gains = [2.0 ** float(qrels.get(str(doc.id), 0)) - 1.0 for doc in results[:k]]
    dcg = sum(gain / math.log2(position + 1) for position, gain in enumerate(gains, start=1))
    ideal_grades = sorted((float(grade) for grade in qrels.values()), reverse=True)[:k]
    idcg = sum(
        (2.0**grade - 1.0) / math.log2(position + 1)
        for position, grade in enumerate(ideal_grades, start=1)
    )
    if idcg <= 0:
        return None
    return dcg / idcg


def composite_score(
    *,
    top1: float,
    weighted_relevance: float,
    keyword_coverage: float,
    recall: float | None = None,
    ndcg: float | None = None,
    weights: ScoringWeights | None = None,
) -> float:
    """Weighted sum of the metrics, normalized by the total configured weight.

    ``recall`` and ``ndcg`` of ``None`` (question without usable ``qrels``)
    contribute 0 under their full weight; see the module docstring.
    """
    weights = weights if weights is not None else ScoringWeights()
    score = weights.top1 * top1
    score += weights.weighted_relevance * weighted_relevance
    score += weights.keyword_coverage * keyword_coverage
    score += weights.recall_at_k * (recall if recall is not None else 0.0)
    score += weights.ndcg_at_k * (ndcg if ndcg is not None else 0.0)
    return score / weights.total


@dataclass(frozen=True)
class QuestionScore:
    """Every metric computed for one golden question, plus the composite."""

    top1: float
    weighted_relevance: float
    keyword_coverage: float
    recall_at_k: float | None
    ndcg_at_k: float | None
    composite: float
    per_doc_relevance: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "top1": self.top1,
            "weighted_relevance": self.weighted_relevance,
            "keyword_coverage": self.keyword_coverage,
            "recall_at_k": self.recall_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "composite": self.composite,
            "per_doc_relevance": list(self.per_doc_relevance),
        }


def uses_qrels_scoring(question: GoldenQuestion, weights: ScoringWeights) -> bool:
    """Whether ``question`` scores from its judgments under ``weights.mode``.

    ``qrels`` forces judgment scoring for every question (unjudged questions
    score 0 relevance); ``auto`` applies it only to questions carrying
    ``qrels``; ``keywords`` never does.
    """
    if weights.mode == "qrels":
        return True
    if not question.qrels:
        return False
    return weights.mode == "auto"


def evaluate_question(
    question: GoldenQuestion,
    results: Sequence[RetrievedDoc],
    judge: Judge,
    weights: ScoringWeights | None = None,
) -> QuestionScore:
    """Score one question's retrieved results with every configured metric.

    Position-weighted relevance needs per-document relevance. In keyword
    scoring mode the judge is called once per retrieved document (the keyword
    judge is local and free; service-backed judges pay one call per
    document). In qrels scoring mode the judge is bypassed: relevance comes
    from the grade lookup and ``keyword_coverage`` reports precision@k
    against the qrels (see the module docstring).
    """
    weights = weights if weights is not None else ScoringWeights()
    qrels = question.qrels or {}
    if uses_qrels_scoring(question, weights):
        per_doc = qrels_relevance(qrels, results)
        coverage = qrels_precision(qrels, results)
    else:
        per_doc = tuple(judge.score(question, [doc]).value for doc in results)
        coverage = keyword_coverage(question, results)
    relevance = position_weighted_relevance(per_doc)
    recall = recall_at_k(qrels, results) if qrels else None
    ndcg = ndcg_at_k(qrels, results) if qrels else None
    composite = composite_score(
        top1=top1_score(results),
        weighted_relevance=relevance,
        keyword_coverage=coverage,
        recall=recall,
        ndcg=ndcg,
        weights=weights,
    )
    return QuestionScore(
        top1=top1_score(results),
        weighted_relevance=relevance,
        keyword_coverage=coverage,
        recall_at_k=recall,
        ndcg_at_k=ndcg,
        composite=composite,
        per_doc_relevance=per_doc,
    )
