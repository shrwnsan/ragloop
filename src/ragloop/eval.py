"""Golden-set evaluation: per-query metrics, latency, and breakdowns.

Ported from the reference implementation's eval loop
(docs/tasks/0001-extraction-roadmap.md, items 1 and 3).

:class:`GoldenSetEvaluator` is the eval callable the runner consumes: called
with a retrieval config and the golden questions, it searches once per
question through an injected search adapter, scores every result set with
:func:`ragloop.scoring.evaluate_question`, and returns the mean composite as
a float. It keeps the full report (per-question metrics, latency mean,
median, and p95, per-category and per-difficulty breakdowns) so ledger
records stay diagnostic.

Dry-run support: :class:`CannedSearchAdapter` serves canned results keyed by
query text, truncated to the configured ``top_k``, so the whole gate loop is
exercisable without Qdrant.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from ragloop.golden_set import GoldenQuestion
from ragloop.judges import Judge, RetrievedDoc
from ragloop.scoring import QuestionScore, ScoringWeights, evaluate_question


class SearchAdapter(Protocol):
    """Anything that can execute one retrieval for a config and query text.

    Implemented by :class:`ragloop.qdrant_adapter.QdrantSearchAdapter` in
    production and by :class:`CannedSearchAdapter` in dry runs.
    """

    def search(self, config: Mapping[str, Any], query: str) -> Sequence[RetrievedDoc]: ...


def config_key(config: Mapping[str, Any]) -> str:
    """Canonical string key for a retrieval config mapping."""
    return json.dumps(config, sort_keys=True, default=str)


def percentile(values: Sequence[float], pct: float) -> float:
    """Linearly interpolated percentile (numpy-compatible convention)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[lower]
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


@dataclass(frozen=True)
class LatencyStats:
    """Retrieval latency over one eval pass, in milliseconds."""

    mean_ms: float
    median_ms: float
    p95_ms: float

    @classmethod
    def from_ms(cls, latencies: Sequence[float]) -> LatencyStats:
        return cls(
            mean_ms=_mean(list(latencies)),
            median_ms=percentile(list(latencies), 50.0),
            p95_ms=percentile(list(latencies), 95.0),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
        }


@dataclass(frozen=True)
class QueryOutcome:
    """Per-question metrics and retrieval latency for one eval pass."""

    question_id: str
    category: str
    difficulty: str
    latency_ms: float
    score: QuestionScore

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "question_id": self.question_id,
            "category": self.category,
            "difficulty": self.difficulty,
            "latency_ms": self.latency_ms,
        }
        payload.update(self.score.to_dict())
        return payload


def _breakdown(outcomes: Sequence[QueryOutcome], attribute: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for outcome in outcomes:
        grouped[str(getattr(outcome, attribute))].append(outcome.score.composite)
    return {key: _mean(values) for key, values in sorted(grouped.items())}


@dataclass(frozen=True)
class EvalReport:
    """Everything one eval pass measured, ready for a ledger record."""

    composite: float
    queries: tuple[QueryOutcome, ...]
    latency: LatencyStats
    by_category: dict[str, float] = field(default_factory=dict)
    by_difficulty: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "composite": self.composite,
            "latency": self.latency.to_dict(),
            "by_category": dict(self.by_category),
            "by_difficulty": dict(self.by_difficulty),
            "queries": [outcome.to_dict() for outcome in self.queries],
        }


class GoldenSetEvaluator:
    """Evaluate a retrieval config against the golden set.

    Instances are callable with the ``(config, questions) -> float`` signature
    the runner's :data:`ragloop.runner.EvalFn` expects. Each call searches
    once per question through ``search``, times the retrieval, scores with
    ``judge`` and ``weights``, and records the resulting
    :class:`EvalReport` under the config's canonical key
    (see :func:`eval_summary_fn` and :meth:`report_for`).

    Latency covers the search call only, not judging. Pass ``clock`` in
    tests to make latencies deterministic.
    """

    def __init__(
        self,
        search: SearchAdapter,
        judge: Judge,
        weights: ScoringWeights | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.search = search
        self.judge = judge
        self.weights = weights if weights is not None else ScoringWeights()
        self._clock = clock
        self._reports: dict[str, EvalReport] = {}
        self._last_report: EvalReport | None = None

    def evaluate(
        self, config: Mapping[str, Any], questions: Sequence[GoldenQuestion]
    ) -> EvalReport:
        """Run the full golden set once and return the detailed report."""
        outcomes: list[QueryOutcome] = []
        for question in questions:
            started = self._clock()
            results = self.search.search(config, question.query)
            latency_ms = (self._clock() - started) * 1000.0
            score = evaluate_question(question, results, self.judge, self.weights)
            outcomes.append(
                QueryOutcome(
                    question_id=question.id,
                    category=question.category,
                    difficulty=question.difficulty,
                    latency_ms=latency_ms,
                    score=score,
                )
            )
        report = EvalReport(
            composite=_mean([outcome.score.composite for outcome in outcomes]),
            queries=tuple(outcomes),
            latency=LatencyStats.from_ms([outcome.latency_ms for outcome in outcomes]),
            by_category=_breakdown(outcomes, "category"),
            by_difficulty=_breakdown(outcomes, "difficulty"),
        )
        self._reports[config_key(config)] = report
        self._last_report = report
        return report

    def __call__(self, config: Mapping[str, Any], questions: Sequence[GoldenQuestion]) -> float:
        """The runner-facing eval callable: the pass's mean composite."""
        return self.evaluate(config, questions).composite

    @property
    def last_report(self) -> EvalReport | None:
        return self._last_report

    def report_for(self, config: Mapping[str, Any]) -> EvalReport | None:
        """The most recent report recorded for ``config``, if it was evaluated."""
        return self._reports.get(config_key(config))


def eval_summary_fn(
    evaluator: GoldenSetEvaluator,
) -> Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any] | None]:
    """Build the runner's ``eval_summary_fn`` hook from an evaluator.

    The returned callable maps (baseline config, candidate config) to the
    candidate's most recent :class:`EvalReport` dict, which the runner stores
    under ``eval_summary`` in the ledger record. In ``seeded_split`` mode the
    most recent candidate report covers the last split only.
    """

    def summarize(
        baseline_config: Mapping[str, Any], candidate_config: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        report = evaluator.report_for(candidate_config)
        return report.to_dict() if report is not None else None

    return summarize


def build_eval_fn(
    search: SearchAdapter,
    judge: Judge,
    weights: ScoringWeights | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> GoldenSetEvaluator:
    """Build the real eval function the runner and isolation gate consume.

    The search adapter is injected: :class:`ragloop.qdrant_adapter.QdrantSearchAdapter`
    for live runs against a collection, :class:`CannedSearchAdapter` for dry
    runs.
    """
    return GoldenSetEvaluator(search=search, judge=judge, weights=weights, clock=clock)


class CannedSearchAdapter:
    """In-memory search adapter backed by canned results, for dry runs.

    Results are keyed by query text and truncated to the config's ``top_k``
    (all results when ``top_k`` is absent), so changing ``top_k`` changes the
    scores the gate sees. Other retrieval parameters have no effect here; the
    adapter exists to exercise the loop, not to model Qdrant.
    """

    def __init__(self, results_by_query: Mapping[str, Sequence[RetrievedDoc]]) -> None:
        self._results_by_query = {query: tuple(docs) for query, docs in results_by_query.items()}

    def search(self, config: Mapping[str, Any], query: str) -> list[RetrievedDoc]:
        docs = list(self._results_by_query.get(query, ()))
        top_k = config.get("top_k")
        if top_k is not None:
            docs = docs[: max(0, int(top_k))]
        return docs


def canned_adapter_from_questions(
    questions: Iterable[GoldenQuestion], depth: int = 5
) -> CannedSearchAdapter:
    """Derive a deterministic canned adapter from the golden questions.

    Question ``q`` with keywords ``[k1, k2, ...]`` gets ``depth`` documents;
    document ``j`` (0-indexed) contains the keyword prefix ``k1..k(j+1)`` with
    a descending retrieval score. Truncating to ``top_k`` therefore trades
    keyword coverage against result depth, which gives the gate real signal
    on ``top_k`` changes without any corpus.
    """
    results_by_query: dict[str, list[RetrievedDoc]] = {}
    for question in questions:
        docs = []
        for index in range(depth):
            docs.append(
                RetrievedDoc(
                    id=f"{question.id}-doc-{index + 1}",
                    title=f"{question.id} result {index + 1}",
                    content=" ".join(question.keywords[: index + 1]),
                    score=0.9 - 0.05 * index,
                )
            )
        results_by_query[question.query] = docs
    return CannedSearchAdapter(results_by_query)
