"""Configuration schema for a ragloop run.

A config file describes four things: the Qdrant collection to search, the
search space to explore, the golden question set to score against, and the
judge backend that scores retrieval quality. Load a file with
:func:`load_config`, or generate the starter template with
:func:`config_template` (that template is also what ``ragloop init`` writes).

The first candidate value of each parameter is the baseline the loop starts
from. Parameters listed under ``fixed`` are pinned for the whole run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ragloop.scoring import ScoringWeights, ScoringWeightsError

JUDGE_BACKENDS = ("keyword", "decision_model", "llm_fallback")
ISOLATION_MODES = ("alternating_orders", "seeded_split")


class ConfigError(ValueError):
    """Raised when a config file is missing required keys or holds bad values."""


@dataclass(frozen=True)
class RangeSpec:
    """A numeric sweep from min to max in step increments, inclusive of min."""

    min: float
    max: float
    step: float

    def candidates(self) -> tuple[float, ...]:
        if self.max < self.min:
            raise ConfigError(f"range max {self.max} is below min {self.min}")
        if self.step <= 0:
            raise ConfigError(f"range step must be positive, got {self.step}")
        count = int(round((self.max - self.min) / self.step))
        values = tuple(round(self.min + i * self.step, 10) for i in range(count + 1))
        if values and values[-1] > self.max:
            # Drop a trailing value produced by float drift.
            values = values[:-1]
        return values


@dataclass(frozen=True)
class ParameterSpec:
    """One tunable retrieval parameter.

    ``values`` lists discrete candidates. ``range`` describes a numeric sweep.
    Exactly one of the two must be set.
    """

    name: str
    values: tuple[Any, ...] = ()
    range: RangeSpec | None = None

    def candidates(self) -> tuple[Any, ...]:
        if self.values and self.range is not None:
            raise ConfigError(f"parameter {self.name!r} sets both values and range")
        if self.values:
            return self.values
        if self.range is not None:
            return self.range.candidates()
        raise ConfigError(f"parameter {self.name!r} needs values or a range")


@dataclass(frozen=True)
class JudgeConfig:
    """Which judge backend scores retrieval quality, plus its options."""

    backend: str = "keyword"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IsolationConfig:
    """Settings for the A/B re-test that guards every kept change.

    ``mode`` is ``alternating_orders`` (baseline and candidate re-run in the
    opposite order) or ``seeded_split`` (the question set is partitioned into
    ``splits`` seeded parts and the candidate must win every part).
    ``margin`` is the minimum per-pass win required to keep a change.
    """

    mode: str = "alternating_orders"
    margin: float = 0.0
    seed: int = 0
    splits: int = 2


@dataclass(frozen=True)
class RagloopConfig:
    """A full run configuration."""

    collection: str
    golden_set: str
    parameters: tuple[ParameterSpec, ...] = ()
    fixed: dict[str, Any] = field(default_factory=dict)
    qdrant_url: str = "http://localhost:6333"
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    isolation: IsolationConfig = field(default_factory=IsolationConfig)
    scoring: ScoringWeights = field(default_factory=ScoringWeights)
    max_experiments: int = 10

    def baseline_config(self) -> dict[str, Any]:
        """Baseline retrieval config: fixed values plus each parameter's first candidate."""
        baseline = dict(self.fixed)
        for spec in self.parameters:
            baseline[spec.name] = spec.candidates()[0]
        return baseline


def load_config(path: str | Path) -> RagloopConfig:
    """Parse and validate a ragloop YAML config file."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"config file not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError("config must be a YAML mapping at the top level")
    return config_from_dict(data)


def config_from_dict(data: dict[str, Any]) -> RagloopConfig:
    """Build a RagloopConfig from parsed YAML data, validating every section."""
    collection = data.get("collection")
    if not isinstance(collection, str) or not collection.strip():
        raise ConfigError("config needs a non-empty 'collection' name")
    golden_set = data.get("golden_set")
    if not isinstance(golden_set, str) or not golden_set.strip():
        raise ConfigError("config needs a 'golden_set' path")

    search_space = data.get("search_space") or {}
    if not isinstance(search_space, dict):
        raise ConfigError("'search_space' must be a mapping")
    raw_parameters = search_space.get("parameters") or {}
    if not isinstance(raw_parameters, dict):
        raise ConfigError("'search_space.parameters' must be a mapping")
    if not raw_parameters:
        raise ConfigError("'search_space.parameters' needs at least one parameter")
    parameters = tuple(_parse_parameter(name, body) for name, body in raw_parameters.items())

    fixed = search_space.get("fixed") or {}
    if not isinstance(fixed, dict):
        raise ConfigError("'search_space.fixed' must be a mapping")
    overlap = sorted(set(fixed) & {spec.name for spec in parameters})
    if overlap:
        raise ConfigError(
            f"parameters listed under both 'parameters' and 'fixed': {', '.join(overlap)}"
        )

    judge_raw = data.get("judge") or {}
    if not isinstance(judge_raw, dict):
        raise ConfigError("'judge' must be a mapping")
    judge = JudgeConfig(
        backend=str(judge_raw.get("backend", "keyword")),
        options=dict(judge_raw.get("options") or {}),
    )
    if judge.backend not in JUDGE_BACKENDS:
        raise ConfigError(f"judge backend must be one of {JUDGE_BACKENDS}, got {judge.backend!r}")

    isolation_raw = data.get("isolation") or {}
    if not isinstance(isolation_raw, dict):
        raise ConfigError("'isolation' must be a mapping")
    isolation = IsolationConfig(
        mode=str(isolation_raw.get("mode", "alternating_orders")),
        margin=float(isolation_raw.get("margin", 0.0)),
        seed=int(isolation_raw.get("seed", 0)),
        splits=int(isolation_raw.get("splits", 2)),
    )
    if isolation.mode not in ISOLATION_MODES:
        raise ConfigError(
            f"isolation mode must be one of {ISOLATION_MODES}, got {isolation.mode!r}"
        )
    if isolation.margin < 0:
        raise ConfigError(f"isolation margin must be >= 0, got {isolation.margin}")
    if isolation.splits < 2:
        raise ConfigError(f"isolation splits must be at least 2, got {isolation.splits}")

    scoring_raw = data.get("scoring") or {}
    if not isinstance(scoring_raw, dict):
        raise ConfigError("'scoring' must be a mapping")
    try:
        scoring = ScoringWeights.from_config(scoring_raw.get("weights"))
    except ScoringWeightsError as exc:
        raise ConfigError(f"invalid 'scoring.weights': {exc}") from exc

    max_experiments = int(data.get("max_experiments", 10))
    if max_experiments < 1:
        raise ConfigError(f"max_experiments must be >= 1, got {max_experiments}")

    return RagloopConfig(
        collection=collection,
        golden_set=golden_set,
        parameters=parameters,
        fixed=dict(fixed),
        qdrant_url=str(data.get("qdrant_url", "http://localhost:6333")),
        judge=judge,
        isolation=isolation,
        scoring=scoring,
        max_experiments=max_experiments,
    )


def _parse_parameter(name: str, body: Any) -> ParameterSpec:
    if not isinstance(body, dict):
        raise ConfigError(f"parameter {name!r} must be a mapping with 'values' or 'range'")
    if "values" in body and "range" in body:
        raise ConfigError(f"parameter {name!r} sets both 'values' and 'range'")
    if "values" in body:
        values = body["values"]
        if not isinstance(values, list) or not values:
            raise ConfigError(f"parameter {name!r} needs a non-empty 'values' list")
        return ParameterSpec(name=name, values=tuple(values))
    if "range" in body:
        range_body = body["range"]
        if not isinstance(range_body, dict) or not {"min", "max", "step"} <= set(range_body):
            raise ConfigError(f"parameter {name!r} needs 'range' with min, max, and step")
        return ParameterSpec(
            name=name,
            range=RangeSpec(
                min=float(range_body["min"]),
                max=float(range_body["max"]),
                step=float(range_body["step"]),
            ),
        )
    raise ConfigError(f"parameter {name!r} needs 'values' or 'range'")


CONFIG_TEMPLATE = """\
# ragloop configuration. The first value of each parameter is the baseline.
collection: my-docs
qdrant_url: http://localhost:6333
golden_set: golden_set.yaml

search_space:
  parameters:
    top_k:
      values: [3, 5, 7, 10]
    rerank:
      values: [true, false]
    rerank_candidates:
      values: [10, 20, 40]
    dense_weight:
      range: {min: 0.5, max: 0.8, step: 0.1}
  fixed:
    reranker_model: BAAI/bge-reranker-v2-m3

judge:
  backend: keyword

isolation:
  mode: alternating_orders
  margin: 0.0
  seed: 7

# Composite score weights. Defaults match the reference: 0.5 top-1,
# 0.3 weighted relevance, 0.2 keyword coverage. recall_at_k and ndcg_at_k
# need a qrels mapping on every golden question; they stay at 0.0 here.
scoring:
  weights:
    top1: 0.5
    weighted_relevance: 0.3
    keyword_coverage: 0.2
    recall_at_k: 0.0
    ndcg_at_k: 0.0

max_experiments: 20
"""


def config_template() -> str:
    """Starter YAML config written by ``ragloop init``."""
    return CONFIG_TEMPLATE
