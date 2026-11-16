"""Experiment loop with the isolation gate.

The loop proposes one parameter change at a time, scores the baseline and the
candidate on the golden set, then re-tests both in isolated A/B passes. A
change is kept only when the candidate wins every pass by at least the
configured margin. Every outcome, kept or rejected, is appended to the
ledger.

Isolation modes:

- ``alternating_orders`` (default): pass 1 evaluates baseline then candidate;
  pass 2 evaluates candidate then baseline. Alternating the order exposes
  changes whose first-pass win was an artifact of run order or index warming.
- ``seeded_split``: the question set is partitioned into ``splits`` seeded
  parts; the candidate must win on every part.

The eval callable is injected by the caller: build one from a search adapter
and a judge with :func:`ragloop.eval.build_eval_fn` (live Qdrant adapter or
canned dry-run adapter). Pass ``eval_summary_fn``
(see :func:`ragloop.eval.eval_summary_fn`) to carry per-query metrics,
latency percentiles, and breakdowns into the ledger record's
``eval_summary`` field.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from ragloop.config import IsolationConfig, RagloopConfig
from ragloop.golden_set import GoldenQuestion
from ragloop.ledger import LEDGER_SCHEMA_VERSION, Ledger

EvalFn = Callable[[Mapping[str, Any], Sequence[GoldenQuestion]], float]
EvalSummaryFn = Callable[[Mapping[str, Any], Mapping[str, Any]], Mapping[str, Any] | None]


class RunnerError(RuntimeError):
    """Raised when the runner is asked to execute an impossible configuration."""


@dataclass(frozen=True)
class Proposal:
    """A single parameter change under consideration."""

    parameter: str
    value: Any


@dataclass(frozen=True)
class IsolationEvidence:
    """Score pairs from the isolation passes plus the resulting decision.

    Each pass records ``baseline`` and ``candidate`` scores (plus the pass
    order or split index). ``kept`` is true only when the candidate wins
    every pass by at least ``margin``.
    """

    mode: str
    margin: float
    seed: int
    passes: tuple[dict[str, Any], ...]

    @property
    def kept(self) -> bool:
        return bool(self.passes) and all(
            p["candidate"] - p["baseline"] >= self.margin for p in self.passes
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "margin": self.margin,
            "seed": self.seed,
            "passes": list(self.passes),
            "kept": self.kept,
        }


def seeded_split(
    questions: Sequence[GoldenQuestion], seed: int, parts: int
) -> tuple[tuple[GoldenQuestion, ...], ...]:
    """Partition questions into ``parts`` groups using a seeded shuffle.

    Assignment is round-robin so each part mixes categories and difficulties
    instead of taking contiguous blocks.
    """
    if parts < 2:
        raise RunnerError(f"seeded_split needs at least 2 parts, got {parts}")
    items = list(questions)
    random.Random(seed).shuffle(items)
    return tuple(
        tuple(items[i] for i in range(offset, len(items), parts)) for offset in range(parts)
    )


def run_isolation_gate(
    baseline_config: Mapping[str, Any],
    candidate_config: Mapping[str, Any],
    isolation: IsolationConfig,
    eval_config: EvalFn,
    questions: Sequence[GoldenQuestion],
) -> IsolationEvidence:
    """Re-score baseline and candidate in isolated passes and decide.

    Alternates evaluation order (or evaluates per seeded split) so a single
    favorable measurement cannot justify a change. Calls ``eval_config`` once
    per config per pass; each call re-runs the golden-set evaluation.
    """
    if isolation.mode == "alternating_orders":
        first_baseline = eval_config(baseline_config, questions)
        first_candidate = eval_config(candidate_config, questions)
        second_candidate = eval_config(candidate_config, questions)
        second_baseline = eval_config(baseline_config, questions)
        passes = (
            {
                "order": "baseline_first",
                "baseline": first_baseline,
                "candidate": first_candidate,
            },
            {
                "order": "candidate_first",
                "baseline": second_baseline,
                "candidate": second_candidate,
            },
        )
    elif isolation.mode == "seeded_split":
        splits = seeded_split(questions, isolation.seed, isolation.splits)
        passes = tuple(
            {
                "split": index,
                "baseline": eval_config(baseline_config, split),
                "candidate": eval_config(candidate_config, split),
            }
            for index, split in enumerate(splits)
        )
    else:
        raise RunnerError(
            f"unknown isolation mode {isolation.mode!r}; "
            f"expected 'alternating_orders' or 'seeded_split'"
        )
    return IsolationEvidence(
        mode=isolation.mode, margin=isolation.margin, seed=isolation.seed, passes=passes
    )


def iter_proposals(config: RagloopConfig, current: Mapping[str, Any]) -> Iterator[Proposal]:
    """Every parameter change not already active, in config order.

    TODO(port): replace exhaustive enumeration with a smarter proposal policy
    once the loop runs against real evals.
    """
    for spec in config.parameters:
        for value in spec.candidates():
            if current.get(spec.name) != value:
                yield Proposal(parameter=spec.name, value=value)


def build_record(
    experiment_id: int,
    proposal: Proposal,
    baseline_config: Mapping[str, Any],
    evidence: IsolationEvidence,
    notes: str = "",
    eval_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one ledger record for a completed experiment.

    ``eval_summary``, when given, carries the candidate evaluation's
    per-query metrics, latency percentiles, and breakdowns so the record is
    diagnostic without re-running the eval.
    """
    kept = evidence.kept
    first_pass = evidence.passes[0] if evidence.passes else {}
    record: dict[str, Any] = {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "timestamp": datetime.now(UTC).isoformat(),
        "parameter": proposal.parameter,
        "old_value": baseline_config.get(proposal.parameter),
        "new_value": proposal.value,
        "baseline_score": first_pass.get("baseline"),
        "candidate_score": first_pass.get("candidate"),
        "verdict": "kept" if kept else "rejected",
        "reason": ("won_all_isolation_passes" if kept else "lost_at_least_one_isolation_pass"),
        "isolation": evidence.to_dict(),
        "notes": notes,
    }
    if eval_summary is not None:
        record["eval_summary"] = dict(eval_summary)
    return record


class Runner:
    """Drives propose, evaluate, isolate, and record for one config."""

    def __init__(
        self,
        config: RagloopConfig,
        eval_config: EvalFn,
        questions: Sequence[GoldenQuestion],
        ledger: Ledger,
        eval_summary_fn: EvalSummaryFn | None = None,
    ) -> None:
        self.config = config
        self.eval_config = eval_config
        self.questions = questions
        self.ledger = ledger
        self.eval_summary_fn = eval_summary_fn

    def run_experiment(
        self, experiment_id: int, proposal: Proposal, baseline_config: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Evaluate one proposal through the isolation gate and append the record."""
        candidate_config = {**baseline_config, proposal.parameter: proposal.value}
        evidence = run_isolation_gate(
            baseline_config,
            candidate_config,
            self.config.isolation,
            self.eval_config,
            self.questions,
        )
        eval_summary = (
            self.eval_summary_fn(baseline_config, candidate_config)
            if self.eval_summary_fn is not None
            else None
        )
        record = build_record(
            experiment_id, proposal, baseline_config, evidence, eval_summary=eval_summary
        )
        self.ledger.append(record)
        return record

    def run(self) -> dict[str, Any]:
        """Run the loop until proposals or max_experiments run out.

        Kept changes chain into the current config, which is what the
        isolation gate exists to police: each keep is verified against the
        chained baseline before it sticks.

        TODO(port): add early rejection on a clearly losing first pass, budget
        controls, and a richer summary once eval execution is real.
        """
        current = self.config.baseline_config()
        kept_count = 0
        experiment_id = 0
        for proposal in iter_proposals(self.config, current):
            if experiment_id >= self.config.max_experiments:
                break
            experiment_id += 1
            record = self.run_experiment(experiment_id, proposal, current)
            if record["verdict"] == "kept":
                current = {**current, proposal.parameter: proposal.value}
                kept_count += 1
        return {
            "experiments": experiment_id,
            "kept": kept_count,
            "final_config": current,
            "ledger": str(self.ledger.path),
        }
