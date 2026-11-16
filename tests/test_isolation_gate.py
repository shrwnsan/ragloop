"""Tests for the isolation gate: the core trust feature of ragloop.

The key scenario: a fake experiment history where a greedy single-pass gate
would wrongly keep a change, while the isolation gate correctly rejects it.
"""

from __future__ import annotations

import pytest

from ragloop.config import IsolationConfig, ParameterSpec, RagloopConfig
from ragloop.golden_set import GoldenQuestion
from ragloop.ledger import Ledger
from ragloop.runner import (
    Proposal,
    Runner,
    RunnerError,
    build_record,
    iter_proposals,
    run_isolation_gate,
    seeded_split,
)


def _questions(count: int) -> list[GoldenQuestion]:
    return [
        GoldenQuestion(id=f"q-{i:03d}", query=f"query {i}", keywords=("alpha", "beta"))
        for i in range(count)
    ]


def test_rejects_candidate_that_wins_only_the_first_pass():
    candidate_scores = iter([0.65, 0.58])

    def eval_config(config, questions):
        if config["variant"] == "baseline":
            return 0.60
        return next(candidate_scores)

    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders"),
        eval_config,
        _questions(2),
    )

    # A greedy gate scores pass 1 only and would keep this change.
    assert evidence.passes[0]["candidate"] > evidence.passes[0]["baseline"]
    # The isolation gate sees pass 2 reverse the result and rejects it.
    assert not evidence.kept
    assert [p["baseline"] for p in evidence.passes] == [0.60, 0.60]
    assert [p["candidate"] for p in evidence.passes] == [0.65, 0.58]


def test_keeps_candidate_that_wins_both_passes():
    def eval_config(config, questions):
        return 0.66 if config["variant"] == "candidate" else 0.60

    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders"),
        eval_config,
        _questions(2),
    )
    assert evidence.kept
    assert evidence.to_dict()["kept"] is True


def test_margin_applies_per_pass():
    def eval_config(config, questions):
        return 0.65 if config["variant"] == "candidate" else 0.60

    # Wins both passes by 0.05; the margin demands 0.06 per pass.
    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders", margin=0.06),
        eval_config,
        _questions(2),
    )
    assert not evidence.kept


def test_alternating_orders_flips_evaluation_order():
    calls = []

    def eval_config(config, questions):
        calls.append(config["variant"])
        return 0.5

    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders"),
        eval_config,
        _questions(1),
    )
    assert calls == ["baseline", "candidate", "candidate", "baseline"]
    assert [p["order"] for p in evidence.passes] == ["baseline_first", "candidate_first"]


def test_seeded_split_requires_wins_on_every_split():
    questions = _questions(6)
    splits = seeded_split(questions, seed=7, parts=2)
    assert len(splits) == 2
    assert all(len(split) == 3 for split in splits)
    ids_first = {q.id for q in splits[0]}
    ids_second = {q.id for q in splits[1]}
    assert not ids_first & ids_second
    assert ids_first | ids_second == {q.id for q in questions}

    def eval_config(config, qs):
        # The candidate wins exactly the split containing q-000, loses the other.
        if config["variant"] == "baseline":
            return 0.50
        return 0.55 if any(q.id == "q-000" for q in qs) else 0.45

    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="seeded_split", seed=7, splits=2),
        eval_config,
        questions,
    )
    assert [p["split"] for p in evidence.passes] == [0, 1]
    assert not evidence.kept


def test_seeded_split_keeps_consistent_winner():
    questions = _questions(6)

    def eval_config(config, qs):
        return 0.57 if config["variant"] == "candidate" else 0.50

    evidence = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="seeded_split", seed=7, splits=2),
        eval_config,
        questions,
    )
    assert evidence.kept


def test_seeded_split_is_deterministic_and_lossless():
    questions = _questions(8)
    assert seeded_split(questions, seed=3, parts=2) == seeded_split(questions, seed=3, parts=2)
    merged = [q for split in seeded_split(questions, seed=3, parts=2) for q in split]
    assert sorted(q.id for q in merged) == sorted(q.id for q in questions)


def test_unknown_isolation_mode_rejected():
    with pytest.raises(RunnerError, match="unknown isolation mode"):
        run_isolation_gate({}, {}, IsolationConfig(mode="vibes"), lambda c, q: 0.5, _questions(1))


def test_history_where_greedy_keeps_and_isolation_rejects():
    """Three chained experiments, each looking like a win on pass 1 alone.

    A greedy loop compares each candidate against a stored baseline once and
    keeps every positive delta, so it would chain all three changes. Every
    one of them reverses on the second pass, so the isolation gate rejects
    all three and each record shows which pass it lost.
    """
    greedy_would_have_kept = 0
    rejected = 0
    for value in (10, 20, 40):
        candidate_scores = iter([0.64, 0.58])

        def eval_config(config, questions, scores=candidate_scores):
            if config["variant"] == "baseline":
                return 0.60
            return next(scores)

        evidence = run_isolation_gate(
            {"variant": "baseline"},
            {"variant": "candidate", "rerank_candidates": value},
            IsolationConfig(mode="alternating_orders"),
            eval_config,
            _questions(2),
        )
        if evidence.passes[0]["candidate"] > evidence.passes[0]["baseline"]:
            greedy_would_have_kept += 1

        record = build_record(
            experiment_id=rejected + 1,
            proposal=Proposal(parameter="rerank_candidates", value=value),
            baseline_config={"rerank_candidates": 20},
            evidence=evidence,
        )
        assert record["verdict"] == "rejected"
        assert record["reason"] == "lost_at_least_one_isolation_pass"
        assert len(record["isolation"]["passes"]) == 2
        rejected += 1

    assert greedy_would_have_kept == 3
    assert rejected == 3


def test_runner_chains_only_isolation_verified_keeps(tmp_path):
    """The Runner applies only verified keeps to the chained config."""

    config = RagloopConfig(
        collection="c",
        golden_set="golden_set.yaml",
        parameters=(ParameterSpec(name="top_k", values=(5, 10)),),
    )
    pass_count = {"top_k_10": 0}

    def eval_config(cfg, questions):
        # top_k=10 beats the baseline on the first pass only; the re-test reverses it.
        if cfg["top_k"] == 10:
            pass_count["top_k_10"] += 1
            return 0.9 if pass_count["top_k_10"] == 1 else 0.4
        return 0.5

    runner = Runner(config, eval_config, _questions(2), Ledger(tmp_path / "ledger.jsonl"))
    summary = runner.run()
    assert summary["experiments"] == 1
    assert summary["kept"] == 0
    assert summary["final_config"]["top_k"] == 5
    records = Ledger(tmp_path / "ledger.jsonl").read_all()
    assert records[0]["verdict"] == "rejected"
    assert pass_count["top_k_10"] == 2


def test_runner_chains_a_verified_keep(tmp_path):
    """When the candidate wins both passes, the Runner applies the change."""

    config = RagloopConfig(
        collection="c",
        golden_set="golden_set.yaml",
        parameters=(ParameterSpec(name="top_k", values=(5, 10)),),
        isolation=IsolationConfig(mode="alternating_orders"),
    )

    def eval_config(cfg, questions):
        return 0.7 if cfg["top_k"] == 10 else 0.5

    runner = Runner(config, eval_config, _questions(2), Ledger(tmp_path / "ledger.jsonl"))
    summary = runner.run()
    assert summary["kept"] == 1
    assert summary["final_config"]["top_k"] == 10
    record = Ledger(tmp_path / "ledger.jsonl").read_all()[0]
    assert record["verdict"] == "kept"
    assert record["old_value"] == 5
    assert record["new_value"] == 10


def test_iter_proposals_skips_active_values():
    config = RagloopConfig(
        collection="c",
        golden_set="g.yaml",
        parameters=(ParameterSpec(name="top_k", values=(5, 10)),),
    )
    proposals = list(iter_proposals(config, {"top_k": 5}))
    assert [(p.parameter, p.value) for p in proposals] == [("top_k", 10)]


def test_seeded_split_agrees_with_alternating_orders_on_a_stable_eval():
    """Acceptance criterion: both modes reproduce the same verdict on a stable eval."""
    questions = _questions(6)

    def stable_eval(config, qs):
        return 0.66 if config["variant"] == "candidate" else 0.60

    alternating = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders"),
        stable_eval,
        questions,
    )
    split = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="seeded_split", seed=7, splits=2),
        stable_eval,
        questions,
    )
    assert alternating.kept
    assert split.kept
    assert alternating.kept == split.kept


class NoisyEval:
    """The candidate only scores well right after a baseline call (warm cache)."""

    def __init__(self):
        self.previous = None

    def __call__(self, config, questions):
        if config["variant"] == "baseline":
            self.previous = "baseline"
            return 0.60
        warmed = self.previous == "baseline"
        self.previous = "candidate"
        return 0.65 if warmed else 0.58


def test_seeded_split_disagrees_with_alternating_orders_on_a_noisy_eval():
    """Acceptance criterion: the disagreement case is why both modes exist.

    The candidate is an order artifact: it only scores well when it runs right
    after a baseline call (a warm-cache style effect). Alternating orders
    strips the artifact in pass 2 and rejects the change; seeded splits happen
    to warm the candidate on every split and keep it.
    """
    questions = _questions(6)

    alternating = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="alternating_orders"),
        NoisyEval(),
        questions,
    )
    split = run_isolation_gate(
        {"variant": "baseline"},
        {"variant": "candidate"},
        IsolationConfig(mode="seeded_split", seed=7, splits=2),
        NoisyEval(),
        questions,
    )
    assert not alternating.kept
    assert split.kept
    assert alternating.kept != split.kept


def test_full_loop_ledger_records_show_both_passes_and_the_losing_pass(tmp_path):
    """Acceptance criterion: kept records carry two passes; rejected records show
    which pass they lost."""
    config = RagloopConfig(
        collection="c",
        golden_set="golden_set.yaml",
        parameters=(
            ParameterSpec(name="top_k", values=(5, 10)),
            ParameterSpec(name="rerank", values=(True, False)),
        ),
    )
    first_pass_only = iter([0.70, 0.55])

    def eval_config(cfg, questions):
        if cfg.get("rerank") is False:
            # Order artifact: strong on the first pass, reversed on the second.
            return next(first_pass_only)
        return 0.66 if cfg["top_k"] == 10 else 0.60

    runner = Runner(config, eval_config, _questions(2), Ledger(tmp_path / "ledger.jsonl"))
    summary = runner.run()
    assert summary["experiments"] == 2
    records = Ledger(tmp_path / "ledger.jsonl").read_all()
    kept = [r for r in records if r["verdict"] == "kept"]
    rejected = [r for r in records if r["verdict"] == "rejected"]
    assert len(kept) == 1
    assert len(rejected) == 1
    # Every kept record contains two passes.
    assert len(kept[0]["isolation"]["passes"]) == 2
    assert kept[0]["isolation"]["kept"] is True
    # Every rejected record shows which pass it lost.
    losing = [
        p
        for p in rejected[0]["isolation"]["passes"]
        if p["candidate"] - p["baseline"] < config.isolation.margin
    ]
    assert losing, "the rejected record must expose at least one losing pass"
    assert rejected[0]["reason"] == "lost_at_least_one_isolation_pass"
