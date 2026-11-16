"""Tests for ragloop.ledger: append-only JSONL records and replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from ragloop.ledger import (
    Ledger,
    LedgerError,
    SnapshotError,
    compare_records,
    read_snapshot,
    replay_kept,
    run_score,
    snapshot_from_records,
    write_snapshot,
)
from ragloop.runner import IsolationEvidence, Proposal, build_record


def _record(**overrides):
    record = {
        "experiment_id": 1,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "parameter": "top_k",
        "old_value": 5,
        "new_value": 10,
        "verdict": "kept",
        "isolation": {"mode": "alternating_orders", "passes": []},
    }
    record.update(overrides)
    return record


def test_append_and_read_roundtrip(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.append(_record())
    ledger.append(_record(experiment_id=2, verdict="rejected"))
    records = ledger.read_all()
    assert len(records) == 2
    assert records[0]["experiment_id"] == 1
    assert records[1]["verdict"] == "rejected"


def test_append_writes_one_json_object_per_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path)
    ledger.append(_record())
    ledger.append(_record(experiment_id=2))
    lines = path.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0])["parameter"] == "top_k"
    assert json.loads(lines[1])["experiment_id"] == 2


def test_read_all_missing_file_returns_empty(tmp_path):
    assert Ledger(tmp_path / "absent.jsonl").read_all() == []


def test_append_missing_required_keys_rejected(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(LedgerError, match="missing required keys"):
        ledger.append({"experiment_id": 1})


def test_append_bad_verdict_rejected(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(LedgerError, match="verdict"):
        ledger.append(_record(verdict="maybe"))


def test_read_malformed_line_names_file_and_line(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"experiment_id": 1}\n{not json}\n', encoding="utf-8")
    with pytest.raises(LedgerError, match="ledger.jsonl:2"):
        Ledger(path).read_all()


def test_replay_kept_applies_only_kept_changes_in_order():
    records = [
        _record(experiment_id=1, parameter="top_k", old_value=5, new_value=3, verdict="kept"),
        _record(experiment_id=2, parameter="top_k", old_value=3, new_value=10, verdict="rejected"),
        _record(
            experiment_id=3, parameter="rerank", old_value=False, new_value=True, verdict="kept"
        ),
    ]
    final = replay_kept(records, {"top_k": 5, "rerank": False})
    assert final == {"top_k": 3, "rerank": True}


# --- Baseline snapshots and compare mode -------------------------------------


def _experiment_record(
    experiment_id: int,
    verdict: str,
    baseline: float,
    candidate: float,
    parameter: str = "top_k",
    old_value: Any = None,
    new_value: Any = None,
) -> dict[str, Any]:
    evidence = IsolationEvidence(
        mode="alternating_orders",
        margin=0.0,
        seed=0,
        passes=(
            {"order": "baseline_first", "baseline": baseline, "candidate": candidate},
            {"order": "candidate_first", "baseline": baseline, "candidate": candidate},
        ),
    )
    record = build_record(
        experiment_id,
        Proposal(parameter=parameter, value=new_value),
        {parameter: old_value},
        evidence,
    )
    # build_record derives the verdict from the evidence; force the requested
    # one so tests can pin run_score's input independently of the score pair.
    record["verdict"] = verdict
    record["reason"] = (
        "won_all_isolation_passes" if verdict == "kept" else "lost_at_least_one_isolation_pass"
    )
    return record


def test_run_score_prefers_the_last_kept_candidate_score():
    records = [
        _experiment_record(1, "kept", 0.60, 0.66, new_value=10, old_value=5),
        _experiment_record(2, "rejected", 0.66, 0.64, parameter="rerank"),
    ]
    assert run_score(records) == pytest.approx(0.66)


def test_run_score_falls_back_to_the_first_baseline_score():
    records = [_experiment_record(1, "rejected", 0.60, 0.64)]
    assert run_score(records) == pytest.approx(0.60)
    assert run_score([]) is None


def test_snapshot_from_records_and_roundtrip(tmp_path: Path):
    records = [
        _experiment_record(1, "kept", 0.60, 0.66, new_value=10, old_value=5),
        _experiment_record(2, "rejected", 0.66, 0.64, parameter="rerank"),
    ]
    snapshot = snapshot_from_records(records, source="ledger.jsonl")
    assert snapshot["kind"] == "ragloop_baseline_snapshot"
    assert snapshot["score"] == pytest.approx(0.66)
    assert snapshot["experiments"] == 2
    assert snapshot["kept"] == 1
    assert snapshot["config"] == {"top_k": 10}
    assert snapshot["source"] == "ledger.jsonl"

    path = tmp_path / "baseline.json"
    write_snapshot(path, snapshot)
    assert read_snapshot(path) == snapshot


def test_read_snapshot_rejects_missing_or_invalid_files(tmp_path: Path):
    with pytest.raises(SnapshotError, match="not found"):
        read_snapshot(tmp_path / "absent.json")
    (tmp_path / "garbage.json").write_text("not json", encoding="utf-8")
    with pytest.raises(SnapshotError, match="not valid JSON"):
        read_snapshot(tmp_path / "garbage.json")
    (tmp_path / "wrong.json").write_text('{"kind": "other"}', encoding="utf-8")
    with pytest.raises(SnapshotError, match="not a ragloop baseline snapshot"):
        read_snapshot(tmp_path / "wrong.json")


def test_compare_records_passes_within_the_threshold():
    baseline = snapshot_from_records([_experiment_record(1, "kept", 0.50, 0.51)])
    current = [_experiment_record(1, "kept", 0.50, 0.505)]
    # (0.51 - 0.505) / 0.51 is about 0.98 percent: below the 2 percent default.
    result = compare_records(current, baseline)
    assert result.regressed is False
    assert result.relative_change == pytest.approx((0.51 - 0.505) / 0.51)


def test_compare_records_fails_above_the_default_threshold():
    baseline = snapshot_from_records([_experiment_record(1, "kept", 0.50, 0.51)])
    current = [_experiment_record(1, "kept", 0.50, 0.49)]
    # (0.51 - 0.49) / 0.51 is about 3.9 percent: above the 2 percent default.
    result = compare_records(current, baseline)
    assert result.regressed is True
    assert result.relative_change == pytest.approx((0.51 - 0.49) / 0.51)


def test_compare_records_threshold_is_configurable():
    baseline = snapshot_from_records([_experiment_record(1, "kept", 0.50, 0.51)])
    current = [_experiment_record(1, "kept", 0.50, 0.49)]
    assert compare_records(current, baseline, threshold=0.05).regressed is False
    assert compare_records(current, baseline, threshold=0.0).regressed is True


def test_compare_records_passes_on_improvement():
    baseline = snapshot_from_records([_experiment_record(1, "kept", 0.50, 0.51)])
    current = [_experiment_record(1, "kept", 0.51, 0.60)]
    result = compare_records(current, baseline)
    assert result.regressed is False
    assert result.relative_change < 0


def test_compare_records_requires_scores_on_both_sides():
    with pytest.raises(SnapshotError, match="no score"):
        compare_records(
            [_experiment_record(1, "kept", 0.5, 0.6)], {"kind": "ragloop_baseline_snapshot"}
        )
    empty_snapshot = snapshot_from_records([])
    with pytest.raises(SnapshotError, match="no score"):
        compare_records([_experiment_record(1, "kept", 0.5, 0.6)], empty_snapshot)
    baseline = snapshot_from_records([_experiment_record(1, "kept", 0.50, 0.51)])
    with pytest.raises(SnapshotError, match="no scored records"):
        compare_records([], baseline)


def test_compare_records_rejects_a_non_positive_baseline():
    baseline = {"kind": "ragloop_baseline_snapshot", "score": 0}
    with pytest.raises(SnapshotError, match="positive"):
        compare_records([_experiment_record(1, "kept", 0.5, 0.6)], baseline)
