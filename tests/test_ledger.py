"""Tests for ragloop.ledger: append-only JSONL records and replay."""

from __future__ import annotations

import json

import pytest

from ragloop.ledger import Ledger, LedgerError, replay_kept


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
