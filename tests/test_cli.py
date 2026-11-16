"""Tests for the ragloop command line interface."""

from __future__ import annotations

import json

import pytest
import yaml

from ragloop.cli import main
from ragloop.config import config_template
from ragloop.golden_set import GoldenQuestion
from ragloop.ledger import Ledger
from ragloop.runner import IsolationEvidence, Proposal, build_record


def _write_valid_setup(tmp_path):
    config_path = tmp_path / "ragloop.yaml"
    config_path.write_text(config_template(), encoding="utf-8")
    golden = [
        GoldenQuestion(id="q-001", query="example question", keywords=("alpha",)),
        GoldenQuestion(id="q-002", query="another question", keywords=("beta",)),
    ]
    payload = [
        {"id": q.id, "query": q.query, "expected": {"keywords": list(q.keywords)}} for q in golden
    ]
    (tmp_path / "golden_set.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    return config_path


def test_init_writes_template(tmp_path, capsys):
    config_path = tmp_path / "ragloop.yaml"
    assert main(["init", "--path", str(config_path)]) == 0
    assert config_path.read_text(encoding="utf-8") == config_template()


def test_init_refuses_overwrite_without_force(tmp_path):
    config_path = tmp_path / "ragloop.yaml"
    config_path.write_text("collection: keep-me\n", encoding="utf-8")
    assert main(["init", "--path", str(config_path)]) == 1
    assert "keep-me" in config_path.read_text(encoding="utf-8")


def test_init_force_overwrites(tmp_path):
    config_path = tmp_path / "ragloop.yaml"
    config_path.write_text("collection: keep-me\n", encoding="utf-8")
    assert main(["init", "--path", str(config_path), "--force"]) == 0
    assert config_path.read_text(encoding="utf-8") == config_template()


def test_run_validates_config_and_reports_pending_port(tmp_path, capsys):
    config_path = _write_valid_setup(tmp_path)
    exit_code = main(["run", "--config", str(config_path)])
    assert exit_code == 2
    output = capsys.readouterr().out
    assert "2 golden questions" in output
    assert "not wired yet" in output


def test_run_rejects_missing_config(tmp_path, capsys):
    exit_code = main(["run", "--config", str(tmp_path / "absent.yaml")])
    assert exit_code == 1
    assert "Config error" in capsys.readouterr().out


def test_run_rejects_missing_golden_set(tmp_path, capsys):
    config_path = tmp_path / "ragloop.yaml"
    config_path.write_text(config_template(), encoding="utf-8")
    exit_code = main(["run", "--config", str(config_path)])
    assert exit_code == 1
    assert "Golden set error" in capsys.readouterr().out


def _append_sample_records(path):
    ledger = Ledger(path)
    evidence = IsolationEvidence(
        mode="alternating_orders",
        margin=0.0,
        seed=7,
        passes=(
            {"order": "baseline_first", "baseline": 0.60, "candidate": 0.66},
            {"order": "candidate_first", "baseline": 0.61, "candidate": 0.67},
        ),
    )
    ledger.append(build_record(1, Proposal(parameter="top_k", value=10), {"top_k": 5}, evidence))
    losing = IsolationEvidence(
        mode="alternating_orders",
        margin=0.0,
        seed=7,
        passes=(
            {"order": "baseline_first", "baseline": 0.60, "candidate": 0.64},
            {"order": "candidate_first", "baseline": 0.60, "candidate": 0.58},
        ),
    )
    ledger.append(
        build_record(2, Proposal(parameter="rerank", value=False), {"rerank": True}, losing)
    )


def test_report_summarizes_ledger(tmp_path, capsys):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    assert main(["report", "--ledger", str(ledger_path)]) == 0
    # Normalize whitespace: rich wraps long lines at console width.
    output = " ".join(capsys.readouterr().out.split())
    assert "2 experiments, 1 kept, 1 rejected" in output
    assert "top_k: 10" in output


def test_report_on_missing_ledger(tmp_path, capsys):
    exit_code = main(["report", "--ledger", str(tmp_path / "absent.jsonl")])
    assert exit_code == 0
    assert "No records" in capsys.readouterr().out


# --- run --dry-run: the full loop on canned results, no Qdrant ----------------


def test_run_dry_run_executes_the_full_loop(tmp_path, capsys):
    config_path = _write_valid_setup(tmp_path)
    ledger_path = tmp_path / "ledger.jsonl"
    exit_code = main(
        ["run", "--config", str(config_path), "--ledger", str(ledger_path), "--dry-run"]
    )
    assert exit_code == 0
    records = Ledger(ledger_path).read_all()
    assert records, "dry run must append records"
    kept = [r for r in records if r["verdict"] == "kept"]
    assert kept, "canned top_k growth keeps at least one candidate"
    diagnostic = kept[0].get("eval_summary")
    assert diagnostic is not None
    assert diagnostic["latency"]["mean_ms"] >= 0
    assert diagnostic["queries"], "eval_summary carries per-question metrics"
    output = " ".join(capsys.readouterr().out.split())
    assert "Dry run complete" in output


def test_run_dry_run_keeps_a_verified_top_k_improvement(tmp_path):
    """Canned depth makes top_k growth a real, double-pass-verified win."""
    config_path = tmp_path / "ragloop.yaml"
    config_path.write_text(
        "collection: demo-docs\n"
        "golden_set: golden_set.yaml\n"
        "search_space:\n"
        "  parameters:\n"
        "    top_k:\n"
        "      values: [1, 3]\n"
        "judge:\n"
        "  backend: keyword\n"
        "max_experiments: 5\n",
        encoding="utf-8",
    )
    (tmp_path / "golden_set.yaml").write_text(
        yaml.safe_dump(
            [
                {
                    "id": "q-001",
                    "query": "alpha beta gamma question",
                    "expected": {"keywords": ["alpha", "beta", "gamma"]},
                }
            ]
        ),
        encoding="utf-8",
    )
    ledger_path = tmp_path / "ledger.jsonl"
    exit_code = main(
        ["run", "--config", str(config_path), "--ledger", str(ledger_path), "--dry-run"]
    )
    assert exit_code == 0
    record = Ledger(ledger_path).read_all()[0]
    assert record["verdict"] == "kept"
    assert record["old_value"] == 1
    assert record["new_value"] == 3


def test_run_without_dry_run_still_reports_pending_live_execution(tmp_path, capsys):
    config_path = _write_valid_setup(tmp_path)
    exit_code = main(["run", "--config", str(config_path)])
    assert exit_code == 2
    output = capsys.readouterr().out
    assert "not wired yet" in output
    assert "--dry-run" in output


# --- report: baseline snapshots and compare mode ------------------------------


def test_report_writes_a_baseline_snapshot(tmp_path, capsys):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    snapshot_path = tmp_path / "baseline.json"
    exit_code = main(["report", "--ledger", str(ledger_path), "--snapshot", str(snapshot_path)])
    assert exit_code == 0
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    assert snapshot["kind"] == "ragloop_baseline_snapshot"
    assert snapshot["score"] == pytest.approx(0.66)
    assert snapshot["kept"] == 1
    output = " ".join(capsys.readouterr().out.split())
    assert "Baseline snapshot written" in output


def test_report_compare_passes_on_an_improvement(tmp_path, capsys):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    snapshot_path = tmp_path / "baseline.json"
    main(["report", "--ledger", str(ledger_path), "--snapshot", str(snapshot_path)])
    improved = tmp_path / "improved.jsonl"
    _append_kept_records(improved, candidate=0.70)
    exit_code = main(["report", "--ledger", str(improved), "--compare", str(snapshot_path)])
    assert exit_code == 0
    output = " ".join(capsys.readouterr().out.split())
    assert "PASS" in output


def test_report_compare_fails_on_a_regression_above_the_threshold(tmp_path, capsys):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    snapshot_path = tmp_path / "baseline.json"
    main(["report", "--ledger", str(ledger_path), "--snapshot", str(snapshot_path)])
    regressed = tmp_path / "regressed.jsonl"
    _append_kept_records(regressed, candidate=0.60)
    exit_code = main(["report", "--ledger", str(regressed), "--compare", str(snapshot_path)])
    assert exit_code == 1
    output = " ".join(capsys.readouterr().out.split())
    assert "FAIL" in output
    assert "regression" in output


def test_report_compare_threshold_is_configurable(tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    snapshot_path = tmp_path / "baseline.json"
    main(["report", "--ledger", str(ledger_path), "--snapshot", str(snapshot_path)])
    regressed = tmp_path / "regressed.jsonl"
    _append_kept_records(regressed, candidate=0.60)
    exit_code = main(
        [
            "report",
            "--ledger",
            str(regressed),
            "--compare",
            str(snapshot_path),
            "--regression-threshold",
            "0.2",
        ]
    )
    assert exit_code == 0


def test_report_snapshot_and_compare_are_mutually_exclusive(tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    _append_sample_records(ledger_path)
    with pytest.raises(SystemExit):
        main(
            [
                "report",
                "--ledger",
                str(ledger_path),
                "--snapshot",
                str(tmp_path / "a.json"),
                "--compare",
                str(tmp_path / "b.json"),
            ]
        )


def _append_kept_records(path, candidate: float) -> None:
    """Append one kept record whose verified candidate score is `candidate`."""
    evidence = IsolationEvidence(
        mode="alternating_orders",
        margin=0.0,
        seed=7,
        passes=(
            {"order": "baseline_first", "baseline": 0.60, "candidate": candidate},
            {"order": "candidate_first", "baseline": 0.61, "candidate": candidate},
        ),
    )
    ledger = Ledger(path)
    ledger.append(build_record(1, Proposal(parameter="top_k", value=10), {"top_k": 5}, evidence))
