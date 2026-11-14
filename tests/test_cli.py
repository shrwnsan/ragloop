"""Tests for the ragloop command line interface."""

from __future__ import annotations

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
