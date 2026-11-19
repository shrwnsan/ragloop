"""Tests for the ragloop command line interface."""

from __future__ import annotations

import json

import pytest
import yaml

from ragloop.cli import main
from ragloop.config import config_template
from ragloop.golden_set import GoldenQuestion, load_golden_set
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


def test_init_seeds_a_starter_golden_set(tmp_path):
    config_path = tmp_path / "ragloop.yaml"
    assert main(["init", "--path", str(config_path)]) == 0
    golden = tmp_path / "golden_set.yaml"
    assert golden.exists()
    questions = load_golden_set(golden)
    assert len(questions) == 2
    assert all(q.keywords for q in questions)


def test_init_never_overwrites_an_existing_golden_set(tmp_path):
    config_path = tmp_path / "ragloop.yaml"
    golden = tmp_path / "golden_set.yaml"
    golden.write_text("- id: keep-me\n", encoding="utf-8")
    assert main(["init", "--path", str(config_path), "--force"]) == 0
    assert "keep-me" in golden.read_text(encoding="utf-8")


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


def test_run_without_embed_section_reports_how_to_go_live(tmp_path, capsys):
    """A live run needs client-side embedding; without the embed section, say so."""
    config_path = _write_valid_setup(tmp_path)
    exit_code = main(["run", "--config", str(config_path)])
    assert exit_code == 1
    output = capsys.readouterr().out
    assert "2 golden questions" in output
    assert "'embed' section" in output
    assert "--dry-run" in output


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


# --- run live: wiring guards ---------------------------------------------------


class _FakeCollectionsClient:
    """Claims the template collection exists so run_live proceeds."""

    def __init__(self, *args, **kwargs):
        pass

    def get_collections(self):
        collection = type("C", (), {"name": "my-docs"})
        return type("R", (), {"collections": [collection]})


def test_live_run_with_embed_section_builds_a_loop(monkeypatch, tmp_path, capsys):
    config_path = _write_valid_setup(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["embed"] = {"model": "BAAI/bge-m3", "device": "cpu"}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    searched = []

    class LiveFakeAdapter:
        def search(self, retrieval_config, query):
            searched.append(query)
            return []

    def fake_build_live_adapter(config):
        return LiveFakeAdapter()

    monkeypatch.setattr("ragloop.cli.build_live_adapter", fake_build_live_adapter)
    monkeypatch.setattr("qdrant_client.QdrantClient", _FakeCollectionsClient)
    ledger = tmp_path / "ledger.jsonl"
    exit_code = main(["run", "--config", str(config_path), "--ledger", str(ledger)])
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "Live run" in output
    assert Ledger(ledger).read_all()


def test_live_run_reports_an_unreachable_qdrant(tmp_path, capsys):
    class DeadClient:
        def __init__(self, *args, **kwargs):
            raise ConnectionError("refused")

    config_path = _write_valid_setup(tmp_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["embed"] = {"model": "BAAI/bge-m3"}
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    import qdrant_client

    monkeypatch_unreachable(qdrant_client, DeadClient)
    exit_code = main(["run", "--config", str(config_path)])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "cannot reach Qdrant" in output


def monkeypatch_unreachable(qdrant_client, dead_client):
    # run_live imports QdrantClient inside the function, so patch the module attr.
    qdrant_client.QdrantClient = dead_client


# --- ragloop index ---------------------------------------------------------------


class _FakeIndexClient:
    def __init__(self, *args, **kwargs):
        self.points = 0

    def get_collections(self):
        return type("R", (), {"collections": []})

    def create_collection(self, collection_name, **kwargs):
        pass

    def upsert(self, collection_name, points, wait=False):
        self.points += len(points)

    def count(self, collection_name, exact=False):
        return type("N", (), {"count": self.points})


def test_index_command_seeds_a_collection_from_a_local_corpus(monkeypatch, tmp_path, capsys):

    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"_id": "d1", "title": "T", "text": "body"}\n', encoding="utf-8")
    monkeypatch.setattr("ragloop.cli.make_embedder", lambda *a, **k: object())
    monkeypatch.setattr("ragloop.cli.index_corpus", _spy_index_corpus)
    monkeypatch.setattr("qdrant_client.QdrantClient", _FakeIndexClient)
    exit_code = main(
        [
            "index",
            "--corpus",
            str(corpus),
            "--collection",
            "demo",
            "--qdrant-url",
            "http://localhost:6333",
        ]
    )
    output = capsys.readouterr().out
    assert exit_code == 0
    assert "collection holds" in output


def _spy_index_corpus(
    docs, embedder, client, collection, dataset, batch_size=16, on_batch=None, **kwargs
):
    assert len(docs) == 1
    assert collection == "demo"
    return len(docs)


def test_index_requires_repo_or_corpus(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("ragloop.cli.make_embedder", lambda *a, **k: object())
    monkeypatch.setattr("qdrant_client.QdrantClient", _FakeIndexClient)
    exit_code = main(["index", "--collection", "demo"])
    output = capsys.readouterr().out
    assert exit_code == 1
    assert "--repo or --corpus" in output


# --- ragloop beir-golden -----------------------------------------------------------


def test_beir_golden_writes_a_loadable_golden_set(monkeypatch, tmp_path, capsys):
    from ragloop.beir import BeirFiles

    monkeypatch.setattr(
        "ragloop.cli.resolve_repo_files",
        lambda repo, split="test": BeirFiles(
            corpus=((repo, "corpus.jsonl"),),
            queries=((repo, "queries.jsonl"),),
            qrels=(repo, "qrels/test.tsv"),
        ),
    )
    monkeypatch.setattr(
        "ragloop.cli.load_beir_files",
        lambda downloader, files: (
            [],
            [type("Q", (), {"id": "q1", "text": "judged query"})()],
            {"q1": {"d1": 2}},
        ),
    )
    output_path = tmp_path / "golden_set.yaml"
    exit_code = main(
        [
            "beir-golden",
            "--repo",
            "acme/ds",
            "--split",
            "test",
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    golden = load_golden_set(output_path)
    assert len(golden) == 1
    assert golden.questions[0].qrels == {"d1": 2}
    assert "beir-golden --repo acme/ds --split test" in output_path.read_text(encoding="utf-8")


def test_beir_golden_reports_datasets_with_no_judged_queries(monkeypatch, tmp_path, capsys):
    from ragloop.beir import BeirFiles

    monkeypatch.setattr(
        "ragloop.cli.resolve_repo_files",
        lambda repo, split="test": BeirFiles(
            corpus=((repo, "corpus.jsonl"),),
            queries=((repo, "queries.jsonl"),),
            qrels=(repo, "qrels/test.tsv"),
        ),
    )
    monkeypatch.setattr("ragloop.cli.load_beir_files", lambda downloader, files: ([], [], {}))
    exit_code = main(
        [
            "beir-golden",
            "--repo",
            "acme/ds",
            "--output",
            str(tmp_path / "golden_set.yaml"),
        ]
    )
    assert exit_code == 1
    assert "no judged queries" in capsys.readouterr().out
