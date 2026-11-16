"""Tests for ragloop.golden_set: loading and validation of golden question sets."""

from __future__ import annotations

import json

import pytest
import yaml

from ragloop.golden_set import GoldenSetError, golden_set_from_data, load_golden_set


def _valid_entry(**overrides):
    entry = {
        "id": "q-001",
        "query": "how do I set retention targets?",
        "expected": {
            "keywords": ["retention", "cohort"],
            "category": "metrics",
            "difficulty": "medium",
        },
    }
    entry.update(overrides)
    return entry


def test_loads_yaml_with_defaults(tmp_path):
    path = tmp_path / "golden_set.yaml"
    path.write_text(yaml.safe_dump([_valid_entry()]), encoding="utf-8")
    golden = load_golden_set(path)
    assert len(golden) == 1
    question = golden.questions[0]
    assert question.id == "q-001"
    assert question.keywords == ("retention", "cohort")
    assert question.category == "metrics"
    assert question.difficulty == "medium"
    assert question.qrels is None
    assert golden.categories == ("metrics",)


def test_loads_json_with_qrels(tmp_path):
    path = tmp_path / "golden_set.json"
    entry = _valid_entry(qrels={"doc-42": 2, "doc-7": 0})
    path.write_text(json.dumps([entry]), encoding="utf-8")
    golden = load_golden_set(path)
    assert golden.questions[0].qrels == {"doc-42": 2, "doc-7": 0}


def test_missing_file_rejected(tmp_path):
    with pytest.raises(GoldenSetError, match="not found"):
        load_golden_set(tmp_path / "absent.yaml")


def test_empty_set_rejected():
    with pytest.raises(GoldenSetError, match="non-empty"):
        golden_set_from_data([])


def test_missing_query_rejected():
    entry = _valid_entry()
    del entry["query"]
    with pytest.raises(GoldenSetError, match="'query'"):
        golden_set_from_data([entry])


def test_empty_keywords_rejected():
    entry = _valid_entry(expected={"keywords": [], "category": "metrics"})
    with pytest.raises(GoldenSetError, match="keywords"):
        golden_set_from_data([entry])


def test_duplicate_ids_rejected():
    with pytest.raises(GoldenSetError, match="duplicate question ids: q-001"):
        golden_set_from_data([_valid_entry(), _valid_entry()])


def test_qrels_grade_must_be_non_negative_int():
    with pytest.raises(GoldenSetError, match="non-negative integer"):
        golden_set_from_data([_valid_entry(qrels={"doc-1": "high"})])
    with pytest.raises(GoldenSetError, match="non-negative integer"):
        golden_set_from_data([_valid_entry(qrels={"doc-1": -1})])
    # bool is not a valid grade either
    with pytest.raises(GoldenSetError, match="non-negative integer"):
        golden_set_from_data([_valid_entry(qrels={"doc-1": True})])


def test_malformed_yaml_rejected(tmp_path):
    path = tmp_path / "golden_set.yaml"
    path.write_text("not: [valid: yaml", encoding="utf-8")
    with pytest.raises(GoldenSetError, match="not valid YAML or JSON"):
        load_golden_set(path)


def test_entry_not_a_mapping_rejected():
    with pytest.raises(GoldenSetError, match="question #0"):
        golden_set_from_data(["just a string"])


def test_keywords_optional_when_qrels_present():
    entry = {
        "id": "q-100",
        "query": "judged query",
        "expected": {"category": "beir", "difficulty": "medium"},
        "qrels": {"doc-1": 2, "doc-2": 0},
    }
    question = golden_set_from_data([entry]).questions[0]
    assert question.keywords == ()
    assert question.qrels == {"doc-1": 2, "doc-2": 0}


def test_keywords_still_required_without_qrels():
    entry = {"id": "q-101", "query": "keyword query", "expected": {}}
    with pytest.raises(GoldenSetError, match="keywords are optional only when"):
        golden_set_from_data([entry])
