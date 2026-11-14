"""Tests for ragloop.config: YAML parsing, search space expansion, validation."""

from __future__ import annotations

import pytest

from ragloop.config import (
    ConfigError,
    ParameterSpec,
    RangeSpec,
    config_from_dict,
    config_template,
    load_config,
)


def _base_config(**overrides):
    data = {
        "collection": "my-docs",
        "golden_set": "golden_set.yaml",
        "search_space": {
            "parameters": {
                "top_k": {"values": [3, 5, 7]},
            },
        },
    }
    data.update(overrides)
    return data


def test_template_parses(tmp_path):
    path = tmp_path / "ragloop.yaml"
    path.write_text(config_template(), encoding="utf-8")
    config = load_config(path)
    assert config.collection == "my-docs"
    assert {spec.name for spec in config.parameters} == {
        "top_k",
        "rerank",
        "rerank_candidates",
        "dense_weight",
    }
    assert config.fixed["reranker_model"] == "BAAI/bge-reranker-v2-m3"
    assert config.judge.backend == "keyword"
    assert config.isolation.mode == "alternating_orders"
    assert config.isolation.seed == 7
    assert config.max_experiments == 20


def test_values_parameter_lists_candidates():
    spec = ParameterSpec(name="top_k", values=(3, 5, 7))
    assert spec.candidates() == (3, 5, 7)


def test_range_expands_inclusively():
    spec = ParameterSpec(name="dense_weight", range=RangeSpec(min=0.5, max=0.8, step=0.1))
    assert spec.candidates() == (0.5, 0.6, 0.7, 0.8)


def test_parameter_cannot_set_values_and_range():
    spec = ParameterSpec(name="top_k", values=(3, 5), range=RangeSpec(1, 5, 1))
    with pytest.raises(ConfigError, match="both values and range"):
        spec.candidates()


def test_parameter_needs_candidates():
    spec = ParameterSpec(name="top_k")
    with pytest.raises(ConfigError, match="needs values or a range"):
        spec.candidates()


def test_missing_collection_rejected():
    data = _base_config()
    del data["collection"]
    with pytest.raises(ConfigError, match="collection"):
        config_from_dict(data)


def test_missing_golden_set_rejected():
    data = _base_config()
    del data["golden_set"]
    with pytest.raises(ConfigError, match="golden_set"):
        config_from_dict(data)


def test_empty_search_space_rejected():
    data = _base_config(search_space={"parameters": {}})
    with pytest.raises(ConfigError, match="at least one parameter"):
        config_from_dict(data)


def test_unknown_judge_backend_rejected():
    data = _base_config(judge={"backend": "vibes"})
    with pytest.raises(ConfigError, match="judge backend"):
        config_from_dict(data)


def test_unknown_isolation_mode_rejected():
    data = _base_config(isolation={"mode": "single_pass"})
    with pytest.raises(ConfigError, match="isolation mode"):
        config_from_dict(data)


def test_fixed_and_parameter_overlap_rejected():
    data = _base_config(
        search_space={
            "parameters": {"top_k": {"values": [3, 5]}},
            "fixed": {"top_k": 5},
        }
    )
    with pytest.raises(ConfigError, match="both 'parameters' and 'fixed'"):
        config_from_dict(data)


def test_baseline_config_uses_first_candidate_and_fixed_values():
    data = _base_config(
        search_space={
            "parameters": {
                "top_k": {"values": [3, 5, 7]},
                "dense_weight": {"range": {"min": 0.5, "max": 0.8, "step": 0.1}},
            },
            "fixed": {"reranker_model": "test-reranker"},
        }
    )
    config = config_from_dict(data)
    baseline = config.baseline_config()
    assert baseline == {
        "top_k": 3,
        "dense_weight": 0.5,
        "reranker_model": "test-reranker",
    }


def test_isolation_validation_rejects_bad_margin_and_splits():
    with pytest.raises(ConfigError, match="margin"):
        config_from_dict(_base_config(isolation={"margin": -0.1}))
    with pytest.raises(ConfigError, match="splits"):
        config_from_dict(_base_config(isolation={"splits": 1}))


def test_missing_config_file_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "absent.yaml")
