"""Tests for ragloop.judges: the keyword backend and the stub backends."""

from __future__ import annotations

import pytest

from ragloop.golden_set import GoldenQuestion
from ragloop.judges import (
    DecisionModelJudge,
    KeywordJudge,
    LLMFallbackJudge,
    RetrievedDoc,
)


def _question(**overrides):
    fields = {
        "id": "q-001",
        "query": "how do I set retention targets?",
        "keywords": ("retention", "cohort"),
    }
    fields.update(overrides)
    return GoldenQuestion(**fields)


def test_keyword_judge_full_coverage():
    judge = KeywordJudge()
    results = [
        RetrievedDoc(id="d1", title="Retention targets", content="Set cohort goals per quarter."),
        RetrievedDoc(id="d2", title="Other doc", content="Unrelated."),
    ]
    score = judge.score(_question(), results)
    assert score.value == 1.0
    assert score.confidence == 1.0
    assert score.details["found"] == ["retention", "cohort"]
    assert score.details["missing"] == []


def test_keyword_judge_partial_coverage_and_case_insensitivity():
    judge = KeywordJudge()
    results = [RetrievedDoc(id="d1", title="RETENTION targets", content="nothing else here")]
    score = judge.score(_question(), results)
    assert score.value == 0.5
    assert score.details["found"] == ["retention"]
    assert score.details["missing"] == ["cohort"]


def test_keyword_judge_zero_when_nothing_matches():
    judge = KeywordJudge()
    score = judge.score(_question(), [RetrievedDoc(id="d1", content="wholly unrelated text")])
    assert score.value == 0.0
    assert score.details["missing"] == ["retention", "cohort"]


def test_keyword_judge_with_no_keywords_scores_zero_with_zero_confidence():
    judge = KeywordJudge()
    score = judge.score(_question(keywords=()), [RetrievedDoc(id="d1", content="anything")])
    assert score.value == 0.0
    assert score.confidence == 0.0


def test_decision_model_judge_is_a_stub():
    judge = DecisionModelJudge(engine="d1")
    assert judge.engine == "d1"
    with pytest.raises(NotImplementedError, match="DecisionModelJudge"):
        judge.score(_question(), [])


def test_llm_fallback_judge_is_a_stub():
    judge = LLMFallbackJudge(model="test-model")
    assert judge.model == "test-model"
    with pytest.raises(NotImplementedError, match="LLMFallbackJudge"):
        judge.score(_question(), [])
