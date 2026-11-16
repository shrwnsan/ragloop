"""Tests for ragloop.judges: keyword backend, model backends, and the factory.

The model backends are exercised over fake HTTP responses via httpx's
MockTransport; no live provider is ever contacted.
"""

from __future__ import annotations

import json

import httpx
import pytest

from ragloop.golden_set import GoldenQuestion
from ragloop.judges import (
    DecisionModelJudge,
    JudgeError,
    KeywordJudge,
    LLMFallbackJudge,
    RetrievedDoc,
    build_judge,
)


def _question(**overrides):
    fields = {
        "id": "q-001",
        "query": "how do I set retention targets?",
        "keywords": ("retention", "cohort"),
    }
    fields.update(overrides)
    return GoldenQuestion(**fields)


def _doc(doc_id: str = "d1") -> RetrievedDoc:
    return RetrievedDoc(id=doc_id, title="Retention targets", content="Set cohort goals.")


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


# --- DecisionModelJudge ------------------------------------------------------


def test_decision_model_judge_rejects_unknown_engines():
    with pytest.raises(JudgeError, match="unknown decision model engine"):
        DecisionModelJudge(engine="gpt")
    judge = DecisionModelJudge(engine="jev")
    assert judge.engine == "jev"


def test_decision_model_judge_scores_over_http():
    captured = {}

    def handler(request):
        captured["url"] = str(request.url)
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200, json={"value": 0.8, "confidence": 0.9, "details": {"note": "ok"}}
        )

    judge = DecisionModelJudge(
        engine="d1",
        endpoint="http://judge.test/score",
        transport=httpx.MockTransport(handler),
    )
    score = judge.score(_question(), [_doc(), _doc("d2")])
    assert score.value == 0.8
    assert score.confidence == 0.9
    assert score.details["source"] == "decision_model:d1"
    assert score.details["backend"] == {"note": "ok"}
    assert captured["url"] == "http://judge.test/score"
    assert captured["payload"]["engine"] == "d1"
    assert captured["payload"]["query"] == _question().query
    assert captured["payload"]["documents"][0]["id"] == "d1"
    assert captured["payload"]["documents"][0]["title"] == "Retention targets"


def test_decision_model_judge_calibrates_confidence_from_the_boundary():
    cases = [{"value": 0.8}, {"value": 0.3}, {"value": 0.5}]
    expected = [0.8, 0.7, 0.5]
    for payload, confidence in zip(cases, expected, strict=True):
        judge = DecisionModelJudge(
            engine="d1",
            endpoint="http://judge.test/score",
            transport=httpx.MockTransport(
                lambda request, body=payload: httpx.Response(200, json=body)
            ),
        )
        score = judge.score(_question(), [_doc()])
        assert score.confidence == pytest.approx(confidence)
        assert score.details["raw_value"] == payload["value"]


def test_decision_model_judge_clamps_out_of_range_values():
    judge = DecisionModelJudge(
        engine="d1",
        endpoint="http://judge.test/score",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"value": 1.5, "confidence": -2})
        ),
    )
    score = judge.score(_question(), [_doc()])
    assert score.value == 1.0
    assert score.confidence == 0.0
    assert score.details["raw_value"] == 1.5
    assert score.details["raw_confidence"] == -2


def test_decision_model_judge_empty_results_skip_the_call():
    def handler(request):
        raise AssertionError("no HTTP call expected for empty results")

    judge = DecisionModelJudge(
        engine="d1", endpoint="http://judge.test/score", transport=httpx.MockTransport(handler)
    )
    score = judge.score(_question(), [])
    assert score.value == 0.0
    assert score.confidence == 1.0
    assert score.details["reason"] == "no_results"


def test_decision_model_judge_errors_are_domain_errors():
    error_responses = [
        httpx.Response(500, json={}),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"value": "high"}),
        httpx.Response(200, json={"no_value": 1}),
    ]
    for response in error_responses:
        judge = DecisionModelJudge(
            engine="d1",
            endpoint="http://judge.test/score",
            transport=httpx.MockTransport(lambda request, body=response: body),
        )
        with pytest.raises(JudgeError):
            judge.score(_question(), [_doc()])


def test_decision_model_judge_needs_an_endpoint():
    judge = DecisionModelJudge(engine="d1")
    with pytest.raises(JudgeError, match="needs an endpoint"):
        judge.score(_question(), [_doc()])


# --- LLMFallbackJudge --------------------------------------------------------


def _llm_judge(content: str) -> LLMFallbackJudge:
    def handler(request):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": content}}]},
        )

    return LLMFallbackJudge(
        model="test-model",
        endpoint="http://llm.test/chat/completions",
        transport=httpx.MockTransport(handler),
    )


def test_llm_fallback_judge_parses_a_json_verdict():
    captured = {}

    def handler(request):
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": '{"value": 0.7, "confidence": 0.6}',
                        }
                    }
                ]
            },
        )

    judge = LLMFallbackJudge(
        model="test-model",
        endpoint="http://llm.test/chat/completions",
        transport=httpx.MockTransport(handler),
    )
    score = judge.score(_question(), [_doc()])
    assert score.value == 0.7
    assert score.confidence == 0.6
    assert score.details["source"] == "llm_fallback:test-model"
    assert captured["payload"]["model"] == "test-model"
    assert captured["payload"]["temperature"] == 0
    assert [message["role"] for message in captured["payload"]["messages"]] == ["system", "user"]
    assert "retention" in captured["payload"]["messages"][1]["content"]


def test_llm_fallback_judge_accepts_a_bare_number_and_calibrates():
    assert _llm_judge("0.7").score(_question(), [_doc()]).value == 0.7
    score = _llm_judge("relevance: 0.3").score(_question(), [_doc()])
    assert score.value == 0.3
    assert score.confidence == pytest.approx(0.7)


def test_llm_fallback_judge_rejects_unparseable_content():
    with pytest.raises(JudgeError, match="not a JSON object"):
        _llm_judge("I cannot grade this.").score(_question(), [_doc()])


def test_llm_fallback_judge_requires_choices_content():
    judge = LLMFallbackJudge(
        model="test-model",
        endpoint="http://llm.test/chat/completions",
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": []})),
    )
    with pytest.raises(JudgeError, match="choices"):
        judge.score(_question(), [_doc()])


def test_llm_fallback_judge_empty_results_skip_the_call():
    judge = LLMFallbackJudge(
        model="test-model",
        endpoint="http://llm.test/chat/completions",
        transport=httpx.MockTransport(
            lambda request: (_ for _ in ()).throw(AssertionError("no HTTP expected"))
        ),
    )
    score = judge.score(_question(), [])
    assert score.value == 0.0
    assert score.confidence == 1.0


def test_llm_fallback_judge_needs_an_endpoint():
    judge = LLMFallbackJudge(model="test-model")
    assert judge.model == "test-model"
    with pytest.raises(JudgeError, match="needs an endpoint"):
        judge.score(_question(), [_doc()])


def test_llm_fallback_judge_transport_errors_are_domain_errors():
    judge = LLMFallbackJudge(
        model="test-model",
        endpoint="http://llm.test/chat/completions",
        transport=httpx.MockTransport(lambda request: httpx.Response(503)),
    )
    with pytest.raises(JudgeError, match="failed"):
        judge.score(_question(), [_doc()])


# --- build_judge -------------------------------------------------------------


def test_build_judge_constructs_each_backend():
    assert isinstance(build_judge("keyword"), KeywordJudge)
    judge = build_judge("decision_model", {"engine": "jev", "endpoint": "http://x"})
    assert isinstance(judge, DecisionModelJudge)
    assert judge.engine == "jev"
    assert judge.endpoint == "http://x"
    fallback = build_judge("llm_fallback", {"model": "test-model"})
    assert isinstance(fallback, LLMFallbackJudge)
    assert fallback.model == "test-model"


def test_build_judge_defaults_the_decision_model_engine():
    judge = build_judge("decision_model")
    assert judge.engine == "d1"


def test_build_judge_requires_a_model_for_llm_fallback():
    with pytest.raises(JudgeError, match="judge.options.model"):
        build_judge("llm_fallback")


def test_build_judge_rejects_unknown_backends():
    with pytest.raises(JudgeError, match="unknown judge backend"):
        build_judge("vibes")
