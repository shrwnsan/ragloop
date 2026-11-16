"""Tests for ragloop.eval: the golden-set evaluator, canned adapter, gate wiring."""

from __future__ import annotations

import pytest

from ragloop.config import IsolationConfig, ParameterSpec, RagloopConfig
from ragloop.eval import (
    CannedSearchAdapter,
    GoldenSetEvaluator,
    LatencyStats,
    build_eval_fn,
    canned_adapter_from_questions,
    config_key,
    eval_summary_fn,
    percentile,
)
from ragloop.golden_set import GoldenQuestion
from ragloop.judges import KeywordJudge, RetrievedDoc
from ragloop.ledger import Ledger
from ragloop.runner import Runner
from ragloop.scoring import ScoringWeights


class FakeClock:
    """Deterministic clock: returns pre-set ticks in order, holding the last one."""

    def __init__(self, ticks):
        self._ticks = list(ticks)
        self._index = 0

    def __call__(self) -> float:
        tick = self._ticks[min(self._index, len(self._ticks) - 1)]
        self._index += 1
        return tick


def _question(
    qid: str, keywords, category: str = "general", difficulty: str = "medium", qrels=None
):
    return GoldenQuestion(
        id=qid,
        query=f"query {qid}",
        keywords=tuple(keywords),
        category=category,
        difficulty=difficulty,
        qrels=qrels,
    )


def _docs(*specs):
    return [
        RetrievedDoc(id=doc_id, title=f"title {doc_id}", content=content, score=score)
        for doc_id, content, score in specs
    ]


def test_percentile_interpolates_linearly():
    assert percentile([], 50.0) == 0.0
    assert percentile([7.0], 95.0) == 7.0
    assert percentile([3.0, 1.0, 2.0], 50.0) == 2.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 50.0) == 2.5
    assert percentile([0.0, 100.0], 95.0) == 95.0


def test_latency_stats_mean_median_p95():
    stats = LatencyStats.from_ms([2.0, 6.0])
    assert stats.mean_ms == pytest.approx(4.0)
    assert stats.median_ms == pytest.approx(4.0)
    assert stats.p95_ms == pytest.approx(5.8)
    assert stats.to_dict() == {"mean_ms": 4.0, "median_ms": 4.0, "p95_ms": 5.8}


def test_evaluator_scores_every_question_and_reports_breakdowns():
    questions = [
        _question("q-001", ("alpha",), category="metrics", difficulty="easy"),
        _question("q-002", ("beta",), category="general", difficulty="hard"),
    ]
    canned = CannedSearchAdapter(
        {
            "query q-001": _docs(("a", "alpha", 0.9)),
            "query q-002": _docs(("b", "beta", 0.6)),
        }
    )
    evaluator = GoldenSetEvaluator(
        canned, KeywordJudge(), clock=FakeClock([0.0, 0.002, 0.004, 0.010])
    )
    report = evaluator.evaluate({"top_k": 3}, questions)

    assert len(report.queries) == 2
    assert report.queries[0].question_id == "q-001"
    assert report.queries[0].latency_ms == pytest.approx(2.0)
    assert report.queries[1].latency_ms == pytest.approx(6.0)
    assert report.composite == pytest.approx(sum(q.score.composite for q in report.queries) / 2)
    assert report.latency.mean_ms == pytest.approx(4.0)
    assert report.by_category == {
        "general": report.queries[1].score.composite,
        "metrics": report.queries[0].score.composite,
    }
    assert report.by_difficulty == {
        "easy": report.queries[0].score.composite,
        "hard": report.queries[1].score.composite,
    }
    assert set(report.to_dict()) == {
        "composite",
        "latency",
        "by_category",
        "by_difficulty",
        "queries",
    }


def test_evaluator_tracks_reports_per_config():
    questions = [_question("q-001", ("alpha",))]
    canned = CannedSearchAdapter({"query q-001": _docs(("a", "alpha", 0.9))})
    evaluator = GoldenSetEvaluator(canned, KeywordJudge())
    baseline_score = evaluator({"top_k": 3}, questions)
    candidate_score = evaluator({"top_k": 5}, questions)
    assert evaluator.last_report.composite == candidate_score
    assert evaluator.report_for({"top_k": 3}).composite == baseline_score
    assert evaluator.report_for({"top_k": 5}).composite == candidate_score
    assert evaluator.report_for({"top_k": 9}) is None
    assert config_key({"top_k": 3}) == config_key({"top_k": 3})


def test_eval_summary_fn_returns_candidate_report_or_none():
    questions = [_question("q-001", ("alpha",))]
    canned = CannedSearchAdapter({"query q-001": _docs(("a", "alpha", 0.9))})
    evaluator = GoldenSetEvaluator(canned, KeywordJudge())
    evaluator({"top_k": 3}, questions)
    summarize = eval_summary_fn(evaluator)
    summary = summarize({"top_k": 1}, {"top_k": 3})
    assert summary is not None and summary["composite"] == pytest.approx(
        evaluator.report_for({"top_k": 3}).composite
    )
    assert summarize({"top_k": 3}, {"top_k": 9}) is None


def test_canned_adapter_truncates_by_top_k():
    canned = CannedSearchAdapter(
        {"q": _docs(("a", "one", 0.9), ("b", "two", 0.8), ("c", "three", 0.7))}
    )
    assert [doc.id for doc in canned.search({}, "q")] == ["a", "b", "c"]
    assert [doc.id for doc in canned.search({"top_k": 2}, "q")] == ["a", "b"]
    assert canned.search({"top_k": 0}, "q") == []
    assert canned.search({"top_k": 2}, "unknown query") == []


def test_canned_adapter_from_questions_is_deterministic_and_top_k_sensitive():
    questions = [_question("q-001", ("alpha", "beta", "gamma"))]
    first = canned_adapter_from_questions(questions, depth=5)
    second = canned_adapter_from_questions(questions, depth=5)
    assert first.search({"top_k": 5}, "query q-001") == second.search({"top_k": 5}, "query q-001")
    # Deeper results carry more of the keyword prefix, so coverage grows with top_k.
    one = GoldenSetEvaluator(first, KeywordJudge()).evaluate({"top_k": 1}, questions)
    five = GoldenSetEvaluator(first, KeywordJudge()).evaluate({"top_k": 5}, questions)
    assert one.queries[0].score.keyword_coverage == pytest.approx(1.0 / 3.0)
    assert five.queries[0].score.keyword_coverage == pytest.approx(1.0)


def test_build_eval_fn_runs_an_isolation_verified_loop(tmp_path):
    """The built eval fn drives the real gate: a better candidate is kept twice over."""
    questions = [
        _question("q-001", ("alpha", "beta", "gamma"), category="metrics"),
        _question("q-002", ("delta", "epsilon", "zeta"), category="general"),
    ]
    config = RagloopConfig(
        collection="demo-docs",
        golden_set="golden_set.yaml",
        parameters=(ParameterSpec(name="top_k", values=(1, 3)),),
        isolation=IsolationConfig(mode="alternating_orders"),
    )
    evaluator = build_eval_fn(canned_adapter_from_questions(questions, depth=5), KeywordJudge())
    runner = Runner(
        config,
        evaluator,
        questions,
        Ledger(tmp_path / "ledger.jsonl"),
        eval_summary_fn=eval_summary_fn(evaluator),
    )
    summary = runner.run()
    assert summary["kept"] == 1
    assert summary["final_config"]["top_k"] == 3
    record = Ledger(tmp_path / "ledger.jsonl").read_all()[0]
    assert record["verdict"] == "kept"
    assert record["eval_summary"]["composite"] > 0
    assert record["eval_summary"]["latency"]["mean_ms"] >= 0
    assert set(record["eval_summary"]["by_category"]) == {"general", "metrics"}
    assert len(record["eval_summary"]["queries"]) == 2


def test_build_eval_fn_rejects_a_candidate_that_loses_a_pass(tmp_path):
    questions = [_question("q-001", ("alpha", "beta", "gamma"))]
    config = RagloopConfig(
        collection="demo-docs",
        golden_set="golden_set.yaml",
        parameters=(ParameterSpec(name="top_k", values=(3, 1)),),
        isolation=IsolationConfig(mode="alternating_orders"),
    )
    evaluator = build_eval_fn(canned_adapter_from_questions(questions, depth=5), KeywordJudge())
    runner = Runner(config, evaluator, questions, Ledger(tmp_path / "ledger.jsonl"))
    summary = runner.run()
    assert summary["kept"] == 0
    record = Ledger(tmp_path / "ledger.jsonl").read_all()[0]
    assert record["verdict"] == "rejected"
    assert record["reason"] == "lost_at_least_one_isolation_pass"


def test_scoring_weights_flow_through_the_evaluator():
    """A qrels-weighted composite differs from the default composite."""
    questions = [_question("q-001", ("alpha",), qrels={"a": 2})]
    canned = CannedSearchAdapter({"query q-001": _docs(("a", "alpha", 0.9))})
    default_report = GoldenSetEvaluator(canned, KeywordJudge()).evaluate({"top_k": 3}, questions)
    weighted = GoldenSetEvaluator(
        canned,
        KeywordJudge(),
        weights=ScoringWeights.from_config(
            {"recall_at_k": 0.4, "ndcg_at_k": 0.3, "top1": 0.2, "weighted_relevance": 0.1}
        ),
    ).evaluate({"top_k": 3}, questions)
    assert weighted.queries[0].score.recall_at_k == pytest.approx(1.0)
    assert weighted.composite != pytest.approx(default_report.composite)
