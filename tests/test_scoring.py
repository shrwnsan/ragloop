"""Tests for ragloop.scoring: composite weights, IR metrics, per-question scoring."""

from __future__ import annotations

import math

import pytest

from ragloop.golden_set import GoldenQuestion
from ragloop.judges import KeywordJudge, RetrievedDoc
from ragloop.scoring import (
    ScoringWeights,
    ScoringWeightsError,
    composite_score,
    evaluate_question,
    keyword_coverage,
    ndcg_at_k,
    position_weighted_relevance,
    qrels_precision,
    qrels_relevance,
    recall_at_k,
    top1_score,
)


def _question(**overrides):
    fields = {
        "id": "q-001",
        "query": "how do I set retention targets?",
        "keywords": ("retention", "cohort"),
    }
    fields.update(overrides)
    return GoldenQuestion(**fields)


def _doc(doc_id: str, score: float = 0.9, content: str = "") -> RetrievedDoc:
    return RetrievedDoc(id=doc_id, title=f"title {doc_id}", content=content, score=score)


def test_default_weights_match_reference():
    weights = ScoringWeights()
    assert (weights.top1, weights.weighted_relevance, weights.keyword_coverage) == (0.5, 0.3, 0.2)
    assert (weights.recall_at_k, weights.ndcg_at_k) == (0.0, 0.0)
    assert weights.total == pytest.approx(1.0)


def test_from_config_overrides_and_defaults():
    weights = ScoringWeights.from_config({"recall_at_k": 0.25, "ndcg_at_k": 0.25})
    assert weights.recall_at_k == 0.25
    assert weights.ndcg_at_k == 0.25
    assert weights.top1 == 0.5
    assert ScoringWeights.from_config(None) == ScoringWeights()


def test_from_config_rejects_unknown_and_bad_values():
    with pytest.raises(ScoringWeightsError, match="unknown scoring weight keys"):
        ScoringWeights.from_config({"relevance": 0.5})
    with pytest.raises(ScoringWeightsError, match=">= 0"):
        ScoringWeights(top1=-0.5)
    with pytest.raises(ScoringWeightsError, match="at least one scoring weight"):
        ScoringWeights(top1=0.0, weighted_relevance=0.0, keyword_coverage=0.0)


def test_weights_are_relative_because_the_composite_normalizes():
    reference = ScoringWeights(0.5, 0.3, 0.2)
    doubled = ScoringWeights(1.0, 0.6, 0.4)
    kwargs = {"top1": 0.8, "weighted_relevance": 0.6, "keyword_coverage": 0.4}
    assert composite_score(weights=reference, **kwargs) == pytest.approx(
        composite_score(weights=doubled, **kwargs)
    )


def test_top1_score_clamps_and_handles_empty_results():
    assert top1_score([_doc("d1", score=0.7)]) == 0.7
    assert top1_score([_doc("d1", score=1.4)]) == 1.0
    assert top1_score([_doc("d1", score=-0.2)]) == 0.0
    assert top1_score([]) == 0.0


def test_position_weighted_relevance_weights_by_reciprocal_rank():
    assert position_weighted_relevance([]) == 0.0
    assert position_weighted_relevance([1.0]) == 1.0
    # Weights are 1 and 1/2, so (1.0 * 1 + 0.0 * 0.5) / 1.5 = 2/3.
    assert position_weighted_relevance([1.0, 0.0]) == pytest.approx(2.0 / 3.0)
    assert position_weighted_relevance([0.5, 1.0]) == pytest.approx((0.5 * 1.0 + 1.0 * 0.5) / 1.5)
    # A strong document first beats the same document second.
    assert position_weighted_relevance([1.0, 0.0]) > position_weighted_relevance([0.0, 1.0])


def test_keyword_coverage_matches_the_keyword_judge_rule():
    question = _question()
    results = [_doc("d1", content="RETENTION targets and cohort goals")]
    assert keyword_coverage(question, results) == 1.0
    assert keyword_coverage(question, results) == KeywordJudge().score(question, results).value
    assert keyword_coverage(_question(), [_doc("d2", content="nothing useful")]) == 0.0


def test_recall_at_k_counts_relevant_documents_above_the_threshold():
    qrels = {"a": 2, "b": 1, "c": 0}
    results = [_doc("a"), _doc("x"), _doc("c"), _doc("b")]
    # Relevant: a and b (grade >= 1). Deep retrieval finds both.
    assert recall_at_k(qrels, results) == pytest.approx(1.0)
    # Cutting at k=1 keeps only a: half of the relevant set.
    assert recall_at_k(qrels, results, k=1) == pytest.approx(0.5)
    assert recall_at_k(qrels, results, k=3) == pytest.approx(0.5)
    assert recall_at_k({"a": 1}, [_doc("x"), _doc("a")]) == 1.0
    assert recall_at_k(qrels, results, relevant_threshold=2) == 1.0


def test_recall_at_k_returns_none_without_relevant_documents():
    assert recall_at_k({"c": 0}, [_doc("c")]) is None
    assert recall_at_k({}, [_doc("a")]) is None


def test_ndcg_at_k_is_one_for_the_ideal_ranking():
    qrels = {"a": 2, "b": 1}
    results = [_doc("a"), _doc("b")]
    assert ndcg_at_k(qrels, results) == pytest.approx(1.0)


def test_ndcg_at_k_penalizes_a_swapped_ranking():
    qrels = {"a": 2, "b": 1}
    results = [_doc("b"), _doc("a")]
    dcg = 1.0 / math.log2(2) + (2.0**2 - 1.0) / math.log2(3)
    idcg = (2.0**2 - 1.0) / math.log2(2) + (2.0**1 - 1.0) / math.log2(3)
    assert ndcg_at_k(qrels, results) == pytest.approx(dcg / idcg)


def test_ndcg_at_k_truncates_at_k_and_handles_ungraded_documents():
    qrels = {"a": 2, "b": 1}
    results = [_doc("b"), _doc("a")]
    assert ndcg_at_k(qrels, results, k=1) == pytest.approx(1.0 / 3.0)
    # Ungraded retrieved documents contribute zero gain.
    expected = (3.0 / math.log2(3)) / (3.0 + 1.0 / math.log2(3))
    assert ndcg_at_k(qrels, [_doc("x"), _doc("a")]) == pytest.approx(expected)


def test_ndcg_at_k_returns_none_without_positive_grades():
    assert ndcg_at_k({"c": 0}, [_doc("c")]) is None
    assert ndcg_at_k({}, [_doc("a")]) is None


def test_composite_score_with_default_weights():
    assert composite_score(top1=0.8, weighted_relevance=0.6, keyword_coverage=0.4) == pytest.approx(
        0.5 * 0.8 + 0.3 * 0.6 + 0.2 * 0.4
    )


def test_composite_score_includes_qrels_metrics_under_configured_weights():
    weights = ScoringWeights.from_config(
        {
            "top1": 0.0,
            "weighted_relevance": 0.0,
            "keyword_coverage": 0.0,
            "recall_at_k": 0.5,
            "ndcg_at_k": 0.5,
        }
    )
    perfect = composite_score(
        top1=0.9,
        weighted_relevance=0.5,
        keyword_coverage=0.5,
        recall=1.0,
        ndcg=1.0,
        weights=weights,
    )
    assert perfect == pytest.approx(1.0)


def test_composite_score_treats_missing_qrels_as_zero_under_full_weight():
    weights = ScoringWeights.from_config(
        {
            "top1": 0.0,
            "weighted_relevance": 0.0,
            "keyword_coverage": 0.0,
            "recall_at_k": 0.5,
            "ndcg_at_k": 0.5,
        }
    )
    assert (
        composite_score(top1=0.9, weighted_relevance=0.9, keyword_coverage=0.9, weights=weights)
        == 0.0
    )


def test_evaluate_question_computes_every_metric():
    judge = KeywordJudge()
    question = _question(qrels={"d1": 2, "d2": 1})
    results = [
        _doc("d1", score=0.9, content="retention cohort"),
        _doc("d2", score=0.7, content="retention"),
    ]
    score = evaluate_question(question, results, judge)
    assert score.top1 == 0.9
    assert score.per_doc_relevance == (1.0, 0.5)
    assert score.weighted_relevance == pytest.approx((1.0 * 1.0 + 0.5 * 0.5) / 1.5)
    assert score.keyword_coverage == 1.0
    assert score.recall_at_k == pytest.approx(1.0)
    assert score.ndcg_at_k == pytest.approx(1.0)
    expected = 0.5 * 0.9 + 0.3 * score.weighted_relevance + 0.2 * 1.0
    assert score.composite == pytest.approx(expected)
    assert score.to_dict()["composite"] == score.composite


def test_evaluate_question_without_qrels_leaves_qrels_metrics_none():
    score = evaluate_question(_question(), [_doc("d1", content="retention cohort")], KeywordJudge())
    assert score.recall_at_k is None
    assert score.ndcg_at_k is None
    assert score.composite == pytest.approx(0.5 * 0.9 + 0.3 * 1.0 + 0.2 * 1.0)


# --- qrels scoring mode: judgment-based relevance bypasses the judge -----------


def test_qrels_relevance_normalizes_grades_by_the_max():
    qrels = {"a": 2, "b": 1, "c": 0}
    results = [_doc("a"), _doc("b"), _doc("x"), _doc("c")]
    assert qrels_relevance(qrels, results) == (1.0, 0.5, 0.0, 0.0)
    # Unjudged and below-threshold documents score 0.
    assert qrels_relevance({"a": 1}, [_doc("x"), _doc("a")]) == (0.0, 1.0)
    assert qrels_relevance({"c": 0}, [_doc("c")]) == (0.0,)
    assert qrels_relevance({}, [_doc("a")]) == (0.0,)


def test_qrels_precision_is_the_fraction_of_retrieved_relevant_docs():
    qrels = {"a": 2, "b": 1, "c": 0}
    assert qrels_precision(qrels, [_doc("a"), _doc("x"), _doc("b")]) == pytest.approx(2 / 3)
    assert qrels_precision(qrels, []) == 0.0
    assert qrels_precision({"c": 0}, [_doc("c")]) == 0.0


def test_auto_mode_scores_qrels_questions_from_judgments_and_bypasses_the_judge():
    class SpyingJudge(KeywordJudge):
        def __init__(self):
            self.calls = 0

        def score(self, question, results):  # noqa: D102
            self.calls += 1
            return super().score(question, results)

    question = _question(qrels={"hit": 2})
    results = [_doc("hit", score=0.9), _doc("miss", score=0.8)]
    judge = SpyingJudge()
    score = evaluate_question(question, results, judge)
    assert judge.calls == 0  # the keyword judge is bypassed entirely
    assert score.per_doc_relevance == (1.0, 0.0)
    assert score.keyword_coverage == 0.5  # precision@k against qrels
    assert score.recall_at_k == pytest.approx(1.0)
    assert score.ndcg_at_k == pytest.approx(1.0)


def test_keywords_mode_forces_judge_scoring_even_with_qrels():
    question = _question(qrels={"d1": 0})
    results = [_doc("d1", score=0.9, content="retention cohort")]
    score = evaluate_question(question, results, KeywordJudge(), ScoringWeights(mode="keywords"))
    assert score.per_doc_relevance == (1.0,)  # keyword judge was used
    assert score.keyword_coverage == 1.0
    assert score.recall_at_k is None  # no positively graded docs


def test_qrels_mode_forces_judgment_scoring_for_every_question():
    question = _question()  # no qrels at all
    score = evaluate_question(
        question,
        [_doc("d1", score=0.9, content="retention cohort")],
        KeywordJudge(),
        ScoringWeights(mode="qrels"),
    )
    assert score.per_doc_relevance == (0.0,)
    assert score.keyword_coverage == 0.0
    assert score.recall_at_k is None


def test_scoring_mode_defaults_to_auto_and_validates():
    assert ScoringWeights().mode == "auto"
    assert ScoringWeights.from_config({"mode": "qrels"}).mode == "qrels"
    with pytest.raises(ScoringWeightsError, match="mode"):
        ScoringWeights(mode="keywords please")
    with pytest.raises(ScoringWeightsError, match="mode"):
        ScoringWeights.from_config({"mode": "fuzzy"})


def test_mode_is_not_a_weight_and_leaves_composites_unchanged():
    weights = ScoringWeights.from_config({"mode": "qrels"})
    assert weights.total == pytest.approx(1.0)  # weights unchanged by mode
    question = _question(qrels={"hit": 1})
    results = [_doc("hit", score=0.8)]
    qrels_score = evaluate_question(question, results, KeywordJudge(), weights)
    keyword_score = evaluate_question(
        question, results, KeywordJudge(), ScoringWeights(mode="keywords")
    )
    # Default weights put all relevance mass on keyword metrics, so the
    # judgment-based composite differs; with qrels weights they align.
    qrels_weights = ScoringWeights(
        top1=0.0,
        weighted_relevance=0.4,
        keyword_coverage=0.0,
        recall_at_k=0.4,
        ndcg_at_k=0.2,
        mode="qrels",
    )
    both_qrels = evaluate_question(question, results, KeywordJudge(), qrels_weights)
    assert qrels_score.composite != keyword_score.composite
    assert both_qrels.composite == pytest.approx(1.0)
