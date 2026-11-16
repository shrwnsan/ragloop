"""ragloop: autonomous tuning of RAG retrieval configurations.

ragloop proposes changes to retrieval parameters, re-scores a golden question
set after each change, and keeps a change only when the candidate beats the
baseline in an isolated A/B re-test. Every outcome lands in an append-only
ledger.
"""

from ragloop.config import ConfigError, IsolationConfig, JudgeConfig, RagloopConfig, load_config
from ragloop.eval import (
    CannedSearchAdapter,
    EvalReport,
    GoldenSetEvaluator,
    QueryOutcome,
    SearchAdapter,
    build_eval_fn,
    canned_adapter_from_questions,
    eval_summary_fn,
)
from ragloop.golden_set import GoldenQuestion, GoldenSet, GoldenSetError, load_golden_set
from ragloop.judges import (
    DecisionModelJudge,
    Judge,
    JudgeError,
    KeywordJudge,
    LLMFallbackJudge,
    RetrievedDoc,
    Score,
    build_judge,
)
from ragloop.ledger import (
    CompareResult,
    Ledger,
    LedgerError,
    SnapshotError,
    compare_records,
    read_snapshot,
    replay_kept,
    run_score,
    snapshot_from_records,
    write_snapshot,
)
from ragloop.qdrant_adapter import (
    QdrantSearchAdapter,
    QdrantSearchError,
    QueryPlan,
    SearchConfigError,
    SearchParams,
    search_params_from_config,
)
from ragloop.runner import (
    IsolationEvidence,
    Proposal,
    Runner,
    run_isolation_gate,
    seeded_split,
)
from ragloop.scoring import (
    QuestionScore,
    ScoringWeights,
    ScoringWeightsError,
    composite_score,
    evaluate_question,
    keyword_coverage,
    ndcg_at_k,
    position_weighted_relevance,
    recall_at_k,
    top1_score,
)

__version__ = "0.1.0"

__all__ = [
    "CannedSearchAdapter",
    "CompareResult",
    "ConfigError",
    "DecisionModelJudge",
    "EvalReport",
    "GoldenQuestion",
    "GoldenSet",
    "GoldenSetError",
    "GoldenSetEvaluator",
    "IsolationConfig",
    "IsolationEvidence",
    "Judge",
    "JudgeConfig",
    "JudgeError",
    "KeywordJudge",
    "LLMFallbackJudge",
    "Ledger",
    "LedgerError",
    "Proposal",
    "QueryOutcome",
    "QueryPlan",
    "QdrantSearchAdapter",
    "QdrantSearchError",
    "QuestionScore",
    "RagloopConfig",
    "RetrievedDoc",
    "Runner",
    "Score",
    "SearchAdapter",
    "SearchConfigError",
    "SearchParams",
    "ScoringWeights",
    "ScoringWeightsError",
    "SnapshotError",
    "build_eval_fn",
    "build_judge",
    "canned_adapter_from_questions",
    "compare_records",
    "composite_score",
    "eval_summary_fn",
    "evaluate_question",
    "keyword_coverage",
    "load_config",
    "load_golden_set",
    "ndcg_at_k",
    "position_weighted_relevance",
    "read_snapshot",
    "recall_at_k",
    "replay_kept",
    "run_isolation_gate",
    "run_score",
    "search_params_from_config",
    "seeded_split",
    "snapshot_from_records",
    "top1_score",
    "write_snapshot",
]
