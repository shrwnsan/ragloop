"""ragloop: autonomous tuning of RAG retrieval configurations.

ragloop proposes changes to retrieval parameters, re-scores a golden question
set after each change, and keeps a change only when the candidate beats the
baseline in an isolated A/B re-test. Every outcome lands in an append-only
ledger.
"""

from ragloop.config import ConfigError, IsolationConfig, JudgeConfig, RagloopConfig, load_config
from ragloop.golden_set import GoldenQuestion, GoldenSet, GoldenSetError, load_golden_set
from ragloop.judges import KeywordJudge, RetrievedDoc, Score
from ragloop.ledger import Ledger, LedgerError, replay_kept
from ragloop.runner import (
    IsolationEvidence,
    Proposal,
    Runner,
    run_isolation_gate,
    seeded_split,
)

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "GoldenQuestion",
    "GoldenSet",
    "GoldenSetError",
    "IsolationConfig",
    "IsolationEvidence",
    "JudgeConfig",
    "KeywordJudge",
    "Ledger",
    "LedgerError",
    "Proposal",
    "RagloopConfig",
    "RetrievedDoc",
    "Runner",
    "Score",
    "load_config",
    "load_golden_set",
    "replay_kept",
    "run_isolation_gate",
    "seeded_split",
]
