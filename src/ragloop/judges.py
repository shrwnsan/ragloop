"""Judge interface: how ragloop scores one retrieval result set.

A judge takes a golden question and the documents a configuration retrieved,
and returns a :class:`Score`. The score carries a confidence value so the
composite scorer can weight cheap judges and model-backed judges differently
once the model backends land. Judges are swappable, and they are benchmarked
like any other parameter: swap the backend, re-run, and let the isolation
gate decide whether the swap actually helps.

Backends and their status:

- :class:`KeywordJudge`: deterministic keyword coverage. Working today.
- :class:`DecisionModelJudge`: scores with a small decision model. Liquid d1
  and TypeSafe Jev are the planned engines. Stub.
- :class:`LLMFallbackJudge`: asks a general-purpose LLM to grade relevance
  when no cheaper judge fits the corpus. Stub.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ragloop.golden_set import GoldenQuestion

ROADMAP_REF = "docs/tasks/0001-extraction-roadmap.md"


@dataclass(frozen=True)
class RetrievedDoc:
    """One retrieved document, as passed to judges."""

    id: str
    title: str = ""
    content: str = ""
    score: float = 0.0


@dataclass(frozen=True)
class Score:
    """A judge's verdict for one question.

    ``value`` is 0.0 to 1.0. ``confidence`` is the judge's own trust in the
    value, also 0.0 to 1.0; deterministic judges return 1.0.
    """

    value: float
    confidence: float
    details: dict[str, Any] = field(default_factory=dict)


class Judge(ABC):
    """Interface every scoring backend implements."""

    name: str = "judge"

    @abstractmethod
    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        """Score the retrieved results against one golden question."""


class KeywordJudge(Judge):
    """Fraction of the question's expected keywords present in the results.

    Deterministic and free, with no service dependency. Matching is a
    lowercase substring check over the concatenated titles and content of
    all retrieved documents.
    """

    name = "keyword"

    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        text = " ".join(f"{doc.title} {doc.content}" for doc in results).lower()
        found = [kw for kw in question.keywords if kw.lower() in text]
        missing = [kw for kw in question.keywords if kw.lower() not in text]
        value = len(found) / len(question.keywords) if question.keywords else 0.0
        return Score(
            value=value,
            confidence=1.0 if question.keywords else 0.0,
            details={"found": found, "missing": missing},
        )


class DecisionModelJudge(Judge):
    """Score with a small decision model. Planned engines: Liquid d1, TypeSafe Jev.

    TODO: implement scoring calls and confidence estimation when the backend
    integration lands. Tracked in the extraction roadmap.
    """

    name = "decision_model"

    def __init__(self, engine: str, options: dict[str, Any] | None = None) -> None:
        self.engine = engine
        self.options = dict(options or {})

    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        raise NotImplementedError(
            f"DecisionModelJudge scoring lands with the backend integration; see {ROADMAP_REF}"
        )


class LLMFallbackJudge(Judge):
    """Ask a general-purpose LLM to grade relevance between 0.0 and 1.0. Stub.

    Intended as the fallback when no keyword or decision-model judge fits the
    corpus.

    TODO: implement the prompt, the request, and confidence parsing. Tracked
    in the extraction roadmap.
    """

    name = "llm_fallback"

    def __init__(
        self,
        model: str,
        endpoint: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.endpoint = endpoint
        self.options = dict(options or {})

    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        raise NotImplementedError(
            f"LLMFallbackJudge scoring lands with the backend integration; see {ROADMAP_REF}"
        )
