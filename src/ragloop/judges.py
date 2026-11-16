"""Judge interface: how ragloop scores one retrieval result set.

A judge takes a golden question and the documents a configuration retrieved,
and returns a :class:`Score`. The score carries a confidence value so the
composite scorer can weight cheap judges and model-backed judges differently.
Judges are swappable, and they are benchmarked like any other parameter:
swap the backend, re-run, and let the isolation gate decide whether the swap
actually helps. None of the model-backed backends is a default; each must be
benchmarked against the keyword judge on a public golden set first
(docs/tasks/0001-extraction-roadmap.md, item 7).

Backends:

- :class:`KeywordJudge`: deterministic keyword coverage. Working today, and
  the config default.
- :class:`DecisionModelJudge`: scores with a small decision model served over
  HTTP. Engines: ``d1`` (Liquid d1) and ``jev`` (TypeSafe Jev); both speak
  the same wire contract, and the engine field selects the served model.
- :class:`LLMFallbackJudge`: asks a general-purpose LLM to grade relevance
  when no cheaper judge fits the corpus.

Wire contracts (both served over HTTP, unit-tested with an injected
``httpx`` transport; no live calls in tests):

Decision model: ``POST endpoint`` with
``{"engine": ..., "query": ..., "documents": [{"id", "title", "content",
"score"}]}``. Response JSON: ``{"value": 0.0-1.0, "confidence": 0.0-1.0,
"details": {...} (optional)}``.

LLM fallback: OpenAI-style ``POST endpoint`` with
``{"model": ..., "messages": [...], "temperature": 0}``. The assistant
content must be a JSON object ``{"value": ..., "confidence": ...}`` or a bare
number.

Calibrated confidence: server-provided confidence is clamped to [0, 1].
When a backend does not report one, the client derives it from the distance
to the decision boundary (``max(value, 1 - value)``, i.e. 0.5 when the value
sits exactly on the boundary, 1.0 at the extremes) and records the raw
response in ``Score.details``.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from ragloop.golden_set import GoldenQuestion

DECISION_MODEL_ENGINES = ("d1", "jev")
DEFAULT_TIMEOUT_S = 10.0
LLM_SCORING_INSTRUCTIONS = (
    "You grade how well retrieved documents answer a question. "
    'Respond with a single JSON object: {"value": <relevance between 0.0 and 1.0>, '
    '"confidence": <calibration between 0.0 and 1.0>}.'
)
_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")


class JudgeError(RuntimeError):
    """Raised when a judge backend is misconfigured or a scoring call fails."""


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


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise JudgeError(f"expected a number, got {value!r}") from exc
    return min(1.0, max(0.0, number))


def _boundary_confidence(value: float) -> float:
    """Calibrated confidence fallback: distance to the 0.5 decision boundary."""
    return max(value, 1.0 - value)


def _doc_payload(doc: RetrievedDoc) -> dict[str, Any]:
    return {"id": doc.id, "title": doc.title, "content": doc.content, "score": doc.score}


def _score_from_response(data: Any, source: str) -> Score:
    """Build a Score from a backend response with calibrated confidence."""
    if not isinstance(data, Mapping):
        raise JudgeError(f"{source} response must be a JSON object, got {type(data).__name__}")
    raw_value = data.get("value")
    value = _clamp01(raw_value)
    raw_confidence = data.get("confidence")
    if raw_confidence is None:
        confidence = _boundary_confidence(value)
    else:
        confidence = _clamp01(raw_confidence)
    details: dict[str, Any] = {"source": source, "raw_value": raw_value}
    if raw_confidence is not None:
        details["raw_confidence"] = raw_confidence
    if "details" in data:
        details["backend"] = data["details"]
    return Score(value=value, confidence=confidence, details=details)


class _HttpPostJudge:
    """Shared HTTP plumbing for the model-backed judges.

    ``transport`` is the httpx transport injection point for tests; production
    callers leave it unset and get the default transport.
    """

    def __init__(
        self,
        endpoint: str | None,
        options: dict[str, Any] | None,
        transport: httpx.BaseTransport | None,
    ) -> None:
        self.endpoint = endpoint
        self.options = dict(options or {})
        self._transport = transport

    def post(self, url: str, payload: Mapping[str, Any]) -> Any:
        if self.endpoint is None:
            raise JudgeError(f"{type(self).__name__} needs an endpoint to score")
        timeout_s = float(self.options.get("timeout_s", DEFAULT_TIMEOUT_S))
        try:
            with httpx.Client(timeout=timeout_s, transport=self._transport) as client:
                response = client.post(url, json=dict(payload))
                response.raise_for_status()
                return response.json()
        except JudgeError:
            raise
        except httpx.HTTPError as exc:
            raise JudgeError(f"{type(self).__name__} request to {url} failed: {exc}") from exc
        except (json.JSONDecodeError, ValueError) as exc:
            raise JudgeError(
                f"{type(self).__name__} response from {url} is not valid JSON"
            ) from exc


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
    """Score with a small decision model served over HTTP.

    Engines: ``d1`` (Liquid d1) and ``jev`` (TypeSafe Jev). Both engines use
    the same wire contract (see the module docstring); the engine field tells
    the server which model to serve. Not a default backend: benchmark against
    the keyword judge on a public golden set before adopting.
    """

    name = "decision_model"

    def __init__(
        self,
        engine: str,
        endpoint: str | None = None,
        options: dict[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if engine not in DECISION_MODEL_ENGINES:
            raise JudgeError(
                f"unknown decision model engine {engine!r}; expected one of "
                f"{DECISION_MODEL_ENGINES}"
            )
        self.engine = engine
        self._http = _HttpPostJudge(endpoint, options, transport)

    @property
    def endpoint(self) -> str | None:
        return self._http.endpoint

    @property
    def options(self) -> dict[str, Any]:
        return self._http.options

    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        if not results:
            return Score(value=0.0, confidence=1.0, details={"reason": "no_results"})
        payload = {
            "engine": self.engine,
            "query": question.query,
            "documents": [_doc_payload(doc) for doc in results],
        }
        data = self._http.post(self.endpoint, payload)
        return _score_from_response(data, source=f"decision_model:{self.engine}")


class LLMFallbackJudge(Judge):
    """Ask a general-purpose LLM to grade relevance between 0.0 and 1.0.

    Intended as the fallback when no keyword or decision-model judge fits the
    corpus. Speaks an OpenAI-style chat completions contract (see the module
    docstring). Not a default backend: benchmark against the keyword judge on
    a public golden set before adopting.
    """

    name = "llm_fallback"

    def __init__(
        self,
        model: str,
        endpoint: str | None = None,
        options: dict[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._http = _HttpPostJudge(endpoint, options, transport)

    @property
    def endpoint(self) -> str | None:
        return self._http.endpoint

    @property
    def options(self) -> dict[str, Any]:
        return self._http.options

    def score(self, question: GoldenQuestion, results: Sequence[RetrievedDoc]) -> Score:
        if not results:
            return Score(value=0.0, confidence=1.0, details={"reason": "no_results"})
        max_doc_chars = int(self.options.get("max_doc_chars", 500))
        documents = "\n\n".join(
            f"[{index + 1}] id={doc.id} title={doc.title}\n{doc.content[:max_doc_chars]}"
            for index, doc in enumerate(results)
        )
        user_content = f"Question: {question.query}\n\nRetrieved documents:\n{documents}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": LLM_SCORING_INSTRUCTIONS},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.options.get("temperature", 0.0),
        }
        data = self._http.post(self.endpoint, payload)
        content = self._extract_content(data)
        value, confidence = self._parse_content(content)
        return Score(
            value=value,
            confidence=confidence,
            details={"source": f"llm_fallback:{self.model}", "raw_content": content},
        )

    @staticmethod
    def _extract_content(data: Any) -> str:
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise JudgeError(
                "LLMFallbackJudge response is missing choices[0].message.content"
            ) from exc
        if not isinstance(content, str):
            raise JudgeError("LLMFallbackJudge response content must be a string")
        return content

    @classmethod
    def _parse_content(cls, content: str) -> tuple[float, float]:
        """Parse value and confidence from assistant content.

        Accepts a JSON object with ``value`` (and optional ``confidence``) or
        a bare number; confidence falls back to boundary-distance calibration
        when the model does not report one.
        """
        stripped = content.strip()
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict) and "value" in parsed:
                value = _clamp01(parsed["value"])
                raw_confidence = parsed.get("confidence")
                if raw_confidence is None:
                    return value, _boundary_confidence(value)
                return value, _clamp01(raw_confidence)
        match = _NUMBER_PATTERN.search(stripped)
        if match is None:
            raise JudgeError(
                f"LLMFallbackJudge content is not a JSON object with 'value' or a number: "
                f"{stripped[:120]!r}"
            )
        value = _clamp01(match.group(0))
        return value, _boundary_confidence(value)


def build_judge(backend: str, options: Mapping[str, Any] | None = None) -> Judge:
    """Build the judge backend named by a judge config.

    ``keyword`` takes no options. ``decision_model`` accepts
    ``engine`` (default ``d1``) and ``endpoint``. ``llm_fallback`` requires
    ``model`` and accepts ``endpoint``. Remaining options pass through to the
    backend.
    """
    options = dict(options or {})
    if backend == "keyword":
        return KeywordJudge()
    if backend == "decision_model":
        return DecisionModelJudge(
            engine=str(options.get("engine", "d1")),
            endpoint=options.get("endpoint"),
            options=options,
        )
    if backend == "llm_fallback":
        model = options.get("model")
        if not model:
            raise JudgeError("llm_fallback judge needs judge.options.model in the config")
        return LLMFallbackJudge(model=str(model), endpoint=options.get("endpoint"), options=options)
    raise JudgeError(f"unknown judge backend {backend!r}")
