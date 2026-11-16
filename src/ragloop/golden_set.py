"""Golden question set: the fixed benchmark every configuration is scored on.

Each entry in the set looks like this::

    {
        "id": "q-001",
        "query": "how do I set retention targets?",
        "expected": {
            "keywords": ["retention", "cohort"],
            "category": "metrics",
            "difficulty": "medium"
        },
        "qrels": {"doc-42": 2}
    }

Only ``id`` and ``query`` are required. ``expected.keywords`` is required as
well, unless the entry carries ``qrels``: qrels-scored entries (recall@k,
nDCG@k from document-id judgments) bypass the keyword judge, so keywords are
meaningless there and may be omitted. ``category`` and ``difficulty`` default
to ``general`` and ``medium``. ``qrels`` maps document ids to relevance
grades and is optional.

Files can be YAML or JSON. :func:`load_golden_set` validates every entry and
raises :class:`GoldenSetError` naming the offending question on the first
problem it finds.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class GoldenSetError(ValueError):
    """Raised when a golden set file is missing, malformed, or fails validation."""


@dataclass(frozen=True)
class GoldenQuestion:
    """One benchmark question with its expected-answer hints.

    ``keywords`` is empty exactly when the question carries ``qrels`` and
    was written without keywords: qrels-scored questions bypass the keyword
    judge, so nothing is lost by omitting them.
    """

    id: str
    query: str
    keywords: tuple[str, ...] = ()
    category: str = "general"
    difficulty: str = "medium"
    qrels: dict[str, int] | None = None


@dataclass(frozen=True)
class GoldenSet:
    """A validated list of golden questions."""

    questions: tuple[GoldenQuestion, ...]
    source: str | None = None

    def __len__(self) -> int:
        return len(self.questions)

    def __iter__(self) -> Iterator[GoldenQuestion]:
        return iter(self.questions)

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(sorted({q.category for q in self.questions}))


def load_golden_set(path: str | Path) -> GoldenSet:
    """Load and validate a golden question set from a YAML or JSON file."""
    golden_path = Path(path)
    if not golden_path.exists():
        raise GoldenSetError(f"golden set file not found: {golden_path}")
    text = golden_path.read_text(encoding="utf-8")
    try:
        # YAML parses JSON too, so one loader covers both formats.
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise GoldenSetError(f"golden set {golden_path} is not valid YAML or JSON") from exc
    return golden_set_from_data(data, source=str(golden_path))


def golden_set_from_data(data: Any, source: str | None = None) -> GoldenSet:
    """Validate parsed golden set data and build a GoldenSet."""
    if not isinstance(data, list) or not data:
        raise GoldenSetError("golden set must be a non-empty list of questions")
    questions = tuple(_parse_question(index, entry) for index, entry in enumerate(data))
    ids = [q.id for q in questions]
    duplicates = sorted({qid for qid in ids if ids.count(qid) > 1})
    if duplicates:
        raise GoldenSetError(f"duplicate question ids: {', '.join(duplicates)}")
    return GoldenSet(questions=questions, source=source)


def _parse_question(index: int, entry: Any) -> GoldenQuestion:
    where = f"question #{index}"
    if not isinstance(entry, dict):
        raise GoldenSetError(f"{where} must be a mapping")

    qid = entry.get("id")
    if not isinstance(qid, str) or not qid.strip():
        raise GoldenSetError(f"{where} needs a non-empty string 'id'")
    where = f"question {qid!r}"

    query = entry.get("query")
    if not isinstance(query, str) or not query.strip():
        raise GoldenSetError(f"{where} needs a non-empty string 'query'")

    expected = entry.get("expected")
    if not isinstance(expected, dict):
        raise GoldenSetError(f"{where} needs an 'expected' mapping")

    qrels = _parse_qrels(where, entry.get("qrels"))

    keywords_raw = expected.get("keywords")
    if keywords_raw is None and qrels is not None:
        # qrels-scored entries bypass the keyword judge, so keywords are optional.
        keywords = ()
    else:
        if (
            not isinstance(keywords_raw, list)
            or not keywords_raw
            or not all(isinstance(kw, str) and kw.strip() for kw in keywords_raw)
        ):
            raise GoldenSetError(
                f"{where} needs a non-empty 'expected.keywords' list of strings "
                "(keywords are optional only when the question carries 'qrels')"
            )
        keywords = tuple(keywords_raw)

    category = expected.get("category", "general")
    difficulty = expected.get("difficulty", "medium")
    if not isinstance(category, str) or not category.strip():
        raise GoldenSetError(f"{where} needs a non-empty string 'expected.category'")
    if not isinstance(difficulty, str) or not difficulty.strip():
        raise GoldenSetError(f"{where} needs a non-empty string 'expected.difficulty'")

    return GoldenQuestion(
        id=qid,
        query=query,
        keywords=tuple(keywords),
        category=category,
        difficulty=difficulty,
        qrels=qrels,
    )


def _parse_qrels(where: str, qrels: Any) -> dict[str, int] | None:
    if qrels is None:
        return None
    if not isinstance(qrels, dict) or not qrels:
        raise GoldenSetError(
            f"{where} has an invalid 'qrels': expected a non-empty mapping of doc id to grade"
        )
    for doc_id, grade in qrels.items():
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise GoldenSetError(f"{where} qrels has a non-string doc id")
        if isinstance(grade, bool) or not isinstance(grade, int) or grade < 0:
            raise GoldenSetError(
                f"{where} qrels grade for {doc_id!r} must be a non-negative integer"
            )
    return dict(qrels)
