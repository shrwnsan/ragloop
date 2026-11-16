"""Append-only results ledger.

One JSON object per line (JSONL). The runner appends a record for every
experiment, kept or rejected, so the history shows both what worked and what
the isolation gate caught. A record carries the config diff, the score pair
from the first pass, the verdict, and the full isolation evidence.

Required record keys: ``experiment_id``, ``timestamp``, ``parameter``,
``verdict``, ``isolation``. ``verdict`` is ``kept`` or ``rejected``.

Baseline snapshots and compare mode
(docs/tasks/0001-extraction-roadmap.md, item 5): :func:`snapshot_from_records`
distills a ledger into a baseline snapshot (JSON), and
:func:`compare_records` checks a current ledger against such a snapshot,
failing on a relative relevance regression above the configured threshold
(default 2 percent, matching the reference).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LEDGER_SCHEMA_VERSION = 1
SNAPSHOT_SCHEMA_VERSION = 1
SNAPSHOT_KIND = "ragloop_baseline_snapshot"
DEFAULT_REGRESSION_THRESHOLD = 0.02

REQUIRED_KEYS = ("experiment_id", "timestamp", "parameter", "verdict", "isolation")
VALID_VERDICTS = ("kept", "rejected")


class LedgerError(ValueError):
    """Raised on append with missing keys, or when a ledger line is malformed."""


class SnapshotError(ValueError):
    """Raised when a baseline snapshot file is missing, malformed, or unusable."""


class Ledger:
    """Append-only JSONL file of experiment records."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, record: Mapping[str, Any]) -> None:
        """Validate and append one record as a single JSON line."""
        _validate_record(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, default=str)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        """Read every record. Returns an empty list when the file does not exist."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise LedgerError(f"{self.path}:{line_number} is not valid JSON") from exc
        return records


def _validate_record(record: Mapping[str, Any]) -> None:
    missing = [key for key in REQUIRED_KEYS if key not in record]
    if missing:
        raise LedgerError(f"record is missing required keys: {', '.join(missing)}")
    if record["verdict"] not in VALID_VERDICTS:
        raise LedgerError(f"verdict must be one of {VALID_VERDICTS}, got {record['verdict']!r}")


def replay_kept(
    records: Sequence[Mapping[str, Any]], initial_config: Mapping[str, Any]
) -> dict[str, Any]:
    """Rebuild a config by applying kept changes in ledger order.

    Rejected records are skipped, so replaying a full ledger from the baseline
    config reproduces the config the loop ended with.
    """
    config = dict(initial_config)
    for record in records:
        if record.get("verdict") == "kept":
            config[record["parameter"]] = record.get("new_value")
    return config


def run_score(records: Sequence[Mapping[str, Any]]) -> float | None:
    """The score a ledger's configuration has reached, for snapshot compare.

    The last kept record's candidate score (the verified score of the final
    chained config), or the first record's baseline score when nothing was
    ever kept. ``None`` when there are no scored records.
    """
    kept = [r for r in records if r.get("verdict") == "kept"]
    if kept:
        return _as_optional_float(kept[-1].get("candidate_score"))
    if records:
        return _as_optional_float(records[0].get("baseline_score"))
    return None


def _as_optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def snapshot_from_records(records: Sequence[Mapping[str, Any]], source: str = "") -> dict[str, Any]:
    """Distill a ledger into a baseline snapshot dict for later comparison."""
    kept = [r for r in records if r.get("verdict") == "kept"]
    return {
        "kind": SNAPSHOT_KIND,
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "score": run_score(records),
        "experiments": len(records),
        "kept": len(kept),
        "config": replay_kept(kept, {}),
        "source": source,
    }


def write_snapshot(path: str | Path, snapshot: Mapping[str, Any]) -> None:
    """Write a baseline snapshot as JSON."""
    snapshot_path = Path(path)
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot_path.write_text(json.dumps(dict(snapshot), sort_keys=True), encoding="utf-8")


def read_snapshot(path: str | Path) -> dict[str, Any]:
    """Read and validate a baseline snapshot written by :func:`write_snapshot`."""
    snapshot_path = Path(path)
    if not snapshot_path.exists():
        raise SnapshotError(f"baseline snapshot file not found: {snapshot_path}")
    try:
        data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SnapshotError(f"{snapshot_path} is not valid JSON") from exc
    if not isinstance(data, dict) or data.get("kind") != SNAPSHOT_KIND:
        raise SnapshotError(f"{snapshot_path} is not a ragloop baseline snapshot")
    return data


@dataclass(frozen=True)
class CompareResult:
    """Outcome of comparing a current ledger against a baseline snapshot."""

    baseline_score: float
    current_score: float
    relative_change: float
    threshold: float

    @property
    def regressed(self) -> bool:
        """True when relevance dropped by more than the threshold."""
        return self.relative_change > self.threshold


def compare_records(
    records: Sequence[Mapping[str, Any]],
    baseline_snapshot: Mapping[str, Any],
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> CompareResult:
    """Compare a current ledger's score against a baseline snapshot.

    The regression is the relative drop ``(baseline - current) / baseline``;
    the comparison fails when it exceeds ``threshold`` (default 0.02, the
    reference's 2 percent). The baseline score must be positive so the
    relative change is defined.
    """
    baseline = _as_optional_float(baseline_snapshot.get("score"))
    if baseline is None:
        raise SnapshotError("baseline snapshot has no score; was it taken from an empty ledger?")
    if baseline <= 0:
        raise SnapshotError(
            f"baseline score must be positive to compute a relative regression, got {baseline}"
        )
    current = run_score(records)
    if current is None:
        raise SnapshotError("current ledger has no scored records to compare")
    relative_change = (baseline - current) / baseline
    return CompareResult(
        baseline_score=baseline,
        current_score=current,
        relative_change=relative_change,
        threshold=threshold,
    )
