"""Append-only results ledger.

One JSON object per line (JSONL). The runner appends a record for every
experiment, kept or rejected, so the history shows both what worked and what
the isolation gate caught. A record carries the config diff, the score pair
from the first pass, the verdict, and the full isolation evidence.

Required record keys: ``experiment_id``, ``timestamp``, ``parameter``,
``verdict``, ``isolation``. ``verdict`` is ``kept`` or ``rejected``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

LEDGER_SCHEMA_VERSION = 1

REQUIRED_KEYS = ("experiment_id", "timestamp", "parameter", "verdict", "isolation")
VALID_VERDICTS = ("kept", "rejected")


class LedgerError(ValueError):
    """Raised on append with missing keys, or when a ledger line is malformed."""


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
