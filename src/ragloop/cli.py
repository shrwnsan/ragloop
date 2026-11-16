"""Command line entry point: ``ragloop init``, ``ragloop run``, ``ragloop report``.

``run`` validates the config and the golden set, then reports that a live run
needs a reachable Qdrant; pass ``--dry-run`` to execute the full isolation
loop against canned in-memory results (no Qdrant). ``report`` summarizes a
ledger, writes baseline snapshots (``--snapshot``), and compares a ledger
against one (``--compare``), failing on a relevance regression above the
configured threshold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from ragloop import __version__
from ragloop.config import ConfigError, RagloopConfig, config_template, load_config
from ragloop.eval import build_eval_fn, canned_adapter_from_questions, eval_summary_fn
from ragloop.golden_set import GoldenSetError, load_golden_set
from ragloop.judges import JudgeError, build_judge
from ragloop.ledger import (
    DEFAULT_REGRESSION_THRESHOLD,
    CompareResult,
    Ledger,
    LedgerError,
    SnapshotError,
    compare_records,
    read_snapshot,
    replay_kept,
    snapshot_from_records,
    write_snapshot,
)
from ragloop.runner import Runner, RunnerError

console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ragloop",
        description="Autonomous RAG retrieval tuning with isolation-verified improvements",
    )
    parser.add_argument("--version", action="version", version=f"ragloop {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init = subparsers.add_parser("init", help="write a starter ragloop.yaml config")
    init.add_argument(
        "--path", default="ragloop.yaml", help="where to write the config (default: ragloop.yaml)"
    )
    init.add_argument("--force", action="store_true", help="overwrite an existing config")

    run = subparsers.add_parser("run", help="validate a config and start the tuning loop")
    run.add_argument(
        "--config", default="ragloop.yaml", help="config file to run (default: ragloop.yaml)"
    )
    run.add_argument(
        "--ledger", default="ledger.jsonl", help="ledger file to append to (default: ledger.jsonl)"
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "execute the full isolation loop against canned in-memory results "
            "(no Qdrant); canned retrieval responds to top_k only"
        ),
    )

    report = subparsers.add_parser("report", help="summarize a results ledger")
    report.add_argument(
        "--ledger", default="ledger.jsonl", help="ledger file to read (default: ledger.jsonl)"
    )
    compare_group = report.add_mutually_exclusive_group()
    compare_group.add_argument(
        "--snapshot",
        default=None,
        metavar="PATH",
        help="write a baseline snapshot JSON distilled from this ledger",
    )
    compare_group.add_argument(
        "--compare",
        default=None,
        metavar="PATH",
        help="baseline snapshot JSON to compare this ledger against",
    )
    report.add_argument(
        "--regression-threshold",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLD,
        help="max relative relevance drop before compare fails (default: 0.02)",
    )

    return parser


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        console.print(f"[yellow]{path} already exists; pass --force to overwrite[/yellow]")
        return 1
    path.write_text(config_template(), encoding="utf-8")
    console.print(
        f"Wrote {path}. Set 'collection' to your Qdrant collection, then edit the search space."
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    try:
        config = load_config(args.config)
    except ConfigError as exc:
        console.print(f"[red]Config error:[/red] {exc}")
        return 1

    golden_path = Path(config.golden_set)
    if not golden_path.is_absolute():
        golden_path = Path(args.config).parent / golden_path
    try:
        questions = load_golden_set(golden_path)
    except GoldenSetError as exc:
        console.print(f"[red]Golden set error:[/red] {exc}")
        return 1

    console.print(
        f"Config {args.config} is valid: {len(questions)} golden questions, "
        f"judge '{config.judge.backend}', isolation mode '{config.isolation.mode}'."
    )
    if args.dry_run:
        return run_dry(config, questions, args)
    console.print(
        "[yellow]Live retrieval execution is not wired yet; the loop needs a reachable "
        f"Qdrant at {config.qdrant_url}. Pass --dry-run to exercise the loop on "
        "canned results without Qdrant.[/yellow]"
    )
    return 2


def run_dry(config: RagloopConfig, questions, args: argparse.Namespace) -> int:
    """Execute the full loop end to end on canned results (no Qdrant)."""
    try:
        judge = build_judge(config.judge.backend, config.judge.options)
        search = canned_adapter_from_questions(questions)
        evaluator = build_eval_fn(search, judge, weights=config.scoring)
        runner = Runner(
            config,
            evaluator,
            questions,
            Ledger(args.ledger),
            eval_summary_fn=eval_summary_fn(evaluator),
        )
        summary = runner.run()
    except (JudgeError, RunnerError) as exc:
        console.print(f"[red]Dry-run error:[/red] {exc}")
        return 1
    console.print(
        f"Dry run complete: {summary['experiments']} experiments, "
        f"{summary['kept']} kept. Final config: {summary['final_config']}"
    )
    console.print(f"Ledger written to {summary['ledger']}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    ledger = Ledger(args.ledger)
    try:
        records: list[dict[str, Any]] = ledger.read_all()
    except LedgerError as exc:
        console.print(f"[red]Ledger error:[/red] {exc}")
        return 1

    if args.snapshot:
        snapshot = snapshot_from_records(records, source=str(args.ledger))
        write_snapshot(args.snapshot, snapshot)
        console.print(
            f"Baseline snapshot written to {args.snapshot}: "
            f"score {snapshot['score']}, {snapshot['experiments']} experiments, "
            f"{snapshot['kept']} kept."
        )
        return 0

    if args.compare:
        try:
            snapshot = read_snapshot(args.compare)
            result = compare_records(records, snapshot, threshold=args.regression_threshold)
        except (LedgerError, SnapshotError) as exc:
            console.print(f"[red]Compare error:[/red] {exc}")
            return 1
        return print_compare(result)

    return print_summary(args, records)


def print_compare(result: CompareResult) -> int:
    """Print a snapshot comparison and return the process exit code."""
    direction = "regression" if result.relative_change > 0 else "improvement"
    console.print(
        f"Baseline score {result.baseline_score:.4f}, current score "
        f"{result.current_score:.4f}: relative {direction} "
        f"{abs(result.relative_change) * 100:.2f}% (threshold "
        f"{result.threshold * 100:.2f}%)"
    )
    if result.regressed:
        console.print("[red]FAIL:[/red] relevance regression exceeds the threshold.")
        return 1
    console.print("[green]PASS:[/green] no relevance regression above the threshold.")
    return 0


def print_summary(args: argparse.Namespace, records: list[dict[str, Any]]) -> int:
    if not records:
        console.print(f"No records in {args.ledger}. Run `ragloop run` first.")
        return 0

    kept = [r for r in records if r.get("verdict") == "kept"]
    console.print(
        f"Ledger {args.ledger}: {len(records)} experiments, "
        f"{len(kept)} kept, {len(records) - len(kept)} rejected."
    )
    if kept:
        tuned = replay_kept(kept, {})
        console.print("Values set by kept changes:")
        for parameter, value in tuned.items():
            console.print(f"  {parameter}: {value}")

    table = Table(title="Recent experiments")
    table.add_column("#", justify="right")
    table.add_column("parameter")
    table.add_column("change")
    table.add_column("baseline", justify="right")
    table.add_column("candidate", justify="right")
    table.add_column("verdict")
    for record in records[-10:]:
        table.add_row(
            str(record.get("experiment_id")),
            str(record.get("parameter")),
            f"{record.get('old_value')} -> {record.get('new_value')}",
            str(record.get("baseline_score")),
            str(record.get("candidate_score")),
            str(record.get("verdict")),
        )
    console.print(table)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Console entry point. Returns the process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "init":
        return cmd_init(args)
    if args.command == "run":
        return cmd_run(args)
    return cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
