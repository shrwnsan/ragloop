"""Command line entry point: ``ragloop init``, ``ragloop run``, ``ragloop report``,
``ragloop index``, ``ragloop beir-golden``.

``run`` validates the config and the golden set. Pass ``--dry-run`` to
execute the full isolation loop against canned in-memory results (no
Qdrant). A live run needs a reachable Qdrant and an ``embed`` section in the
config (client-side BGE-M3 dense + sparse query vectors; see
:mod:`ragloop.local_models`); optional ``reranker`` sections register
CPU-side cross-encoders for rerank configs.

``index`` seeds a Qdrant collection from a BEIR corpus (JSONL or parquet,
local file or Hugging Face repo id) with idempotent upserts.
``beir-golden`` converts BEIR queries + qrels into a golden_set.yaml for the
qrels scoring mode. ``report`` summarizes a ledger, writes baseline
snapshots (``--snapshot``), and compares a ledger against one (``--compare``),
failing on a relevance regression above the configured threshold.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.table import Table

from ragloop import __version__
from ragloop.beir import (
    DEFAULT_CACHE_DIR,
    BeirDownloader,
    BeirError,
    golden_entries,
    load_beir_files,
    resolve_repo_files,
)
from ragloop.config import ConfigError, RagloopConfig, config_template, load_config
from ragloop.eval import build_eval_fn, canned_adapter_from_questions, eval_summary_fn
from ragloop.golden_set import GoldenSetError, load_golden_set
from ragloop.indexer import IndexerError, count_points, index_corpus, make_embedder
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
from ragloop.local_models import ModelBackendError, build_rerankers
from ragloop.qdrant_adapter import QdrantSearchAdapter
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

    index = subparsers.add_parser(
        "index", help="embed a BEIR corpus and upsert it to a Qdrant collection"
    )
    index.add_argument("--repo", default=None, help="Hugging Face dataset repo id (BEIR layout)")
    index.add_argument(
        "--corpus",
        default=None,
        help="local corpus file (JSONL, .jsonl.gz, or parquet); overrides --repo corpus",
    )
    index.add_argument("--collection", required=True, help="Qdrant collection to seed")
    index.add_argument("--qdrant-url", default="http://localhost:6333")
    index.add_argument("--model", default="BAAI/bge-m3", help="BGE-M3 checkpoint")
    index.add_argument("--device", default="auto", help="cpu, mps, cuda, or auto (default)")
    index.add_argument("--batch-size", type=int, default=16, help="embed batch size (default: 16)")
    index.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="dataset download cache")
    index.add_argument(
        "--rebuild",
        action="store_true",
        help="re-embed everything even if the collection already holds points",
    )

    golden = subparsers.add_parser(
        "beir-golden", help="convert BEIR queries + qrels into a golden_set.yaml"
    )
    golden.add_argument("--repo", required=True, help="Hugging Face dataset repo id (BEIR layout)")
    golden.add_argument(
        "--split", default="test", help="qrels split name inside the repo (default: test)"
    )
    golden.add_argument("--output", required=True, help="golden set YAML file to write")
    golden.add_argument(
        "--sample", type=int, default=None, help="keep this many judged queries (deterministic)"
    )
    golden.add_argument("--seed", type=int, default=0, help="sample seed (default: 0)")
    golden.add_argument(
        "--category", default="beir", help="expected.category for every entry (default: beir)"
    )
    golden.add_argument(
        "--cache-dir", default=str(DEFAULT_CACHE_DIR), help="dataset download cache"
    )

    return parser


GOLDEN_EXAMPLE = '''\
- id: q-001
  query: "how do I set retention targets?"
  expected:
    keywords: ["retention", "cohort"]
- id: q-002
  query: "what makes onboarding stick?"
  expected:
    keywords: ["onboarding", "activation"]
'''


def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        console.print(f"[yellow]{path} already exists; pass --force to overwrite[/yellow]")
        return 1
    path.write_text(config_template(), encoding="utf-8")
    console.print(
        f"Wrote {path}. Set 'collection' to your Qdrant collection, then edit the search space."
    )
    golden = path.parent / "golden_set.yaml"
    if golden.exists():
        console.print(f"[yellow]{golden} already exists; left unchanged[/yellow]")
    else:
        golden.write_text(GOLDEN_EXAMPLE, encoding="utf-8")
        console.print(f"Wrote {golden} with two starter questions. Replace them with your own.")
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
    if config.embed is None:
        console.print(
            "[red]Live run error:[/red] the config has no 'embed' section; a live run "
            "embeds queries client-side with BGE-M3 (dense + sparse). Add an embed "
            "section (and 'uv sync --extra embed'), or pass --dry-run to exercise "
            "the loop on canned results without Qdrant."
        )
        return 1
    return run_live(config, questions, args)


def run_dry(config: RagloopConfig, questions, args: argparse.Namespace) -> int:
    """Execute the full loop end to end on canned results (no Qdrant)."""
    try:
        judge = build_judge(config.judge.backend, config.judge.options)
        search = canned_adapter_from_questions(questions)
        return run_loop(config, questions, args, search, judge, label="Dry run")
    except (JudgeError, RunnerError) as exc:
        console.print(f"[red]Dry-run error:[/red] {exc}")
        return 1


def run_live(config: RagloopConfig, questions, args: argparse.Namespace) -> int:
    """Execute the loop against a live Qdrant collection.

    Needs the ``embed`` config section (client-side BGE-M3 query vectors) or
    server-side models; a reachable Qdrant; and, when the search space uses
    rerank, registered cross-encoder rerankers via the ``reranker`` section.
    """
    from qdrant_client import QdrantClient

    try:
        client = QdrantClient(url=config.qdrant_url, timeout=10)
        collections = {info.name for info in client.get_collections().collections}
    except Exception as exc:
        console.print(f"[red]Qdrant error:[/red] cannot reach Qdrant at {config.qdrant_url}: {exc}")
        return 1
    if config.collection not in collections:
        console.print(
            f"[red]Qdrant error:[/red] collection {config.collection!r} does not exist "
            f"at {config.qdrant_url}; seed it with `ragloop index` first"
        )
        return 1

    try:
        search = build_live_adapter(config)
        judge = build_judge(config.judge.backend, config.judge.options)
    except (ModelBackendError, ValueError) as exc:
        console.print(f"[red]Live run error:[/red] {exc}")
        return 1
    console.print(
        f"Live run: collection '{config.collection}' at {config.qdrant_url}, "
        f"{len(questions)} golden questions, scoring mode '{config.scoring.mode}'."
    )
    try:
        return run_loop(config, questions, args, search, judge, label="Live run")
    except (JudgeError, RunnerError) as exc:
        console.print(f"[red]Live run error:[/red] {exc}")
        return 1


def build_live_adapter(config: RagloopConfig) -> QdrantSearchAdapter:
    """Build the search adapter for a live run from the config's model sections."""
    embed = None
    sparse_embed = None
    if config.embed is not None:
        from ragloop.local_models import M3Embedder

        embedder = M3Embedder(model=config.embed.model, device=config.embed.device)
        embed = embedder.dense
        sparse_embed = embedder.sparse
    rerankers = {}
    if config.reranker is not None:
        rerankers = build_rerankers(
            config.reranker.models,
            device=config.reranker.device,
            batch_size=config.reranker.batch_size,
        )
    return QdrantSearchAdapter(
        config.collection,
        qdrant_url=config.qdrant_url,
        embed=embed,
        sparse_embed=sparse_embed,
        rerankers=rerankers,
    )


def run_loop(config, questions, args, search, judge, label: str = "Run") -> int:
    """Shared loop execution for dry and live runs."""
    evaluator = build_eval_fn(search, judge, weights=config.scoring)
    runner = Runner(
        config,
        evaluator,
        questions,
        Ledger(args.ledger),
        eval_summary_fn=eval_summary_fn(evaluator),
    )
    summary = runner.run()
    console.print(
        f"{label} complete: {summary['experiments']} experiments, "
        f"{summary['kept']} kept. Final config: {summary['final_config']}"
    )
    console.print(f"Ledger written to {summary['ledger']}")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    """Seed a collection from a BEIR corpus (idempotent upserts)."""
    if not args.repo and not args.corpus:
        console.print("[red]Index error:[/red] pass --repo or --corpus")
        return 1
    from ragloop.beir import load_corpus

    try:
        embedder = make_embedder(args.model, args.device, args.batch_size)
        if args.corpus:
            docs = load_corpus(args.corpus)
        else:
            downloader = BeirDownloader(args.cache_dir)
            files = resolve_repo_files(args.repo)
            corpus_repo, corpus_path = files.corpus[0]
            docs = load_corpus(downloader.fetch(corpus_repo, corpus_path))
    except (BeirError, IndexerError) as exc:
        console.print(f"[red]Index error:[/red] {exc}")
        return 1
    from qdrant_client import QdrantClient

    client = QdrantClient(url=args.qdrant_url, timeout=300.0)

    console.print(
        f"Indexing {len(docs)} passages into '{args.collection}' at {args.qdrant_url} "
        f"({args.model} on {args.device}, batch {args.batch_size})"
    )

    def on_batch(indexed: int, batch: int) -> None:
        console.print(f"  {indexed}/{len(docs)} embedded+upserted (last batch {batch})")

    try:

        def fresh_upsert_client():
            """Fresh connection per upsert attempt (see index_corpus docstring)."""
            return QdrantClient(url=args.qdrant_url, timeout=300.0)

        count = index_corpus(
            docs,
            embedder,
            client,
            args.collection,
            dataset=args.repo or args.collection,
            batch_size=args.batch_size,
            on_batch=on_batch,
            upsert_client_factory=fresh_upsert_client,
            rebuild=args.rebuild,
        )
        final = count_points(client, args.collection)
    except (IndexerError, ModelBackendError) as exc:
        console.print(f"[red]Index error:[/red] {exc}")
        return 1
    console.print(f"[green]Done:[/green] upserted {count} points; collection holds {final}.")
    return 0


def cmd_beir_golden(args: argparse.Namespace) -> int:
    """Convert BEIR queries + qrels into a golden_set.yaml (qrels scoring mode)."""
    try:
        downloader = BeirDownloader(args.cache_dir)
        files = resolve_repo_files(args.repo, split=args.split)
        _, queries, qrels = load_beir_files(downloader, files)
        entries = golden_entries(
            queries,
            qrels,
            category=args.category,
            sample=args.sample,
            seed=args.seed,
        )
    except BeirError as exc:
        console.print(f"[red]Beir error:[/red] {exc}")
        return 1
    if not entries:
        console.print("[red]Beir error:[/red] no judged queries matched")
        return 1
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Golden set generated from BEIR qrels. Every entry scores from its 'qrels'\n"
        "# (recall@k / nDCG@k document judgments); the keyword judge is bypassed, so\n"
        "# entries carry no keywords. Generate with:\n"
        f"#   ragloop beir-golden --repo {args.repo} --split {args.split}"
        + (f" --sample {args.sample} --seed {args.seed}" if args.sample else "")
        + "\n"
    )
    output.write_text(
        header + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    console.print(f"[green]Wrote {output}:[/green] {len(entries)} judged queries.")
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
    if args.command == "index":
        return cmd_index(args)
    if args.command == "beir-golden":
        return cmd_beir_golden(args)
    return cmd_report(args)


if __name__ == "__main__":
    sys.exit(main())
