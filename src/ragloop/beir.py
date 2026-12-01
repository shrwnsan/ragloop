"""BEIR corpus adapter: load corpora, queries, and qrels; build golden sets.

BEIR (Benchmarking IR) publishes retrieval benchmarks as corpus/query/qrels
triples. Corpora arrive as JSONL or parquet records ``{_id, title, text}``
that are already passage-sized, so indexing is a near-passthrough,
with no markdown parsing and no chunking. Qrels are document-id relevance judgments
(TSV ``query-id corpus-id score``, or parquet with the same columns and an
optional score column), which feed ragloop's qrels scoring mode.

Sources:

- A Hugging Face dataset repo, downloaded over plain HTTPS into a local
  cache (``--cache-dir``, default ``~/.cache/ragloop/beir``). Datasets are
  never vendored into the repository. Two repo layouts are understood:

  - JSONL layout: ``corpus.jsonl[.gz]``, ``queries.jsonl[.gz]``,
    ``qrels/<split>.tsv`` at the repo root or under one subfolder.
  - Parquet layout: ``corpus/corpus-*.parquet``, ``queries/queries-*.parquet``,
    qrels either inside the repo (``qrels/<split>-*.parquet``) or in a
    sibling ``<name>-qrels`` repo (``<split>.tsv``).
- Local files already on disk: pass ``--corpus``/``--queries``/``--qrels``
  paths instead of ``--repo``.

:func:`golden_entries` joins queries with qrels into ragloop golden-set
entries: one entry per judged query, ``qrels`` carrying the doc-id grades.
Queries with no positive grade (nothing relevant judged) are skipped so
recall@k stays defined for every entry; keywords are omitted because
qrels-scored entries bypass the keyword judge.
"""

from __future__ import annotations

import gzip
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ragloop.scoring import RELEVANT_GRADE_THRESHOLD

HUGGINGFACE_BASE = "https://huggingface.co"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "ragloop" / "beir"

CORPUS_JSONL_NAMES = ("corpus.jsonl.gz", "corpus.jsonl")
QUERIES_JSONL_NAMES = ("queries.jsonl.gz", "queries.jsonl")


class BeirError(RuntimeError):
    """Raised when a BEIR dataset cannot be resolved, downloaded, or parsed."""


@dataclass(frozen=True)
class BeirDoc:
    """One corpus passage, near-passthrough from the BEIR record."""

    id: str
    title: str
    text: str


@dataclass(frozen=True)
class BeirQuery:
    """One benchmark query."""

    id: str
    text: str


@dataclass(frozen=True)
class BeirFiles:
    """Repo-relative paths that make up one dataset, and the repos holding them."""

    corpus: tuple[tuple[str, str], ...]  # (repo, path)
    queries: tuple[tuple[str, str], ...]
    qrels: tuple[str, str] | None  # (repo, path); None when the repo ships none


# ---------------------------------------------------------------------------
# JSONL / TSV parsing (stdlib only)
# ---------------------------------------------------------------------------


def _open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _jsonl_records(path: Path):
    with _open_text(path) as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BeirError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            yield record


def load_corpus(path: str | Path) -> list[BeirDoc]:
    """Load a BEIR corpus file (JSONL or parquet) into passages."""
    corpus_path = Path(path)
    if corpus_path.suffix == ".parquet":
        records = _parquet_records(corpus_path)
    else:
        records = _jsonl_records(corpus_path)
    docs: list[BeirDoc] = []
    for index, record in enumerate(records):
        doc_id = record.get("_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise BeirError(f"{corpus_path} record #{index} has no '_id' string")
        title = record.get("title") or ""
        text = record.get("text") or ""
        docs.append(BeirDoc(id=doc_id, title=title if isinstance(title, str) else "", text=text))
    if not docs:
        raise BeirError(f"{corpus_path} holds no corpus records")
    return docs


def load_queries(path: str | Path) -> list[BeirQuery]:
    """Load a BEIR queries file (JSONL or parquet)."""
    queries_path = Path(path)
    if queries_path.suffix == ".parquet":
        records = _parquet_records(queries_path)
    else:
        records = _jsonl_records(queries_path)
    queries: list[BeirQuery] = []
    for index, record in enumerate(records):
        query_id = record.get("_id")
        text = record.get("text")
        if not isinstance(query_id, str) or not isinstance(text, str):
            raise BeirError(f"{queries_path} record #{index} needs '_id' and 'text' strings")
        queries.append(BeirQuery(id=query_id, text=text))
    if not queries:
        raise BeirError(f"{queries_path} holds no queries")
    return queries


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    """Load a BEIR qrels file (TSV ``query-id corpus-id score`` or parquet).

    Returns ``{query_id: {doc_id: grade}}``. Rows without a score column
    grade 1 (binary relevance, as in the NanoBEIR qrels parquet).
    """
    qrels_path = Path(path)
    if qrels_path.suffix == ".parquet":
        rows = _parquet_records(qrels_path)
    else:
        with qrels_path.open("r", encoding="utf-8") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            lowered = [name.strip().lower() for name in header]
            try:
                query_column = lowered.index("query-id")
                corpus_column = lowered.index("corpus-id")
                score_column = lowered.index("score")
            except ValueError as exc:
                raise BeirError(
                    f"{qrels_path} TSV header must be 'query-id', 'corpus-id', 'score'; "
                    f"got {header!r}"
                ) from exc
            rows = []
            for line in handle:
                line = line.rstrip("\n")
                if not line:
                    continue
                cells = line.split("\t")
                if len(cells) <= max(query_column, corpus_column, score_column):
                    raise BeirError(f"{qrels_path} has a malformed TSV row: {line!r}")
                rows.append(
                    {
                        "query-id": cells[query_column],
                        "corpus-id": cells[corpus_column],
                        "score": cells[score_column],
                    }
                )
    qrels: dict[str, dict[str, int]] = {}
    for index, row in enumerate(rows):
        query_id = row.get("query-id")
        corpus_id = row.get("corpus-id")
        if not isinstance(query_id, str) or not isinstance(corpus_id, str) or not query_id:
            raise BeirError(f"{qrels_path} row #{index} needs 'query-id' and 'corpus-id'")
        grade = _grade(row.get("score"), qrels_path, index)
        qrels.setdefault(query_id, {})[corpus_id] = grade
    if not qrels:
        raise BeirError(f"{qrels_path} holds no qrels rows")
    return qrels


def _grade(raw: Any, path: Path, index: int) -> int:
    """Parse one relevance grade; absent scores grade 1 (binary)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return 1
    try:
        grade = int(raw)
    except (TypeError, ValueError) as exc:
        raise BeirError(f"{path} row #{index} has a non-integer score {raw!r}") from exc
    if grade < 0:
        raise BeirError(f"{path} row #{index} has a negative score {raw!r}")
    return grade


def _parquet_records(path: Path):
    """Stream a parquet file as row dicts (pyarrow, column names verbatim)."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on env install
        raise BeirError(f"reading {path} needs pyarrow; reinstall ragloop's dependencies") from exc
    table = pq.read_table(path)
    columns = {name: table.column(name).to_pylist() for name in table.column_names}
    for index in range(table.num_rows):
        yield {name: columns[name][index] for name in table.column_names}


# ---------------------------------------------------------------------------
# Hugging Face repo resolution and download
# ---------------------------------------------------------------------------


class BeirDownloader:
    """Resolve BEIR repo layouts and download files into a local cache.

    ``client`` is the httpx injection point for tests. Cached files are
    reused as-is; datasets that change upstream require clearing the cache.
    """

    def __init__(
        self, cache_dir: Path | str = DEFAULT_CACHE_DIR, client: httpx.Client | None = None
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._client = client

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=120.0, follow_redirects=True, headers={"User-Agent": "ragloop"}
            )
        return self._client

    def cached_path(self, repo: str, path_in_repo: str) -> Path:
        return self.cache_dir / repo / path_in_repo

    def fetch(self, repo: str, path_in_repo: str) -> Path:
        """Return the cached file for (repo, path), downloading when missing."""
        target = self.cached_path(repo, path_in_repo)
        if target.exists() and target.stat().st_size > 0:
            return target
        url = f"{HUGGINGFACE_BASE}/datasets/{repo}/resolve/main/{path_in_repo}"
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".part")
        try:
            with self._http().stream("GET", url) as response:
                if response.status_code != 200:
                    raise BeirError(
                        f"downloading {repo}/{path_in_repo} failed: HTTP {response.status_code}"
                    )
                with temp.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        handle.write(chunk)
        except httpx.HTTPError as exc:
            raise BeirError(f"downloading {repo}/{path_in_repo} failed: {exc}") from exc
        temp.rename(target)
        return target

    def list_repo_files(self, repo: str) -> list[str]:
        """List repo files via the Hugging Face tree API."""
        url = f"{HUGGINGFACE_BASE}/api/datasets/{repo}/tree/main?recursive=true"
        try:
            response = self._http().get(url)
        except httpx.HTTPError as exc:
            raise BeirError(f"listing dataset repo {repo} failed: {exc}") from exc
        if response.status_code != 200:
            raise BeirError(f"listing dataset repo {repo} failed: HTTP {response.status_code}")
        entries = response.json()
        if not isinstance(entries, list):
            raise BeirError(f"unexpected tree listing for {repo}")
        return [entry["path"] for entry in entries if isinstance(entry, dict) and "path" in entry]


def resolve_repo_files(repo: str, split: str = "test", list_files=None) -> BeirFiles:
    """Map a dataset repo id to its corpus/queries/qrels files.

    Handles both the JSONL layout (corpus.jsonl[.gz] at the root or under a
    subfolder) and the parquet layout (corpus/ and queries/ folders). Qrels
    come from the same repo when it ships them, otherwise from the sibling
    ``<name>-qrels`` repo as ``<split>.tsv``. ``list_files`` is the injection
    point for tests; production lists the repo over HTTP.
    """
    if list_files is None:
        list_files = BeirDownloader().list_repo_files

    files = sorted(list_files(repo))
    corpus = _match(
        files,
        exact=CORPUS_JSONL_NAMES,
        folder="corpus/",
        suffix=".parquet",
        repo=repo,
        what="corpus",
    )
    queries = _match(
        files,
        exact=QUERIES_JSONL_NAMES,
        folder="queries/",
        suffix=".parquet",
        repo=repo,
        what="queries",
    )

    qrels = _qrels_path(files, split)
    qrels_repo = repo
    if qrels is None:
        # Sibling qrels repo (the split BeIR/<name>-qrels layout). Its absence
        # is not fatal: HF answers 401 for nonexistent repos, and repos that
        # ship no qrels (or only under another split) resolve with qrels=None.
        qrels_repo = f"{repo.rsplit('/', 1)[0]}/{repo.rsplit('/', 1)[1]}-qrels"
        try:
            qrels_repo_files = sorted(list_files(qrels_repo))
        except BeirError:
            qrels_repo_files = []
        qrels = _qrels_path(qrels_repo_files, split) if qrels_repo_files else None
        if qrels is None:
            return BeirFiles(corpus=corpus, queries=queries, qrels=None)
    return BeirFiles(corpus=corpus, queries=queries, qrels=(qrels_repo, qrels))


def _match(
    files: list[str],
    *,
    exact: tuple[str, ...],
    folder: str,
    suffix: str,
    repo: str,
    what: str,
) -> tuple[tuple[str, str], ...]:
    """Find one JSONL file (exact name) or all parquet shards under ``folder``."""
    for name in exact:
        if name in files:
            return ((repo, name),)
    shards = sorted(f for f in files if f.startswith(folder) and f.endswith(suffix))
    if shards:
        return tuple((repo, shard) for shard in shards)
    raise BeirError(f"no {what} file found in repo {repo}")


def _qrels_path(files: list[str], split: str) -> str | None:
    """Locate qrels for ``split``: qrels/ folder, or repo-root TSV (sibling repos)."""
    for name in (f"qrels/{split}.tsv", f"{split}.tsv"):
        if name in files:
            return name
    shards = sorted(f for f in files if f.startswith(f"qrels/{split}-") and f.endswith(".parquet"))
    if shards:
        return shards[0]
    return None


# ---------------------------------------------------------------------------
# Golden-set conversion
# ---------------------------------------------------------------------------


def golden_entries(
    queries: list[BeirQuery],
    qrels: dict[str, dict[str, int]],
    *,
    category: str = "beir",
    difficulty: str = "medium",
    sample: int | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Join queries with qrels into ragloop golden-set entries.

    One entry per query judged with at least one positive grade. Entries
    carry ``qrels`` (doc id -> grade) and no keywords: qrels-scored sets
    bypass the keyword judge. ``sample`` draws that many judged queries
    deterministically with ``seed`` (the sorted id order is the sample
    frame, so re-runs with the same seed pick the same queries).
    """
    judged = [
        query
        for query in queries
        if any(grade >= RELEVANT_GRADE_THRESHOLD for grade in qrels.get(query.id, {}).values())
    ]
    if sample is not None:
        if sample < 1:
            raise BeirError(f"sample must be >= 1, got {sample}")
        if sample < len(judged):
            picked = set(random.Random(seed).sample(sorted(q.id for q in judged), sample))
            judged = [query for query in judged if query.id in picked]
    entries: list[dict[str, Any]] = []
    for query in judged:
        grades = {doc_id: grade for doc_id, grade in qrels[query.id].items()}
        entries.append(
            {
                "id": query.id,
                "query": query.text,
                "expected": {
                    "category": category,
                    "difficulty": difficulty,
                },
                "qrels": grades,
            }
        )
    return entries


def load_beir_files(
    downloader: BeirDownloader, files: BeirFiles
) -> tuple[list[BeirDoc], list[BeirQuery], dict[str, dict[str, int]]]:
    """Download every file of a resolved dataset and parse it."""
    if files.qrels is None:
        raise BeirError(
            "no qrels resolved for this repo (tried in-repo and the sibling "
            "<name>-qrels repo); NanoBEIR repos ship qrels under the 'train' "
            "split, so pass --split train"
        )
    corpus: list[BeirDoc] = []
    for repo, path_in_repo in files.corpus:
        corpus.extend(load_corpus(downloader.fetch(repo, path_in_repo)))
    queries: list[BeirQuery] = []
    for repo, path_in_repo in files.queries:
        queries.extend(load_queries(downloader.fetch(repo, path_in_repo)))
    qrels_repo, qrels_path = files.qrels
    return corpus, queries, load_qrels(downloader.fetch(qrels_repo, qrels_path))
