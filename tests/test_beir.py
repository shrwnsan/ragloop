"""Tests for ragloop.beir: loaders, repo resolution, download cache, conversion.

All tests run offline: file formats come from fixtures, and downloads go
through an injected httpx.MockTransport. No network, no Qdrant.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import httpx
import pytest

from ragloop.beir import (
    BeirDownloader,
    BeirError,
    BeirFiles,
    golden_entries,
    load_beir_files,
    load_corpus,
    load_qrels,
    load_queries,
    resolve_repo_files,
)


def _write_jsonl(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


# --- corpus / queries loaders -------------------------------------------------


def test_load_corpus_reads_jsonl_passively(tmp_path):
    path = _write_jsonl(
        tmp_path / "corpus.jsonl",
        [
            {"_id": "d1", "title": "Title one", "text": "passage text"},
            {"_id": "d2", "title": "", "text": "another passage"},
        ],
    )
    docs = load_corpus(path)
    assert [doc.id for doc in docs] == ["d1", "d2"]
    assert docs[0].title == "Title one"
    assert docs[1].title == ""  # missing title is a passthrough empty string


def test_load_corpus_reads_gzip_jsonl(tmp_path):
    path = tmp_path / "corpus.jsonl.gz"
    payload = "".join(
        json.dumps(record) + "\n" for record in [{"_id": "d1", "title": "T", "text": "compressed"}]
    )
    path.write_bytes(gzip.compress(payload.encode("utf-8")))
    docs = load_corpus(path)
    assert [doc.id for doc in docs] == ["d1"]
    assert docs[0].text == "compressed"


def test_load_corpus_reads_parquet(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "corpus.parquet"
    table = pyarrow.table(
        {
            "_id": ["d1", "d2"],
            "title": ["One", "Two"],
            "text": ["first passage", "second passage"],
        }
    )
    pq.write_table(table, path)
    docs = load_corpus(path)
    assert [(doc.id, doc.title, doc.text) for doc in docs] == [
        ("d1", "One", "first passage"),
        ("d2", "Two", "second passage"),
    ]


def test_load_corpus_rejects_records_without_ids(tmp_path):
    path = _write_jsonl(tmp_path / "corpus.jsonl", [{"title": "no id here"}])
    with pytest.raises(BeirError, match="'_id'"):
        load_corpus(path)


def test_load_queries_requires_id_and_text(tmp_path):
    path = _write_jsonl(
        tmp_path / "queries.jsonl",
        [{"_id": "q1", "text": "what is retrieval?"}, {"_id": "q2"}],
    )
    with pytest.raises(BeirError, match="'_id' and 'text'"):
        load_queries(path)


def test_load_queries_round_trips(tmp_path):
    path = _write_jsonl(tmp_path / "queries.jsonl", [{"_id": "q1", "text": "what is retrieval?"}])
    queries = load_queries(path)
    assert queries[0].id == "q1"
    assert queries[0].text == "what is retrieval?"


# --- qrels loaders -------------------------------------------------------------


def test_load_qrels_reads_scored_tsv(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text(
        "query-id\tcorpus-id\tscore\nq1\td1\t2\nq1\td2\t0\nq2\td3\t1\n",
        encoding="utf-8",
    )
    qrels = load_qrels(path)
    assert qrels == {"q1": {"d1": 2, "d2": 0}, "q2": {"d3": 1}}


def test_load_qrels_parquet_without_score_grades_binary(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "qrels.parquet"
    pq.write_table(pyarrow.table({"query-id": ["q1", "q1"], "corpus-id": ["d1", "d2"]}), path)
    assert load_qrels(path) == {"q1": {"d1": 1, "d2": 1}}


def test_load_qrels_rejects_bad_tsv_headers_and_grades(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("qid\tdoc\tscore\nq1\td1\t1\n", encoding="utf-8")
    with pytest.raises(BeirError, match="header"):
        load_qrels(path)
    path.write_text("query-id\tcorpus-id\tscore\nq1\td1\thigh\n", encoding="utf-8")
    with pytest.raises(BeirError, match="non-integer"):
        load_qrels(path)
    path.write_text("query-id\tcorpus-id\tscore\nq1\td1\t-1\n", encoding="utf-8")
    with pytest.raises(BeirError, match="negative"):
        load_qrels(path)


# --- golden entries conversion --------------------------------------------------


def _query(qid: str, text: str | None = None):
    from ragloop.beir import BeirQuery

    return BeirQuery(id=qid, text=text if text is not None else f"query {qid}")


def test_golden_entries_keep_only_positively_judged_queries():
    queries = [_query("q1"), _query("q2"), _query("q3")]
    qrels = {"q1": {"d1": 2}, "q2": {"d9": 0}, "q3": {"d3": 1, "d4": 0}}
    entries = golden_entries(queries, qrels, category="scifact")
    assert [entry["id"] for entry in entries] == ["q1", "q3"]
    assert entries[0]["qrels"] == {"d1": 2}
    assert entries[0]["expected"] == {"category": "scifact", "difficulty": "medium"}
    # qrels-scored entries carry no keywords: the keyword judge is bypassed.
    assert "keywords" not in entries[0]["expected"]


def test_golden_entries_sample_is_deterministic_and_seeded():
    queries = [_query(f"q{i:02d}") for i in range(20)]
    qrels = {f"q{i:02d}": {"d1": 1} for i in range(20)}
    first = golden_entries(queries, qrels, sample=5, seed=7)
    second = golden_entries(queries, qrels, sample=5, seed=7)
    other = golden_entries(queries, qrels, sample=5, seed=8)
    assert [entry["id"] for entry in first] == [entry["id"] for entry in second]
    assert len(first) == 5
    assert [entry["id"] for entry in first] != [entry["id"] for entry in other]


def test_golden_entries_sample_needs_at_least_one():
    with pytest.raises(BeirError, match="sample"):
        golden_entries([_query("q1")], {"q1": {"d1": 1}}, sample=0)


def test_generated_entries_pass_golden_set_validation(tmp_path):
    """The converter's output must load through the golden-set validator."""
    import yaml

    from ragloop.golden_set import load_golden_set

    entries = golden_entries([_query("q1", "does hybrid search help?")], {"q1": {"d1": 2}})
    path = tmp_path / "golden_set.yaml"
    path.write_text(yaml.safe_dump(entries), encoding="utf-8")
    golden = load_golden_set(path)
    assert golden.questions[0].qrels == {"d1": 2}
    assert golden.questions[0].keywords == ()


# --- repo resolution -------------------------------------------------------------


def test_resolve_repo_files_jsonl_layout_with_internal_qrels():
    files = ["corpus.jsonl.gz", "queries.jsonl.gz", "qrels/test.tsv", "README.md"]
    resolved = resolve_repo_files("acme/ds", split="test", list_files=lambda _repo: files)
    assert resolved.corpus == (("acme/ds", "corpus.jsonl.gz"),)
    assert resolved.queries == (("acme/ds", "queries.jsonl.gz"),)
    assert resolved.qrels == ("acme/ds", "qrels/test.tsv")


def test_resolve_repo_files_parquet_layout_with_sibling_qrels_repo():
    def list_files(repo):
        if repo == "acme/ds":
            return [
                "corpus/corpus-00000-of-00001.parquet",
                "queries/queries-00000-of-00001.parquet",
            ]
        if repo == "acme/ds-qrels":
            return ["test.tsv", "train.tsv"]
        raise AssertionError(f"unexpected repo {repo}")

    resolved = resolve_repo_files("acme/ds", split="test", list_files=list_files)
    assert resolved.corpus == (("acme/ds", "corpus/corpus-00000-of-00001.parquet"),)
    assert resolved.qrels == ("acme/ds-qrels", "test.tsv")


def test_resolve_repo_files_parquet_layout_with_internal_parquet_qrels():
    files = [
        "corpus/train-00000-of-00001.parquet",
        "queries/train-00000-of-00001.parquet",
        "qrels/train-00000-of-00001.parquet",
    ]
    resolved = resolve_repo_files("acme/ds", split="train", list_files=lambda _repo: files)
    assert resolved.qrels == ("acme/ds", "qrels/train-00000-of-00001.parquet")


def test_resolve_repo_files_finds_all_corpus_shards():
    files = [
        "corpus/corpus-00000-of-00002.parquet",
        "corpus/corpus-00001-of-00002.parquet",
        "queries/queries-00000-of-00001.parquet",
    ]
    resolved = resolve_repo_files(
        "acme/ds",
        split="test",
        list_files=lambda repo: ["test.tsv"] if repo.endswith("-qrels") else files,
    )
    assert len(resolved.corpus) == 2


def test_resolve_repo_files_tolerates_missing_qrels():
    """Repos with no qrels at all, or gated siblings, still resolve for indexing."""

    def list_files(repo):
        if repo.endswith("-qrels"):
            raise BeirError("listing dataset repo failed: HTTP 401")
        return ["corpus/train-00000-of-00001.parquet", "queries/train-00000-of-00001.parquet"]

    resolved = resolve_repo_files("acme/ds", split="test", list_files=list_files)
    assert resolved.qrels is None
    assert resolved.corpus


def test_resolve_repo_files_sibling_split_miss_resolves_without_qrels():
    def list_files(repo):
        if repo.endswith("-qrels"):
            return ["train.tsv"]
        return ["corpus.jsonl", "queries.jsonl"]

    resolved = resolve_repo_files("acme/ds", split="test", list_files=list_files)
    assert resolved.qrels is None


def test_load_beir_files_fails_loudly_without_qrels():
    files = BeirFiles(
        corpus=(("acme/ds", "corpus.jsonl"),),
        queries=(("acme/ds", "queries.jsonl"),),
        qrels=None,
    )
    with pytest.raises(BeirError, match="--split train"):
        load_beir_files(BeirDownloader(cache_dir=Path("/tmp/ragloop-beir-test-cache")), files)


def test_resolve_repo_files_fails_without_a_corpus():
    with pytest.raises(BeirError, match="corpus"):
        resolve_repo_files("acme/ds", split="test", list_files=lambda _repo: ["queries.jsonl"])


# --- downloader ------------------------------------------------------------------


def _downloader_with(handler) -> BeirDownloader:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return BeirDownloader(cache_dir=Path("/tmp/ragloop-beir-test-cache"), client=client)


def test_fetch_downloads_then_reuses_the_cache(tmp_path):
    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, content=b"payload")

    downloader = _downloader_with(handler)
    downloader.cache_dir = tmp_path
    target = downloader.fetch("acme/ds", "corpus.jsonl.gz")
    assert target.read_bytes() == b"payload"
    again = downloader.fetch("acme/ds", "corpus.jsonl.gz")
    assert again == target
    assert len(calls) == 1  # second fetch is a cache hit


def test_fetch_reports_http_errors(tmp_path):
    def handler(_request):
        return httpx.Response(404, content=b"")

    downloader = _downloader_with(handler)
    downloader.cache_dir = tmp_path
    with pytest.raises(BeirError, match="404"):
        downloader.fetch("acme/ds", "missing.jsonl.gz")


def test_list_repo_files_parses_the_tree_api(tmp_path):
    entries = [{"type": "file", "path": "corpus.jsonl"}, {"type": "directory", "path": "qrels"}]

    def handler(request):
        assert "tree/main" in str(request.url)
        return httpx.Response(200, json=entries)

    downloader = _downloader_with(handler)
    assert downloader.list_repo_files("acme/ds") == ["corpus.jsonl", "qrels"]
