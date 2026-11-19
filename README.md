# ragloop

Point ragloop at your search index and your question set; wake up to a better configuration, with every claimed improvement proven in an isolated test.

ragloop tunes RAG and search retrieval configurations on its own. It changes one retrieval parameter at a time (top_k, rerank on or off, the rerank candidate pool, hybrid weights, the reranker model), re-scores your golden question set after each change, and keeps the change only if it survives an isolated A/B re-test. Every decision, kept or rejected, lands in a results ledger you can audit.

You bring a Qdrant collection and a set of questions with expected answers. No ML background is required; the knobs are retrieval settings you already recognize, and the scores come from judges you can read and swap.

## Who this is for

Anyone running search or RAG over their own documents, in Qdrant, who wants quality numbers instead of vibes: internal knowledge bases, support assistants, research tools. You do not need an ML background. The knobs read like plain questions ("return 10 results instead of 5?"), the scoring reads like plain questions ("does this passage answer what a human would expect?"), and the loop does the experiment discipline for you.

## See it work in two minutes

No index needed. The dry-run drives the whole loop on deterministic canned results, so you can watch it tune, gate, and ledger before you wire anything up.

Requires Python 3.11 or newer and uv.

```bash
git clone <this-repo>
cd ragloop
uv sync
uv run ragloop init
```

`init` writes `ragloop.yaml` plus a two-question `golden_set.yaml` starter. Replace the starter questions with your own (format below), or keep them to see the mechanics:

```bash
uv run ragloop run --config ragloop.yaml --dry-run
uv run ragloop report --ledger ledger.jsonl
```

You will see the loop test each knob, accept or reject it against the double-run gate, and write an append-only ledger of both verdicts.

## Point it at your own index

Three inputs: a Qdrant collection, a golden question set, and (optionally) a BEIR public dataset to start from a known benchmark instead of your own corpus.

Seed a collection from a public benchmark, or from your own JSONL corpus:

```bash
uv sync --extra embed                                  # local BGE-M3 embedder
uv run ragloop index --repo BeIR/scifact --collection scifact --device cpu
uv run ragloop beir-golden --repo BeIR/scifact --split test --output golden.yaml
```

Interrupted indexes resume: the indexer skips records whose point IDs are already stored, so re-running continues where it stopped.

Then configure and run the live loop:

```yaml
collection: scifact
qdrant_url: http://localhost:6333
golden_set: golden.yaml

search_space:
  parameters:
    top_k:
      values: [5, 3, 10]
    dense_weight:
      values: [1.0, 0.7, 0.5]

judge:
  backend: keyword

scoring:
  mode: qrels
  weights:
    recall_at_k: 0.5
    ndcg_at_k: 0.5

max_experiments: 6
```

```bash
uv run ragloop run --config ragloop.yaml --ledger ledger.jsonl
uv run ragloop report --ledger ledger.jsonl --snapshot snapshot.json
```

Save a snapshot after a good run and compare later ledgers against it; `compare` fails when relevance regresses by more than the threshold (default 2 percent).

## Receipts

The `benchmarks/` directory holds completed runs against public datasets, judged by human relevance labels, scored with recall@k and nDCG@k (weights 0.5 and 0.5). Every number below is the end-of-run snapshot; every accepted change survived the double-run gate, and the ledger records the ones that did not.

| Story | Judged queries | Composite | Changes kept (of 4) |
|---|---|---|---|
| SciFact (BeIR/scifact) | 300 | 0.7135 | 2 |
| NanoSciFact | 50 | 0.7824 | 3 |
| NanoFiQA2018 | 50 | 0.6017 | 1 |
| FiQA-2018 (500-query sample) | 500 | 0.4388 | 1 |

On SciFact the loop moved itself from pure dense search (top_k 5) to hybrid search (dense 0.7) with top_k 10. On FiQA-2018, long the textbook case for keyword-heavy hybrid search, the gate rejected hybrid twice: dense-only scored higher in both isolation passes, and the kept change was simply top_k 10. With BGE-M3, whose sparse component is lexical, adding more keyword weight on top did not reproduce. Same loop, different data, different verdict; the receipts say which, and the ledger shows the rejected branches.

## Why the isolation gate matters

Most tuning loops score a candidate against the baseline once and keep it when the number goes up. That overstates gains. Run-to-run variance, cache warming, and experiment order all move the score. Chain a few wins like that and the final configuration often fails to reproduce the improvement when you re-measure it honestly.

ragloop demands a second, independent measurement before it keeps anything. Baseline and candidate run again with the evaluation order flipped, or on a second seeded split of the question set. The change is kept only when the candidate wins both passes by at least the configured margin.

A concrete failure this catches: the candidate scores 0.65 against a 0.60 baseline in the first pass, then 0.58 against the same 0.60 in the second. A single-pass gate keeps it. ragloop rejects it and writes both score pairs to the ledger.

## Status

Version 0.1 ships the structure, the decision logic, the evaluation loop, and the live path, ported from the reference implementation and proven on public benchmarks (docs/tasks/0001-extraction-roadmap.md, benchmarks/).

Working today:

- YAML config with a validated search space (discrete values, numeric ranges, fixed parameters)
- golden set loading and validation, with qrels-based recall@k and nDCG@k scoring
- composite scoring with configurable weights (default 0.5 top-1, 0.3 weighted relevance, 0.2 keyword coverage)
- the isolation gate in two modes (alternating evaluation orders, seeded splits)
- a judge interface with a working keyword judge plus HTTP decision-model and LLM-fallback backends
- a search adapter that maps a config mapping to a Qdrant query with RRF fusion and optional client-side rerank
- corpus indexing from BEIR repositories (JSONL and parquet layouts) with idempotent, resume-safe upserts
- the full tuning loop, live against Qdrant (three public receipts in benchmarks/) and end to end on canned results with `--dry-run`
- an append-only JSONL results ledger with baseline snapshots and compare mode in `ragloop report`

Still open: the judge benchmark on a public golden set that gates any non-keyword backend from becoming the default. docs/adr/0001-apache-2-license.md records why this repo is Apache-2.0.

## Configuration

```yaml
collection: my-docs
qdrant_url: http://localhost:6333
golden_set: golden_set.yaml

search_space:
  parameters:
    top_k:
      values: [3, 5, 7, 10]
    rerank:
      values: [true, false]
    rerank_candidates:
      values: [10, 20, 40]
    dense_weight:
      range: {min: 0.5, max: 0.8, step: 0.1}
  fixed:
    reranker_model: BAAI/bge-reranker-v2-m3

judge:
  backend: keyword

isolation:
  mode: alternating_orders
  margin: 0.0
  seed: 7

# Composite score weights. Defaults match the reference: 0.5 top-1,
# 0.3 weighted relevance, 0.2 keyword coverage. recall_at_k and ndcg_at_k
# need a qrels mapping on every golden question; they stay at 0.0 here.
scoring:
  weights:
    top1: 0.5
    weighted_relevance: 0.3
    keyword_coverage: 0.2
    recall_at_k: 0.0
    ndcg_at_k: 0.0

max_experiments: 20
```

The first value of each parameter is the baseline. Parameters under `fixed` are pinned for the whole run. When the config carries an `embed` section (BGE-M3, client-side query vectors), the loop runs live; see `uv run ragloop init` for the starter template.

## Golden set format

YAML or JSON, one entry per question:

```yaml
- id: q-001
  query: "how do I set retention targets?"
  expected:
    keywords: ["retention", "cohort"]
    category: metrics
    difficulty: medium
  qrels: {"doc-42": 2}   # optional, graded relevance for recall@k and nDCG@k
```

Only `id`, `query`, and `expected.keywords` are required. Keyword scoring works today; questions with `qrels` also get recall@k and nDCG@k, and both enter the composite under their configured weights (see `scoring.weights`). Scoring mode `auto` scores qrels-carrying questions from their judgments and everything else from keywords; `keywords` and `qrels` force one behavior for every question.

## Judges

A judge scores one retrieved result set against one golden question and returns a value with a confidence. Backends are swappable, and they are benchmarked like any other parameter: swap one, re-run, and let the isolation gate decide whether the swap helps.

- `keyword` (working): the fraction of expected keywords present in the retrieved text. Deterministic and free, no service needed.
- `decision_model` (HTTP): scores with a small decision model. Engines: `d1` (Liquid d1) and `jev` (TypeSafe Jev); both speak the same JSON contract (`POST endpoint` with the query and documents, response `{"value": 0.0-1.0, "confidence": 0.0-1.0}`). Set `judge.options.engine` and `judge.options.endpoint`.
- `llm_fallback` (HTTP): asks a general-purpose LLM to grade relevance when no cheaper judge fits the corpus. Speaks an OpenAI-style chat completions contract; set `judge.options.model` and `judge.options.endpoint`.

Each backend returns a confidence with its score. A backend-reported confidence is clamped to [0, 1]; when a backend does not report one, the distance to the 0.5 decision boundary (`max(value, 1 - value)`) calibrates it, with the raw response kept in the score details. No model-backed judge is a default: benchmark each against the keyword judge on a public golden set before adopting it.

## The isolation gate

The gate is the core trust feature. Greedy chained experiments overstate gains because each accepted change becomes the new baseline without re-checking earlier ones. ragloop never accepts a change on a single measurement.

`alternating_orders` (default): pass 1 evaluates baseline then candidate; pass 2 evaluates candidate then baseline. A change whose first-pass win came from run order or a warm cache loses the second pass.

`seeded_split`: the question set is partitioned into two or more seeded parts, and the candidate must win on every part.

The margin applies per pass. A candidate that wins pass 1 by 0.05 and pass 2 by 0.01 with margin 0.02 is rejected.

## Results ledger

One JSON object per experiment, appended to a JSONL file:

```json
{"experiment_id": 3, "parameter": "top_k", "old_value": 5, "new_value": 10, "baseline_score": 0.61, "candidate_score": 0.66, "verdict": "rejected", "reason": "lost_at_least_one_isolation_pass", "isolation": {"mode": "alternating_orders", "margin": 0.0, "seed": 7, "passes": [{"order": "baseline_first", "baseline": 0.61, "candidate": 0.66}, {"order": "candidate_first", "baseline": 0.62, "candidate": 0.58}], "kept": false}}
```

Rejected records are first-class. The history shows what the gate caught, not only what it approved.

When the eval runs through the golden-set evaluator (dry-run mode, or a live adapter), each record also carries an `eval_summary` with the candidate evaluation's per-question metrics, retrieval latency (mean, median, p95), and per-category and per-difficulty breakdowns, so records stay diagnostic without re-running the eval.

## Development

Agent sessions: read AGENTS.md first. It covers the environment (uv, offline tests), the content gates (a private deny-list; no owner usernames or absolute paths in committed files), and the style rules this repo enforces on prose.

Run tests with `uv run pytest`.

Install the git hooks once:

    pre-commit install

The first pre-commit run may build the gitleaks binary; later runs reuse the cached build.

The hooks run gitleaks for secret scanning plus two repo-local checks. `scripts/checks.sh` is a content-policy gate: it greps tracked files against a deny-list that lives outside this repo, as one `grep -E` pattern per line. Locally, create `~/.config/ragloop/forbidden-terms`; in CI, set a `FORBIDDEN_TERMS` repository secret with the same format. With no list configured, the gate skips. `scripts/style_tells.sh` checks markdown for em dashes and curly quotes and runs in pre-commit only, not in CI.

## License

Apache-2.0. See LICENSE and docs/adr/0001-apache-2-license.md.
