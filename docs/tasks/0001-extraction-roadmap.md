# Task 0001: Port the eval loop and isolation gate from the reference implementation

Status: implemented (2026-11-17). Live-Qdrant integration pass and the judge
benchmark on a public golden set remain owner follow-ups; see the notes at
the end.

## Context

A private, pre-ragloop reference implementation already proves the method end to end. It is a single-file tuning loop plus an eval script that sweeps retrieval parameters against a Qdrant index and a golden question set. Its gate is greedy. It scores the candidate once against a stored baseline and keeps every change that beats it by more than one percent. That gate is exactly what ragloop replaces, so the port inverts the trust model; nothing is kept without an isolated second pass.

The reference stays private. Nothing is copied verbatim, and no corpus paths or branding carry over. ragloop is corpus-agnostic; it works against any Qdrant collection and any question set a user points it at. This task lists the pieces to port, in order, with where each lands in this repo.

## Port list

1. Per-query metrics. The reference computes, per question: top-1 retrieval score, a position-weighted relevance score over the top k, keyword coverage, and latency. Port as the eval callable the runner already consumes (`EvalFn` in `src/ragloop/runner.py`). Keep the latency percentiles (mean, median, p95) and the per-category and per-difficulty breakdowns; they make ledger records diagnostic.
2. Composite scorer. The reference combines three metrics with fixed weights: top-1 score at 0.5, weighted relevance at 0.3, keyword coverage at 0.2. Port with configurable weights in the YAML config, defaulting to the reference weights. Land it in a new `src/ragloop/scoring.py` with its own tests.
3. Isolation gate wiring. `run_isolation_gate` in `src/ragloop/runner.py` already implements both modes over an injected eval callable. Build the real eval function that runs the two passes against the live index: baseline then candidate, then candidate then baseline. Add a dry-run mode backed by canned results so the gate can be exercised without Qdrant.
4. Search execution. The reference calls a search function with top_k, rerank on/off, rerank candidate count, hybrid dense/sparse weights, and a reranker model name. Port as a thin adapter that maps a config mapping to a Qdrant query plus optional rerank, using `qdrant-client`. The adapter is the only module allowed to know about Qdrant.
5. Baseline snapshots and compare mode. The reference can diff two result files and fail on a relevance regression above two percent. Port as reporting over ledger records in the `ragloop report` command, with the regression threshold configurable.
6. qrels scoring. Golden entries already carry an optional `qrels` mapping of doc id to grade. Add recall@k and nDCG@k computed from it, and include both in the composite under configured weights alongside keyword coverage.
7. Judge backends. Implement `DecisionModelJudge` (Liquid d1, TypeSafe Jev) and `LLMFallbackJudge` behind the existing `Judge` interface in `src/ragloop/judges.py`. Each backend must return a calibrated confidence, and each must be benchmarked against the keyword judge on a public golden set before it becomes a default.

## Acceptance criteria

- A full loop run on a demo collection produces a ledger where every kept record contains two passes and every rejected record shows which pass it lost.
- The seeded-split mode reproduces the alternating-orders verdict on a stable eval and disagrees on a noisy one. The disagreement case is the reason both modes exist.
- Judge benchmark: on one public golden set, report keyword, decision-model, and LLM judge scores side by side with confidence values.
- No corpus-specific paths, names, or branding anywhere in the repo.

## Non-goals

No generation-quality scoring (answer faithfulness) in this task; the ledger schema can carry it later without breaking changes. No multi-collection search in this task.

## Implementation notes

- Item 1 + 3: `src/ragloop/eval.py` holds the golden-set evaluator (the
  runner-facing eval callable), per-query metrics, latency mean/median/p95,
  and per-category/per-difficulty breakdowns. Ledger records carry the
  candidate report under `eval_summary` via the runner's `eval_summary_fn`
  hook. `ragloop run --dry-run` executes the full gate loop on canned results
  (`CannedSearchAdapter`, derived deterministically from the golden set,
  truncated by `top_k`); a live run still needs a reachable Qdrant.
- Item 2 + 6: `src/ragloop/scoring.py` holds the composite scorer
  (configurable weights, reference defaults 0.5/0.3/0.2), plus recall@k and
  nDCG@k from optional qrels. Composite weights are normalized by their sum;
  questions without qrels contribute 0 under the qrels weights.
- Item 4: `src/ragloop/qdrant_adapter.py` maps a config mapping (top_k,
  rerank, rerank_candidates, dense_weight/sparse_weight, reranker_model) to a
  Qdrant query with RRF fusion prefetch. It is the only module importing
  qdrant-client. qdrant-client 1.20 has no server-side rerank query model,
  so rerank is a client-side second stage: the adapter fetches a
  `rerank_candidates` pool and applies a reranker registered by model name.
- Item 5: baseline snapshots and compare mode live in `ragloop.ledger`
  (`snapshot_from_records`, `compare_records`) and the `ragloop report` flags
  `--snapshot`, `--compare`, `--regression-threshold` (default 0.02).
- Item 7: `DecisionModelJudge` (engines d1 and jev) and `LLMFallbackJudge`
  speak documented HTTP contracts and return calibrated confidence (server
  value clamped, boundary-distance fallback). Unit tests use fake httpx
  transports; the live benchmark on a public golden set is deferred to the
  owner and no backend is a default.
- Deferred to the owner: the live Qdrant integration pass (acceptance
  criterion 1 on a real collection) and the judge benchmark (acceptance
  criterion 3).
