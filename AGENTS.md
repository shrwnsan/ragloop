# AGENTS.md

Guidance for coding agents working in this repository.

## What this repo is

ragloop tunes RAG retrieval configurations automatically: it sweeps retrieval parameters against a golden question set, and keeps a change only when the improvement reproduces in an isolated second pass (the isolation gate). Private until the maintainer flips it public. Start at README.md; benchmark receipts live under `benchmarks/`.

## Environment

- Python 3.11+, managed with uv. `uv sync` for the base env; `uv sync --extra embed` adds the local BGE-M3 embedder and cross-encoder reranker.
- Tests: `uv run pytest`. The suite is fully offline: no Qdrant, no network, no provider calls. Keep it that way; new modules get unit tests with mocks or dry-run modes.
- Lint and format: `uv run ruff check . && uv run ruff format --check .`
- Qdrant is an external service at localhost:6333. Never start Docker, Qdrant, the Locals engine, or any provider call from an agent session unless the task explicitly says the services are up.

## Content gates (pre-commit)

`pre-commit install` once. Two repo-local checks run on every commit:

- `scripts/checks.sh` greps tracked files against a deny-list of `grep -E` patterns read from `~/.config/ragloop/forbidden-terms` (or the `FORBIDDEN_TERMS` CI secret). The list is private data; never print it. Practical consequence: no owner usernames, no absolute home paths, no corpus content, no Lenny branding anywhere in committed files. Record paths repo-relative.
- `scripts/style_tells.sh` rejects em dashes and curly quotes in markdown.

If a commit fails a gate, fix the content. Do not weaken a gate to land a change.

## Conventions

- Conventional Commits (`feat:`, `fix:`, `docs:`). Small commits.
- Direct commits to main are the current pattern for small changes; the maintainer may ask for PR review on user-facing prose.
- Dependencies use `>=` floors in pyproject (no exact pins); uv.lock is committed.
- Prose follows the style gate: sentence case headings, plain speech, concrete numbers, straight quotes.
- Benchmark receipts live under `benchmarks/<story>/`: `config.yaml`, `golden.yaml`, `ledger.jsonl`, and `snapshot.json` are committed; logs are not.

## Stop and ask

- Do not flip repository visibility, publish, or add install instructions that point at external services. That decision belongs to the maintainer.
- Do not make ragloop corpus-specific: no names, paths, or branding from any private corpus.
