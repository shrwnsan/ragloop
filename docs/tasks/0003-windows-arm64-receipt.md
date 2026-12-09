# Task 0003: Windows and ARM64 run receipts

Status: proposed (2026-12-08). Closes the last platform axis in the
FAQ honest-limits section: every current receipt is Linux x86_64.

## Context

Task 0002 proved the dataset-backed flow end to end on Kaggle (kernel
version 5: provenance `assets` = kaggle-dataset, 7.76 hours). Porting
is by construction everywhere else; this task makes it by receipt. The
full loop is ~7.8 hours of wall time, of which ~7.5 is CPU embedding
of 3,633 passages; the tuning loop and report take ~3 minutes.

## The constraint that shapes this task

GitHub-hosted runners cancel jobs at 6 hours. A single-job receipt
does not fit on any runner. The run must split:

1. Index job: clone, install (embed extra), download or attach assets,
   run `ragloop index` (resume-safe by design), export the Qdrant
   storage directory plus `golden.yaml` as job artifacts. If the job
   nears 6 hours, re-run it; upserts are idempotent and the indexer
   skips already-embedded passages, so the second attempt continues.
2. Eval job: restore the storage, start the Qdrant binary, run the
   loop, report, snapshot, upload the receipt artifacts
   (ledger.jsonl, snapshot.json, provenance.json, config).

Artifacts between jobs must stay under the artifact size cap; the
nfcorpus collection with dense (1024-dim) plus sparse vectors fits
with room to spare, but the ARM64 receipt should record its size.

## Axis order

- ARM64 first: `ubuntu-24.04-arm` runners are free for public repos.
  One receipt closes the architecture axis with the same Linux
  tooling the Kaggle receipts already exercise.
- Windows second: `windows-latest` runners are also free for public
  repos, but this is the first Windows execution of the embed stack
  in this repo, so expect path and build-tooling surprises.
- macOS ARM64 is out of reach: the hosted `macos-14`+ arm64 runners
  are paid-only. A local Apple-silicon run would need the owner's
  machine for ~8 hours; the FAQ already treats macOS as constructively
  portable.

Assets on Actions: clone main at run time as the Kaggle notebook does,
pull the BGE-M3 files from Hugging Face (anonymous is fine at 2.3 GB
on datacenter bandwidth; the Kaggle datasets are not reachable without
credentials). Record the ragloop commit in provenance like every
receipt.

## Acceptance criteria

- One ARM64 Linux receipt and one Windows receipt under `benchmarks/`,
  each with config, golden set, snapshot, provenance (runner image,
  CPU count, ragloop commit), README table row, and a two-job
  workflow under `.github/workflows/` that a maintainer can re-run via
  `workflow_dispatch`.
- Both receipts keep CPU pinning (`device: cpu`) so scores stay
  comparable with the committed receipts.
- The receipts table and the FAQ honest-limits section lose the
  "not yet by receipt" line for whichever axis landed.

## Non-goals

No GPU runs (CUDA changes speed, not scores). No macOS receipts on
paid runners. No Colab work in this task: that is task 0002 item 3,
an onboarding artifact, scheduled separately.
