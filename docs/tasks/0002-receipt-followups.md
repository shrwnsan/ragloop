# Task 0002: Receipt follow-ups after the Kaggle story

Status: proposed (2026-12-06), gated on the owner. Nothing here is
scheduled; the list exists so the next session starts from a decision
rather than a blank page.

## Context

Story 5 (PR #3, squash commit 976ea75) landed the NFCorpus platform
receipt from a free Kaggle CPU notebook: baseline 0.2288, final 0.2327,
a +1.7% relative gain, 2 of 4 experiments kept, 323 judged queries,
about 7.8 hours wall time. The receipt records ragloop at d1e83a8 with
the Qdrant v1.14.1 binary started inside the session. The notebook
clones main at run time; see `benchmarks/nfcorpus/README.md` for the
pinning note.

## Ordered follow-ups

1. Kaggle datasets for the heavy assets. Attach the BGE-M3 embedder,
   the reranker, and the NFCorpus corpus as Kaggle datasets and point
   the notebook at them. The 2.3 GB model download dominates the
   receipt's wall time; datasets turn future runs into minutes of setup
   and avoid anonymous Hugging Face rate limits.
2. A Windows or ARM64 run receipt. The FAQ honest-limits section notes
   portability is by construction outside Linux and macOS; this is the
   axis a new receipt actually closes.
3. A Colab variant, as an onboarding artifact rather than a proof.
   Colab is also Linux x86_64, so a second platform receipt adds no new
   axis; its ~12.7 GB RAM, idle disconnects, and Drive-mounted
   artifacts make the same run slower and more fragile. Write it when
   users ask for one: port the paths, re-run the receipt, link it from
   the README.

## Non-goals

No PyPI publish in this task; it needs a PyPI account and trusted
publishing, and it matters once users arrive. No GPU receipt: CUDA
changes speed, not scores, and CPU-pinned runs stay comparable with the
committed receipts.

## Reproduction notes

The run ledger and kernel log are preserved out of git under `logs/`
(`kaggle-nfcorpus-ledger.jsonl`, `kaggle-nfcorpus-receipt.log`). The
committed receipt directory carries the config, golden set, snapshot,
and provenance; the ledger that backs the README numbers is the
`logs/` copy.
