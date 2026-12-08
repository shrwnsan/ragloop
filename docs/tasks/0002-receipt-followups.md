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
   `notebooks/kaggle-nfcorpus-receipt.ipynb` at them. The original log
   (`logs/kaggle-nfcorpus-receipt.log`) shows the receipt's 7.8 hours
   were about 99% CPU embedding of 3,633 passages; the 2.3 GB model
   download took about 2 minutes. So datasets do not shorten a run
   materially; what they buy is reproducibility (the corpus travels
   with the receipt), no anonymous Hugging Face rate limits, and
   setup that does not depend on an external download. The change also
   touches `benchmarks/nfcorpus/provenance.json`, whose table should
   gain a row describing the dataset-attached assets.

   Status (2026-12-07): the three datasets exist and are public
   (`shrwnsan/bge-m3`, `shrwnsan/bge-reranker-v2-m3`,
   `shrwnsan/beir-nfcorpus`), built by `scripts/kaggle_datasets.sh`
   (downloads cached in a staging dir, `--dir-mode` skip means the
   corpus layout is encoded in flat file names with `__` as the path
   separator). The notebook detects them under `/kaggle/input` and
   falls back to the Hugging Face downloads when absent; kernel
   metadata declares the three sources, all three are attached to the
   published notebook (via the web editor, quick save, no run), and the
   notebook is now public under Apache-2.0 matching the repo.

   Two wiring-proof runs on 2026-12-07 both reproduced the receipt
   (same 4 experiments, same 2 keeps, 6.9 and 7.8 hours) but fell back
   to Hugging Face: Kaggle mounts CLI-attached datasets at
   `/kaggle/input/datasets/<owner>/<dataset-slug>`, three levels below
   where the first two detection cells looked. A probe kernel
   (`shrwnsan/ragloop-mount-probe`) photographed the layout; the
   detection cell now walks to that depth and matches by name, and
   prints its input listing every run.

   Proof landed 2026-12-08 (kernel version 5, 7.76 hours): provenance
   records `kaggle-dataset` for all three assets and the run loaded the
   embedder from the mount. The ledger kept 3 of 4 experiments this
   time: `dense_weight` 0.7 to 0.5 flipped to kept (0.2346 to 0.2359)
   where every earlier run rejected it as a borderline isolation
   verdict, and the baseline itself moved 0.2288 to 0.2290 across runs
   with byte-identical assets and config. Small CPU-eval noise exists
   run to run and borderline gate verdicts can flip with it; treat
   single-run receipts as point estimates, not exact reproductions.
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
