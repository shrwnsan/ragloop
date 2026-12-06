# NFCorpus receipt: free Kaggle CPU notebook

Platform proof for the fifth story: the full ragloop loop ran end to end on
a free Kaggle notebook session, CPU only, no GPU. The loop configuration
matches the committed SciFact receipt exactly (same search space, judge,
isolation mode, and scoring weights); only the collection and the explicit
`device: cpu` differ.

| Field | Value |
|---|---|
| Platform | Kaggle notebook, CPU-only session |
| Device | cpu |
| ragloop commit | d1e83a8 (cloned from main at run time) |
| Qdrant | v1.14.1 standalone binary, started inside the session |
| Python | 3.13.18 |
| Corpus | BeIR/nfcorpus, 3,633 passages indexed and held |
| Golden set | 323 queries, BEIR test-split qrels |
| Run date | 2026-12-06 (UTC) |
| Wall time | about 7.8 hours, dominated by the 2.3 GB BGE-M3 download and CPU embedding |
| Notebook | https://www.kaggle.com/code/shrwnsan/ragloop-nfcorpus-receipt |

Outcome: 4 experiments, 2 kept. The kept changes were `top_k` 5 to 3 and
`dense_weight` 1.0 to 0.7. Baseline 0.2288, final 0.2327, a +1.7% relative
gain on the composite recall@k / nDCG@k score. Absolute scores sit well
below the SciFact receipts; NFCorpus is a hard corpus for zero-shot dense
retrieval, and the story here is the gate verdicts, not the absolutes.

The gate did its job twice on this run. `top_k` 3 to 10 lost both
isolation passes and was rejected. `dense_weight` 0.7 to 0.5 won the first
pass (0.2349 against 0.2338) and then lost the order flip (0.2340 against
0.2355), so the gate rejected a change that a single-pass loop would have
kept.

Artifacts: `config.yaml` (the exact loop configuration), `golden.yaml`,
`snapshot.json` (the end-of-run baseline snapshot), and `provenance.json`
(the table above, exported by the notebook). The run ledger stays out of
git per the `ledger.jsonl` ignore rule; the Kaggle notebook exports it
after every run, and the numbers above were verified against it. Reproduce
locally with `scripts/run_stories.sh nfcorpus`, or re-run the published
notebook on Kaggle. The notebook clones ragloop from main at run time, so
unpinned re-runs track whatever lands on main; the receipt's exact code is
the commit recorded in `provenance.json` (d1e83a8), and pinning the clone
to it reproduces this receipt.
