# Benchmarks

Committed receipts for the BEIR case-study stories in the table below.

Each story directory holds the committed receipts: `config.yaml` (the exact
loop configuration), `golden.yaml` (the qrels golden set), and
`snapshot.json` (the end-of-run baseline snapshot). Run logs and run
ledgers stay out of git (`../logs/` and the `ledger.jsonl` ignore rule);
newer stories carry `provenance.json` and a per-story `README.md` recording
where the run happened and what the gate kept or rejected.

| Story | Corpus | What it shows |
|---|---|---|
| `scifact/` | BeIR/scifact (5.2K docs, 300 judged claims) | evidence retrieval for a research KB |
| `nanobeir-nanoscifact/` | zeta-alpha-ai/NanoSciFact | laptop-scale demo, vendor-comparable suite |
| `nanobeir-nanofiqa2018/` | zeta-alpha-ai/NanoFiQA2018 | laptop-scale demo |
| `fiqa2018/` | BeIR/fiqa, 500-query sample | dense-vs-hybrid on a known-hard finance corpus |
| `nfcorpus/` | BeIR/nfcorpus (3.6K docs, 323 judged queries) | platform proof: the full loop on a free Kaggle CPU notebook |

Scoring is `mode: qrels` with recall@k and nDCG@k weights, the standard
benchmark metrics. Reproduce with `scripts/run_stories.sh
<story>`; Qdrant must be reachable at localhost:6333 and the embed extra
installed (`uv sync --extra embed`). Model downloads land in the shared HF
hub cache; dataset downloads go to `.cache/` (never committed).

Interrupted indexes resume: the indexer skips records whose point IDs are
already stored, so re-running a story continues where it stopped.

On macOS, set `RAGLOOP_KEEP_AWAKE=1` to wrap the run in `caffeinate` so
system sleep cannot suspend it overnight. Opt-in; the variable is a script
convenience, not a package dependency, and it does nothing on Linux. Keep
the machine plugged in (blocking system sleep needs AC power).
