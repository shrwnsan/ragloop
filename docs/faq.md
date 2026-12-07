# FAQ

Answers grounded in the committed receipts under `benchmarks/`; numbers come from the run snapshots. Platform quotas were checked December 2026; re-check them before relying on the free tiers.

## Why ragloop?

Retrieval tuning is usually done by eye: change `top_k`, skim a few answers, ship. Automated alternatives mostly keep any change that scores higher once. That overstates gains. Run-to-run variance, cache warming, and experiment order all move a score, and chained single-measurement wins often fail to reproduce.

ragloop keeps a change only when it wins two independent passes (evaluation order flipped, or a seeded split), and writes every decision, kept or rejected, to an append-only ledger. Across the four public receipts the gate rejected 9 of 16 candidate changes, each for losing at least one isolation pass. On FiQA-2018 it refused hybrid search twice where folklore said keyword weighting should help; the kept change was `top_k 10`, and the run still finished 12.7 percent above its baseline.

## Why now?

- Hybrid search plus rerankers turned retrieval into a configuration problem: `top_k`, rerank on or off, candidate pool, hybrid weights, reranker model. Too many combinations to hand-tune.
- Local embedding and reranking models made the loop cheap enough to run offline on CPU.
- Keep-if-improves agent loops went mainstream in 2026, and their documented weak point is the greedy keep rule. The isolation gate is that fix.
- The repo is public under Apache-2.0 as of November 2026.

## Who is it for?

Anyone running search or RAG over their own documents in Qdrant who wants measured quality instead of vibes: internal knowledge bases, support assistants, research tools. No ML background required. The typical user is an application engineer who inherited retrieval settings and has never seen evidence for them, or a small team deciding whether a reranker swap is worth shipping.

Not a fit today if you store vectors outside Qdrant (one search adapter exists; it maps configs to Qdrant queries with RRF fusion), if you want hosted no-code tooling, or if you want prompt tuning. ragloop tunes retrieval parameters, and non-keyword judges stay gated behind a benchmark that has not run yet.

## How does it benefit me?

- Measured lift, reproducible: +10.1 to +13.2 percent composite (recall@k plus nDCG@k, equally weighted) across four public corpora, read from committed snapshots.
- False wins caught before they ship: rejected experiments are first-class ledger records with both passes recorded.
- Minutes to first value: clone, sync, init, dry run. No index and no model needed for the demo.
- A defense-ready audit trail: both isolation passes per experiment, plus snapshots and a compare mode that fails on regression.
- Free and local: deterministic keyword judge, local embedder, CPU-only runs.

## Can it run on free notebook platforms (Colab, Kaggle)?

Yes, within their free tiers, with two adjustments.

Docker is unavailable on both platforms, so run Qdrant one of two ways: download the standalone binary inside the session and start it on port 6333, or point `qdrant_url` at a free Qdrant Cloud cluster (1 GB). Storage sizing: FiQA-2018's full 38,918-document corpus with dense and sparse vectors is roughly 300 to 400 MB, well inside 1 GB; SciFact-scale corpora hold about 5,000 documents.

Sessions are ephemeral, so models re-download each time (about 4.6 GB for the BGE-M3 embedder and reranker) unless you persist them to Kaggle's 20 GB working directory. The indexer is resume-safe: it skips point IDs already stored, so an interrupted session loses nothing already indexed. Ledgers and snapshots are small JSONL and JSON files; download them after each run.

Budget: model download and CPU embedding dominate the wall time. The NFCorpus receipt in `benchmarks/nfcorpus/` is the worked proof: Qdrant binary in-session, 3,633 passages indexed, full four-experiment loop, about 7.8 hours on the free CPU tier. SciFact-scale corpora run shorter. Kaggle's published quota is about 30 GPU hours per week (two T4s, 12-hour sessions, 30 GB RAM); that quota counts GPU sessions, and CPU-only notebooks do not draw it down. Colab free gives dynamic quotas, sessions up to 12 hours, and about 12.7 GB RAM. CUDA changes speed, not scores; the committed receipts ran CPU-pinned, so a reproduced run should state which device it used.

The committed notebook, `notebooks/kaggle-nfcorpus-receipt.ipynb`, targets Kaggle: the receipt ran there, and its paths assume `/kaggle`. No Colab variant exists yet; porting it means replacing those paths with Colab equivalents and re-running the receipt. A Colab receipt stays low priority by design: Colab is also Linux x86_64, so it proves the same platform axis as the Kaggle receipt, while its ~12.7 GB of RAM, idle disconnects, and Drive-mounted artifacts make the same run slower and more fragile. A Colab notebook makes sense later as an onboarding artifact if users ask for one.

## Is it portable?

Apart from Qdrant, yes. The core loop installs torch-free from a handful of universal wheels and runs on modest hardware. The optional embedder stack (torch, FlagEmbedding, sentence-transformers) ships wheels for Linux, macOS, and Windows on x86_64 and ARM64; CPU works everywhere, CUDA on NVIDIA. Data is plain files throughout: YAML config, YAML or JSON golden sets, JSONL ledger, JSON snapshots. The source carries no OS-specific code.

The one real seam is the vector store. The qdrant-client imports sit in four modules (search adapter, indexer, local model packaging, CLI wiring). The gate, judges, scoring, ledger, eval, and golden-set layers are store-independent, but there is no public store interface yet; porting to another vector database means writing an adapter and re-running the receipts on it.

## What are the honest limits?

- Version 0.1. The structure, gate, ledger, and live path work; the judge benchmark on a public golden set is still open.
- Receipts are public BEIR corpora (50 to 500 judged questions), not private corpora, and gains are relative composite scores, not business metrics.
- The search adapter speaks Qdrant: corpus-agnostic, not yet store-agnostic.
- The NFCorpus receipt is a Linux x86_64 run (free Kaggle CPU notebook, `benchmarks/nfcorpus/provenance.json`). Windows and ARM64 run receipts don't exist yet; beyond Linux and macOS, portability is by construction (universal wheels, hermetic offline tests), not yet by receipt.
