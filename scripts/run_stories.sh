#!/usr/bin/env bash
# P0.5 BEIR benchmark stories: seed a Qdrant collection from a BEIR corpus,
# convert qrels to a golden set, run the live tuning loop, snapshot the result.
# Each story is independent; a failure marks the story and continues.
#
# Usage: scripts/run_stories.sh [story ...]   (default: all four)
set -u
cd "$(dirname "$0")/.."

# RAGLOOP_KEEP_AWAKE=1 re-executes this script under macOS caffeinate so
# system sleep cannot kill an overnight run (a suspend disconnects Qdrant
# connections and pauses embedding mid-corpus). Strictly opt-in: without
# the variable, without caffeinate (Linux, containers), or when already
# wrapped, the script runs exactly as written. Plug the machine in; -s
# needs AC power to block system sleep.
if [ "${RAGLOOP_KEEP_AWAKE:-0}" = "1" ] \
   && command -v caffeinate >/dev/null 2>&1 \
   && [ -z "${RAGLOOP_AWAKE_CHILD:-}" ]; then
  export RAGLOOP_AWAKE_CHILD=1
  exec caffeinate -is "$0" "$@"
fi

RAGLOOP=.venv/bin/ragloop
CACHE=.cache/hf
export RAGLOOP_TORCH_THREADS="${RAGLOOP_TORCH_THREADS:-6}"
mkdir -p logs "$CACHE"

RUN_ONLY=0
if [ "${1:-}" = "--run-only" ]; then
  RUN_ONLY=1
  shift
fi

story() {
  name=$1 repo=$2 collection=$3 golden_args=$4
  d="benchmarks/$name"
  mkdir -p "$d"
  log="logs/$name.log"
  {
    echo "=== [$name] start $(date '+%Y-%m-%d %H:%M:%S')"
    if [ "$RUN_ONLY" = "1" ]; then
      echo "=== [$name] run-only: reusing the existing seed and golden set"
    else
      echo "=== [$name] indexing $repo into collection '$collection'"
      $RAGLOOP index --repo "$repo" --collection "$collection" --device cpu \
        --batch-size 32 --cache-dir "$CACHE" \
        || { echo "=== [$name] INDEX FAILED"; return 1; }
      echo "=== [$name] writing golden set"
      # shellcheck disable=SC2086
      $RAGLOOP beir-golden --repo "$repo" --output "$d/golden.yaml" \
        --cache-dir "$CACHE" $golden_args \
        || { echo "=== [$name] GOLDEN FAILED"; return 1; }
    fi
    echo "=== [$name] running the loop"
    $RAGLOOP run --config "$PWD/$d/config.yaml" \
      --ledger "$PWD/$d/ledger.jsonl" \
      || { echo "=== [$name] RUN FAILED"; return 1; }
    $RAGLOOP report --ledger "$d/ledger.jsonl" \
      --snapshot "$d/snapshot.json" \
      || { echo "=== [$name] SNAPSHOT FAILED"; return 1; }
    echo "=== [$name] complete $(date '+%Y-%m-%d %H:%M:%S')"
  } >> "$log" 2>&1
}

stories=${*:-"scifact nanobeir-nanoscifact nanobeir-nanofiqa2018 fiqa2018"}
for s in $stories; do
  case "$s" in
    scifact)                story scifact BeIR/scifact scifact "--split test" ;;
    nanobeir-nanoscifact)   story nanobeir-nanoscifact zeta-alpha-ai/NanoSciFact nanoscifact "--split train" ;;
    nanobeir-nanofiqa2018)  story nanobeir-nanofiqa2018 zeta-alpha-ai/NanoFiQA2018 nanofiqa2018 "--split train" ;;
    fiqa2018)               story fiqa2018 BeIR/fiqa fiqa2018 "--split test --sample 500 --seed 0" ;;
    nfcorpus)               story nfcorpus BeIR/nfcorpus nfcorpus "--split test" ;;
    *) echo "unknown story: $s"; exit 2 ;;
  esac
done
echo "=== all stories finished $(date '+%Y-%m-%d %H:%M:%S')"
