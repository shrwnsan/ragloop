#!/usr/bin/env bash
# One-screen status of the BEIR story chain. Safe to run any time.
# Follow live output with: tail -F logs/*.log
set -u
cd "$(dirname "$0")/.."

printf '%-24s %-34s %-16s %-8s %-7s %-9s\n' STORY STAGE INDEX-PROGRESS GOLDEN LEDGER SNAPSHOT
for d in benchmarks/*/; do
  name=$(basename "$d")
  log="logs/$name.log"
  stage=$(grep '===' "$log" 2>/dev/null | tail -1 | sed 's/=== \[$name\] //; s/=== \[[^]]*\] //' | cut -c1-32)
  docs=$(grep -oE '[0-9]+/[0-9]+ embedded\+upserted' "$log" 2>/dev/null | tail -1)
  if [ -f "$d/golden.yaml" ]; then golden=$(grep -c 'id:' "$d/golden.yaml"); else golden="-"; fi
  if [ -f "$d/ledger.jsonl" ]; then ledger=$(wc -l < "$d/ledger.jsonl" | tr -d ' '); else ledger="-"; fi
  snap=$([ -f "$d/snapshot.json" ] && echo yes || echo -)
  printf '%-24s %-34s %-16s %-8s %-7s %-9s\n' "$name" "${stage:-no run}" "${docs:--}" "$golden" "$ledger" "$snap"
done
echo "---"
curl -s -m 5 localhost:6333/collections | python3 -c 'import json,sys; print("qdrant collections:", ", ".join(c["name"] for c in json.load(sys.stdin)["result"]["collections"]))' 2>/dev/null || echo "qdrant unreachable"
