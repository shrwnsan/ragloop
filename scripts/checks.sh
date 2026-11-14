#!/bin/bash
# Content-policy gate. Runs in CI (content-gate job) and locally via the
# forbidden-terms pre-commit hook.
#
# The deny-list is data, not code: newline-separated grep -E patterns read
# from FORBIDDEN_TERMS or ~/.config/ragloop/forbidden-terms. This script
# holds no literal terms, and its own file is excluded from the scan, so
# the gate cannot match itself.

cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)" || exit 1

if [ -n "${FORBIDDEN_TERMS:-}" ]; then
  terms="$FORBIDDEN_TERMS"
elif [ -f "$HOME/.config/ragloop/forbidden-terms" ]; then
  terms="$(cat "$HOME/.config/ragloop/forbidden-terms")"
else
  echo "content-gate: no deny-list configured, skipping"
  exit 0
fi

fail=0
while IFS= read -r term; do
  [ -z "$term" ] && continue
  matches="$(git grep -lE "$term" -- ':!uv.lock' ':!scripts/checks.sh')"
  status=$?
  if [ "$status" -eq 0 ]; then
    echo "FAIL: forbidden pattern matched in tracked files:"
    echo "$matches"
    fail=1
  elif [ "$status" -gt 1 ]; then
    echo "FAIL: malformed deny-list pattern (git grep exited $status)"
    fail=1
  fi
done <<<"$terms"

if [ "$fail" -ne 0 ]; then
  echo ""
  echo "content-gate: failed. Fix the files above, or correct the deny-list."
  exit 1
fi

echo "content-gate: clean"
