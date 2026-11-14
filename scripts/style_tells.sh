#!/bin/bash
# Local-only style check: em dashes and curly quotes in markdown.
# Runs via the style-tells pre-commit hook; deliberately not wired into CI.
# Third-party files under .venv are not ours to lint.

cd "$(git rev-parse --show-toplevel 2>/dev/null || echo .)" || exit 1

hits="$(find . -name '*.md' -not -path './.venv/*' -exec grep -lE '—|[‘’“”]' {} + 2>/dev/null || true)"
if [ -n "$hits" ]; then
  echo "FAIL: em dashes or curly quotes found in markdown:"
  echo "$hits"
  exit 1
fi

echo "style-tells: clean"
