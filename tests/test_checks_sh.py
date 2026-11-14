"""Smoke tests for the content-policy gate script (scripts/checks.sh)."""

import os
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "checks.sh"


def run_gate(extra_env: dict[str, Any], home: Path) -> subprocess.CompletedProcess[str]:
    """Run checks.sh with an isolated HOME and FORBIDDEN_TERMS removed."""
    env = {k: v for k, v in os.environ.items() if k != "FORBIDDEN_TERMS"}
    env["HOME"] = str(home)
    env.update(extra_env)
    return subprocess.run(
        ["bash", str(SCRIPT)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        check=False,
    )


def test_gate_skips_without_deny_list(tmp_path: Path) -> None:
    result = run_gate({}, home=tmp_path)
    assert result.returncode == 0
    assert "no deny-list configured, skipping" in result.stdout


def test_gate_passes_when_no_pattern_matches(tmp_path: Path) -> None:
    # Built at runtime: the contiguous pattern must not appear in any tracked
    # file, including this one, or the gate would match itself.
    pattern = "nonexistent" + "-smoke-term-12345"
    result = run_gate({"FORBIDDEN_TERMS": pattern}, home=tmp_path)
    assert result.returncode == 0
    assert "content-gate: clean" in result.stdout


def test_gate_fails_on_present_pattern(tmp_path: Path) -> None:
    result = run_gate({"FORBIDDEN_TERMS": "ragloop"}, home=tmp_path)
    assert result.returncode == 1
    assert "FAIL: forbidden pattern matched in tracked files:" in result.stdout
