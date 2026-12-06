"""CLI argument checks — subprocess, offline.

`--as-of BAD --help`: a CLI that validates --as-of exits 2 on the bad date; one
that does not reaches --help and exits 0. Nothing is fetched either way.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CLIS = [
    "brief.py",
    "collect.py",
    "fund_profile.py",
    "macro.py",
    "fred.py",
    "outcomes.py",
    "watch.py",
    "growth_replay.py",
    "pillar_check.py",
    "beat_qqq_test.py",
    "lab/registry.py",
]


@pytest.mark.parametrize("script", CLIS)
def test_cli_rejects_unpadded_as_of(script):
    r = subprocess.run(
        [sys.executable, f"src/{script}", "--as-of", "2026-9-5", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 2, r.stdout[-300:]
    assert "--as-of" in r.stderr
