"""Provenance stamp for every generated artifact.

Answers "why did this number change" — records when the run happened, against
which library versions and code revision, and for which point-in-time date.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
# Paths whose changes alter the numbers. Evidence packs and caches are output.
CODE_PATHS = ("src", "config", "requirements.txt")


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            cwd=_REPO,
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _git_dirty(repo: Path = _REPO) -> bool | None:
    """True if code under CODE_PATHS differs from HEAD (edits or new files).

    Without it, every pack built from an uncommitted tree carries the same sha
    as the clean commit. None when git is unavailable or `repo` is not a repo.
    """
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *CODE_PATHS],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=repo,
        )
        return bool(out.stdout.strip()) if out.returncode == 0 else None
    except Exception:
        return None


def run_meta(as_of: str | None = None, **extra) -> dict:
    try:
        import yfinance as yf

        yf_ver = getattr(yf, "__version__", "unknown")
    except Exception:
        yf_ver = "not-installed"
    try:
        import pandas as pd

        pd_ver = pd.__version__
    except Exception:
        pd_ver = "not-installed"

    meta = {
        "generated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "as_of": as_of,
        "point_in_time": as_of is not None,
        "python": platform.python_version(),
        "yfinance": yf_ver,
        "pandas": pd_ver,
        "git_sha": _git_sha(),
        "git_dirty": _git_dirty(),
        "argv": " ".join(sys.argv),
    }
    meta.update(extra)
    return meta


def write_sidecar(artifact_path: str | Path, meta: dict) -> Path:
    """Write <artifact>.meta.json next to the artifact."""
    p = Path(artifact_path)
    side = p.with_suffix(p.suffix + ".meta.json")
    side.write_text(json.dumps(meta, indent=2))
    return side
