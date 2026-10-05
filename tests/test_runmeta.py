"""Provenance stamp: git_dirty must say whether code differed from the sha. Offline."""

from __future__ import annotations

import os
import subprocess

import runmeta

# A git hook exports GIT_DIR / GIT_INDEX_FILE; strip them so setup never hits the real repo.
_ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env=_ENV,
    )


def _repo(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-qm", "init")
    return tmp_path


def test_git_dirty_false_on_clean_tree(tmp_path):
    assert runmeta._git_dirty(_repo(tmp_path)) is False


def test_git_dirty_true_on_modified_code(tmp_path):
    repo = _repo(tmp_path)
    (repo / "src" / "a.py").write_text("x = 2\n")
    assert runmeta._git_dirty(repo) is True


def test_git_dirty_true_on_new_untracked_module(tmp_path):
    repo = _repo(tmp_path)
    (repo / "src" / "b.py").write_text("y = 1\n")
    assert runmeta._git_dirty(repo) is True


def test_git_dirty_ignores_generated_output(tmp_path):
    """A new evidence pack is output, not a code change."""
    repo = _repo(tmp_path)
    (repo / "analysis" / "runs" / "2026-09-29").mkdir(parents=True)
    (repo / "analysis" / "runs" / "2026-09-29" / "facts.csv").write_text("x\n")
    assert runmeta._git_dirty(repo) is False


def test_git_dirty_none_outside_a_repo(tmp_path):
    assert runmeta._git_dirty(tmp_path) is None


def test_run_meta_records_git_dirty():
    assert "git_dirty" in runmeta.run_meta()
