#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): ruff-fix and ruff-format the .py file Claude just
# edited, if it is one `make lint` covers (src/, config/, tests/). Lint errors ruff
# cannot fix are sent back to Claude (exit 2) so it fixes them in the same turn.
set -u
root="${CLAUDE_PROJECT_DIR:-$(pwd)}"
f=$(jq -r '.tool_input.file_path // empty')

case "$f" in
  "$root"/src/*.py | "$root"/config/*.py | "$root"/tests/*.py) ;;
  *) exit 0 ;;
esac
[ -f "$f" ] || exit 0

ruff="$root/.venv/bin/ruff"
# --force-exclude: respect pyproject excludes (config/etf_universe.py keeps its
# hand-aligned table) even though the path is passed explicitly.
"$ruff" check --fix --force-exclude --quiet "$f" 1>&2
rc=$?
"$ruff" format --force-exclude --quiet "$f" 1>&2
[ "$rc" -eq 0 ] || exit 2
