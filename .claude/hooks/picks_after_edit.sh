#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): after Claude writes a pick ledger
# (analysis/runs/<date>/picks.json), validate every ledger in that runs folder
# offline (`outcomes.py --check`). A malformed file goes back to Claude (exit 2)
# instead of surfacing later as a crash in `make outcomes`.
set -u
root="${CLAUDE_PROJECT_DIR:-$(pwd)}"
f=$(jq -r '.tool_input.file_path // empty')

case "$f" in
  "$root"/analysis/runs/*/picks.json) ;;
  *) exit 0 ;;
esac

runs_dir=$(dirname "$(dirname "$f")")
if ! out=$("$root/.venv/bin/python" "$root/src/outcomes.py" --check --runs-dir "$runs_dir" 2>&1); then
  echo "$out" | tail -5 >&2
  exit 2
fi
