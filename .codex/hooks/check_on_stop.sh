#!/usr/bin/env bash
# Stop hook: when code has uncommitted changes, `make check` (lint + typecheck +
# tests, offline) must pass before Claude ends its turn. Exit 2 sends the failure
# back to Claude. Analysis-only turns (no code changes) skip it, and a tree state
# that already passed is not re-checked.
set -u
cd "${CLAUDE_PROJECT_DIR:-$(pwd)}" || exit 0
cat >/dev/null  # hook input JSON is not needed

paths=(src config tests pyproject.toml Makefile requirements.txt)
[ -n "$(git status --porcelain --untracked-files=all -- "${paths[@]}")" ] || exit 0

# Fingerprint of the current code state: tracked diff + untracked file contents.
stamp=$(
  {
    git diff HEAD -- "${paths[@]}"
    git ls-files -z --others --exclude-standard -- "${paths[@]}" |
      while IFS= read -r -d '' f; do printf '%s\n' "$f"; cat "$f"; done
  } | shasum | cut -d' ' -f1
)
passed=$(git rev-parse --git-path claude-check-passed)  # inside .git: never committed
if [ -f "$passed" ] && [ "$(cat "$passed")" = "$stamp" ]; then
  exit 0
fi

if out=$(make -s check 2>&1); then
  echo "$stamp" >"$passed"
  exit 0
fi
{
  echo "make check failed — fix this before finishing:"
  echo "$out" | tail -60
} >&2
exit 2
