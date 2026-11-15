#!/usr/bin/env bash
# PreToolUse hook (Bash): refuse bare `python`, `python3`, `pip`, `pip3`. On this
# machine they are Python 3.14 with a broken ensurepip; the project runs on the
# .venv (3.13). Path-qualified calls (.venv/bin/python, /usr/local/bin/python3.13)
# pass. A hook, not a permission deny rule: deny rules match the program name, so
# `Bash(python *)` also blocked .venv/bin/python.
set -u
cmd=$(jq -r '.tool_input.command // empty')

# The bare word at the start of a line, or right after ; & | ( ` or $( ,
# optionally behind `env` or `sudo`.
bare='(^|[;&|(`]|\$\()[[:space:]]*((sudo|env)[[:space:]]+)*(python3?|pip3?)([[:space:]]|$)'
if printf '%s\n' "$cmd" | grep -Eq "$bare"; then
  echo "Bare python/pip here is Python 3.14 with a broken ensurepip. Use .venv/bin/python, .venv/bin/pip, or a make target." >&2
  exit 2
fi
exit 0
