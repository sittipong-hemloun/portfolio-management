#!/usr/bin/env bash
# headersHelper for the `fmp` server in .mcp.json (Claude Code).
#
# Prints {"X-API-Key": "..."} for Financial Modeling Prep's remote MCP server.
# The key comes from FMP_API_KEY in the environment, else from the repo's
# git-ignored .env (found from this script's own location, not the cwd).
# The key goes to stdout only, as the header JSON Claude Code reads; never echo it
# anywhere else.
set -euo pipefail

key="${FMP_API_KEY:-}"
if [ -z "$key" ]; then
  repo="$(cd "$(dirname "$0")/../.." && pwd)"
  env_file="$repo/.env"
  if [ ! -r "$env_file" ]; then
    # A git worktree (.claude/worktrees/*) has no .env: use the main checkout's.
    common="$(git -C "$repo" rev-parse --path-format=absolute --git-common-dir 2>/dev/null || true)"
    [ -n "$common" ] && env_file="$(dirname "$common")/.env"
  fi
  if [ ! -r "$env_file" ]; then
    echo "fmp_headers: FMP_API_KEY is not set and no .env was found" >&2
    exit 1
  fi
  key="$(sed -n 's/^[[:space:]]*FMP_API_KEY[[:space:]]*=[[:space:]]*//p' "$env_file" \
    | head -1 \
    | sed -e 's/[[:space:]]*#.*$//' -e 's/[[:space:]]*$//' -e "s/^[\"']//" -e "s/[\"']\$//")"
fi

case "$key" in
  '' | *[!A-Za-z0-9]*)
    echo "fmp_headers: FMP_API_KEY is empty or not alphanumeric (fill it in .env)" >&2
    exit 1
    ;;
esac

printf '{"X-API-Key":"%s"}\n' "$key"
