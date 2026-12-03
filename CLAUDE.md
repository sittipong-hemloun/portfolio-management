@AGENTS.md

<!-- Shared guidance for every coding agent lives in AGENTS.md (Codex, Cursor and
Copilot read it directly; Claude Code and Gemini CLI read it through an import, here
and in GEMINI.md). Put only Claude Code specifics below. HTML comments are stripped
before Claude sees this file. -->

## Claude Code only

- `.claude/settings.json` enforces two AGENTS.md rules with hooks: a bare
  `python`, `python3`, `pip` or `pip3` command is blocked (use `.venv/bin/python`
  or `make`), and every `.py` file you edit is ruff-formatted and ruff-fixed right
  after the edit.
- A Stop hook runs `make check` when `src/`, `config/`, `tests/` or
  `pyproject.toml` have uncommitted changes. If it blocks, fix what it prints.

## FMP MCP server (`mcp__fmp__*`)

- `.mcp.json` registers `fmp`, FMP's remote MCP server, on the owner's Starter plan.
  Its `headersHelper`, `.claude/mcp/fmp_headers.sh`, sends `FMP_API_KEY` from `.env`
  as `X-API-Key` (in a worktree, from the main checkout's `.env`). Claude Code asks
  once to approve the project server.
- Tools missing? `claude mcp get fmp` shows why: not yet approved, or the helper
  failed. Its stderr names the cause and never prints the key.
- 23 tools, grouped by category (`quote`, `chart`, `statements`, `analyst`,
  `etfAndMutualFunds`, `economics`, ...). Each takes `endpoint` plus that endpoint's
  parameters, and date ranges are `from_date` / `to_date`. Calls over 25 s fail:
  narrow the range or `limit`.
- Read the 402 list in `docs/DATA_SOURCES.md` before calling, and do not retry a
  gated endpoint. Today those are batch quotes, ETF holdings, 13F, transcripts,
  quarterly estimates and non-US symbols.
- `market-lookup` (`docs/TOOLS.md`) still comes first: files on disk, then DuckDB,
  then a CLI, then FMP. A close from FMP used in a decision still needs a second
  source.
