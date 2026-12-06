@./AGENTS.md

<!-- Shared guidance for every coding agent lives in AGENTS.md; Gemini CLI reads it
through the import above. Put only Gemini CLI specifics below. Do not also list
AGENTS.md in `context.fileName`: it would load twice. -->

## Gemini CLI only

Claude Code enforces the rules below with hooks (`.claude/settings.json`). Gemini CLI
has no hooks here, so follow them by hand:

- Never run bare `python`, `python3`, `pip` or `pip3`: on this machine they are
  Python 3.14 with a broken `ensurepip`. Use `.venv/bin/python`, `.venv/bin/pip` or
  a `make` target.
- After editing a `.py` file under `src/`, `config/` or `tests/`, run
  `.venv/bin/ruff check --fix --force-exclude <file>` and
  `.venv/bin/ruff format --force-exclude <file>` on that file only. Never run ruff
  on the whole tree: another session edits this repo at the same time.
- Before calling code work done, run `make check` if `src/`, `config/`, `tests/`,
  `pyproject.toml`, `Makefile` or `requirements.txt` has uncommitted changes. Fix
  what it prints.
- After writing an `analysis/runs/<date>/picks.json`, run `make check-picks`.

Workflows that Claude Code loads as skills are plain Markdown here. Read the file
and follow it:

- Testing a new Beat-QQQ idea ("can X beat QQQ?"): `.claude/skills/test-idea/SKILL.md` (and `experiments/README.md`).
- A brief, new picks, "which ETFs now": `.claude/skills/cio-brief/SKILL.md`.
- A quick data question (price, holdings, valuation, flows, macro):
  `.claude/skills/market-lookup/SKILL.md`, which leads to `docs/TOOLS.md`.
- `.agents/skills/` holds older copies for Codex. The `.claude/skills/` files are
  current.
- Where a skill names a Claude tool, use Gemini's equivalent: WebSearch →
  `google_web_search`, WebFetch → `web_fetch`.

## FMP MCP server

- `.gemini/settings.json` registers `fmp`, FMP's remote MCP server, on the owner's
  Starter plan. Its `X-API-Key: $FMP_API_KEY` header is expanded from `.env`, so the
  key is in no tracked file. Never print it.
- Gemini enables project MCP servers only in a trusted folder. Trust this folder
  once (the prompt on first run, or `/permissions`). Then `gemini mcp list` should
  show `fmp` connected, and `/mcp` lists its tools.
- 23 tools, grouped by category (`quote`, `chart`, `statements`, `analyst`,
  `etfAndMutualFunds`, `economics`, ...). Each takes `endpoint` plus that endpoint's
  parameters, and date ranges are `from_date` / `to_date`. Calls over 25 s fail:
  narrow the range or `limit`.
- Read the 402 list in `docs/DATA_SOURCES.md` before calling, and do not retry a
  gated endpoint. Today those are batch quotes, ETF holdings, 13F, transcripts,
  quarterly estimates and non-US symbols.
- `docs/TOOLS.md` still comes first: files on disk, then DuckDB, then a CLI, then FMP.
  A close from FMP used in a decision still needs a second source.
- Massive, Bigdata.com and TradingView, which the docs also name, are configured for
  Claude Code, not here. In Gemini, say a source is unavailable rather than guess
  its numbers.
