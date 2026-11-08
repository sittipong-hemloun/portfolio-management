@AGENTS.md

<!-- Shared guidance for every coding agent lives in AGENTS.md (Codex, Cursor and
Copilot read it directly; Claude Code reads it through the import above). Put only
Claude Code specifics below. HTML comments are stripped before Claude sees this file. -->

## Claude Code only

- `.claude/settings.json` enforces two AGENTS.md rules with hooks: a bare
  `python`, `python3`, `pip` or `pip3` command is blocked (use `.venv/bin/python`
  or `make`), and every `.py` file you edit is ruff-formatted and ruff-fixed right
  after the edit.
- A Stop hook runs `make check` when `src/`, `config/`, `tests/` or
  `pyproject.toml` have uncommitted changes. If it blocks, fix what it prints.
