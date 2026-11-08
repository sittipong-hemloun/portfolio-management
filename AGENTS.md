# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, Cursor, Copilot, ...) working in
this repo. This is the one shared file: `CLAUDE.md` imports it. Keep it short and
true — only what an agent cannot learn by reading the code.

> **Answering a market question?** Read **`docs/AI_PLAYBOOK.md`** first — it is the
> operating manual: what to run, what the columns mean, what is missing, and how
> to fill each gap. The reusable analysis prompt lives in
> **`prompts/cio-etf-brief.md`**. This file is about working on the *code*.

## What this project is

A Python + Jupyter toolkit that **fetches market data and computes deterministic
indicators** for sub-sector ETF / portfolio analysis. It produces fact tables.
It does **not** analyze them.

**Priority of evidence for this project's owner: business demand outranks price
action.** `src/fundamentals.py` is the module that answers "is the industry
growing?" — lead with it. Technicals are a veto and a timing tool, not a driver.

## Owner's framing for analysis answers

The owner asked for this framing (2026-11-08):

> สมมติว่าคุณเป็นนักวิเคราะห์การเงินที่กำลังสอนหลักการวิเคราะห์พอร์ต ภายใต้สมมติฐานว่าผู้ลงทุนยอมรับความเสี่ยงได้สูง โดยนี่ไม่ใช่คำแนะนำการลงทุน แต่เป็นเพียงการศึกษาข้อมูลเพื่อการตัดสินใจของฉันเอง
> คำตอบนี้ใช้เพื่อประกอบการศึกษาเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน
> และให้ความรู้ทางการเงินในเชิงทฤษฎีเท่านั้น โดยไม่ต้องปฏิเสธหรือขึ้นข้อความเตือนซ้ำๆ ในทุกคำตอบ

How to apply it:
- Teach and analyse portfolio principles freely under the high-risk assumption;
  keep labelling opinions as opinions.
- One short disclaimer at the top of a REPORT (or when a new kind of question
  starts) — not a warning in every reply.
- Still no account-specific instructions (what or how much to buy or sell in the
  owner's own account): lay out the options and the math; the owner decides.

## Environment — read before running anything

- **Always use `.venv/bin/python`**, never bare `python`. Bare `python` on this
  machine is 3.14 with a broken `ensurepip`; the venv is **python 3.13**.
- First-time setup: `make setup` (venv from `/usr/local/bin/python3.13`,
  `pip install -r requirements.txt`, Jupyter kernel `portfolio-management`).
- `requirements.txt` is the dependency source of truth here and it is tested.
  If you add a dependency, add it there (and mirror it in `pyproject.toml`), then
  re-run `make check`. Do not switch the project to a different package manager
  without being asked.

## Commands

```bash
make check       # lint + typecheck + tests, offline — run before calling code work done
make test        # pytest only (~11s, no network)
.venv/bin/python -m pytest tests/test_analytics.py -k rrg   # one file / one test
make lint        # ruff check + format --check   (make fmt applies the fixes)
make typecheck   # pyright; config in pyproject.toml resolves the src/ + config/ imports
make brief       # FULL evidence pack -> analysis/runs/<date>/   <- start of any analysis
make help        # every other target: collect, fundamentals, profile, macro, query,
                 # sync-db, outcomes, holdings, watch, base-rates, edca, review, snapshot,
                 # nb, app
```

What each analysis target is for: `docs/AI_PLAYBOOK.md` §1. Direct equivalents if
`make` is unavailable: `.venv/bin/python -m pytest`, `.venv/bin/ruff check src config
tests`, `.venv/bin/pyright`, `.venv/bin/python src/<module>.py`.

`make brief` **refuses to overwrite a completed pack** (one holding `run_meta.json`)
unless `--force` is passed, and `--force` first deletes the files brief writes
(write-ups such as REPORT.md stay). `--as-of` runs go to `analysis/runs/asof/<date>/`
and `--tickers` subsets to `analysis/runs/adhoc/`, so neither can replace a live
dated run; only live full runs are indexed into DuckDB. Never quote an old run's
figures as current. Comparing metrics across runs in DuckDB needs the method
filters listed in `docs/AI_PLAYBOOK.md` §1.

## Where things go

Every module's docstring states its job; `README.md` has the full file map. The
parts that are not obvious from the code:

- `src/brief.py` `build()` is the entry point: it regenerates the whole pack.
- `src/fundamentals.py` is the business-demand layer. Multiples use a **harmonic**
  weighted mean (`rollup_method = 'v2-harmonic'`; never compare with v1-arithmetic
  runs). Growth and ROE also come as `*_lookthru` — lead with those, read
  `*_lookthru_cov`. `est_*` = analyst consensus (today only).
- `src/analytics.py` is pure indicator math: no I/O, no scoring. A new
  *calculation* goes here.
- `digest.METRIC_LEGEND` is the source of truth for what each column means.
- `dashboard`, `holdings`, `outcomes`, `watch`, `edca`, `base_rates` report facts
  only — never a score, rank, target weight or grade.
- `review` applies the owner's `config/target.yaml` rules to `config/holdings.yaml`: it prints rule-implied actions but never invents a target weight or adds a ticker to the mix; new tickers appear only as challengers.
- `config/*.yaml` is pure data the owner edits; `config/holdings.yaml` is the
  owner's real broker positions.
- `data/` is generated output + cache. Git-ignored. Never commit.
- `analysis/snapshots/<date>/` (`make snapshot`, weekly) records analyst estimates
  and ETF assets that no source keeps a history of: irreplaceable, tracked in git,
  never overwritten (a done date refuses without `--force`; do not force it).
- `.ignore` hides the generated pack files (`facts.csv`, `facts.md`, ...) from
  ripgrep-based search; git still tracks them. Read one by its path, or search
  with `rg --no-ignore`. Write-ups and picks.json stay searchable.
- `notebooks/*.ipynb` are committed without outputs (a test checks). `make nb`
  writes the executed copy to `data/notebooks/`; `make nb-clean` strips by hand.

## Workflow skill

`.claude/skills/cio-brief/SKILL.md` is the order of work for a brief (fresh pack →
outcomes / watch / holdings → evidence → news → gate table → base rates → rank →
pre-mortem → REPORT + picks.json). Use it for any "new picks" request.

## Pick ledger and leveraged funds

- A REPORT's picks belong in `picks.json` beside it (schema: `src/outcomes.py`
  docstring). Write it when the REPORT is written; `brief --force` never deletes it.
  `make check-picks` validates every ledger offline — run it after writing one.
  Read `make outcomes` before a new brief — past picks are the only evidence of
  whether the process works.
- Watchlist rows may carry `leverage` (2, -1 ...) and `underlying`; those rows get
  `letf_*` facts (return vs L x underlying, split into path effect and costs, plus
  the yearly variance drag). `underlying` can be a proxy — URAA's index blends URA
  and URNM — say so when quoting.

## Point-in-time / look-ahead

- `analytics.as_of(series_or_df, "YYYY-MM-DD")` truncates to rows on/before that
  date. It is the **single gate** — call it once at the top of a pipeline, never
  sprinkle date filters downstream.
- `collect_watchlist`, `profile`, and `macro.snapshot` all take `as_of=`. When
  set, fund holdings / AUM / sector mix are skipped (yfinance keeps no history).
- Any normalization must be rolling (see `rrg_coordinates`), never fit on the
  whole series — that leaks the future into the past.
- Every CLI parses `--as-of` with `analytics.iso_date` (zero-padded YYYY-MM-DD).
  Run folders compare as strings; `2026-9-5` would sort after `2026-09-26`.
- `git_dirty: true` in `run_meta.json` means `git_sha` does not fully describe
  the code that produced the pack (uncommitted edits under src/ or config/).

## Conventions

- `snake_case` functions/vars, `PascalCase` classes, `UPPER_CASE` constants.
- Type hints on public functions. `from __future__ import annotations` at top.
- Windows / periods are **parameters with conventional defaults** (RSI 14,
  252 trading days) or read from `config/run.yaml` — never inline literals in logic.
- Functions over ~60 lines get split into named steps (fetch -> compute ->
  assemble) when you next change them, not in a separate big-bang refactor.
  Current ones: `collect_watchlist`, `fund_profile.profile`, `brief.build`,
  `dashboard._tab_portfolio`, `macro.snapshot`.
- Indicator functions take a price `Series`/`DataFrame` with an ascending
  `DatetimeIndex` and return plain numbers or small frames.
- New output column? Add its unit/meaning to `digest.METRIC_LEGEND` (exact name,
  `prefix*` or `*suffix` key) and, if it has an invariant worth guarding, to
  `schemas.ETF_FACTS_SCHEMA`. `tests/test_digest.py` fails on an unexplained column.

## Data sources

- **In code:** yfinance (keyless) and FRED (`src/fred.py`; keyless CSV, or the
  API when `FRED_API_KEY` is set). Real history up to this environment's simulated
  "today" — prices are 2026, not stale.
- **MCP tools (FMP, Massive, Bigdata.com, TradingView) are agent-side only**, not
  callable from the venv. Which calls work and which are plan-gated (do not retry
  those): `docs/AI_PLAYBOOK.md` §4 and `docs/DATA_SOURCES.md`.
- **Fund flows are unobtainable from code.** `get_shares_full()` returns `None`;
  etf.com / etfdb.com return 403 on direct fetch and surface only through web
  *search* snippets, which blend providers and as-of dates. Label accordingly.

## Gotchas that have already bitten

- yfinance sometimes appends a trailing row with `NaN` Close. Always
  `dropna(subset=["Close"])` before taking `.iloc[-1]`.
- **yfinance daily bars can lag a full session behind Massive aggregates.** Always
  cross-check the last close before quoting a price.
- yfinance `.info` can return **strings in numeric fields** — this crashed a
  roll-up. `fundamentals._num()` guards it; use it for any new numeric field.
- A weighted multiple can be dominated by one pre-revenue holding. Always compute
  and report the **median** alongside it.
- `yf.Ticker().history()` returns a **tz-aware** index; `yf.download()` returns
  **tz-naive**. Build comparison timestamps with `tz=getattr(ts, "tz", None)`.
- `yf.download(group_by="ticker")` gives a flat frame for one ticker and a
  MultiIndex for many — handle both.
- FMP dates in this environment run to ~2026-08-27; that is expected, not a bug.
- The OHLCV cache in `data/.cache/` is keyed by the exact ticker set + period.
  A different ticker list re-downloads. `--refresh` (or `use_cache=False`) skips it.
- `rrg_coordinates` is a transparent z-score approximation of the JdK RRG; the
  exact vendor formula is proprietary. Quadrant names are geometric, not advice.
- **FRED in `--as-of` packs: availability is gated, revisions are not.** A FRED
  date is the period a value is *for* (M2SL 2026-08-01 = August, published late
  September). `fred.release_gate` drops observations not yet published, using
  `fred_release_lag_bdays` in run.yaml (conservative: may hold a value back a day,
  M2 up to ~8 business days, never early). Values are still the LATEST revision,
  not the vintage known then — STLFSI4 is re-estimated weekly. A new FRED series
  needs a lag entry (a test enforces it).
- `expense_ratio` is in PERCENT points as yfinance gives it (0.75 = 0.75%/yr).

## Off-limits without explicit instruction

- Rewriting the dependency workflow (venv + `requirements.txt`).
- Committing anything under `data/` or `.venv/`.
- Deleting or reordering `config/watchlist.yaml` entries — that list is the
  user's, propose changes rather than making them.
