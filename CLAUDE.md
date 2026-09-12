# CLAUDE.md

Guidance for AI agents (Claude Code) working in this repo. Keep it short and true.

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

## The one rule

**Code fetches and computes facts. It never scores, ranks, labels, or recommends.**

- Allowed in code: downloads, and math that is the same for everyone (RSI, SMA,
  returns %, drawdown, ATR, ratio spreads, mechanical swing pivots, factual
  crossover dates).
- Not allowed in code: composite scores, weighted rankings, "bullish / cheap /
  attractive" labels, sorting the universe by a quality metric, buy/sell logic.
  All of that is the analyst's / Claude's job, done from the tables at runtime.
- If you catch yourself writing magic-number weights or a `*_score()` function,
  stop — that belongs in the conversation, not the repo.

A prior `screener.py` had a `composite_score()` with hand-tuned weights; it was
removed on purpose. Do not reintroduce that pattern.

## Environment — read before running anything

- **Always use `.venv/bin/python`**, never bare `python`. Bare `python` on this
  machine is 3.14 with a broken `ensurepip`; the venv is **python 3.13**.
- First-time setup:
  ```bash
  /usr/local/bin/python3.13 -m venv .venv
  .venv/bin/pip install -r requirements.txt
  .venv/bin/python -m ipykernel install --user --name portfolio-management
  ```
- `requirements.txt` is the dependency source of truth here and it is tested.
  If you add a dependency, add it there and re-run `make test`. Do not switch the
  project to a different package manager without being asked.

## Commands

```bash
make brief       # FULL evidence pack -> analysis/runs/<date>/   ← start here
make test        # pytest — analytics/fundamentals/schema/config, offline
make lint        # ruff check + format --check
make macro       # macro measurements   (ARGS="--md" for the LLM digest)
make collect     # price/trend facts only -> data/etf_facts.*  (~40s, network)
make fundamentals T="GDXJ COPX"   # business-demand metrics from constituents
make profile T=GDXJ               # deep profile one ETF
make nb          # execute notebooks/cio_analysis.ipynb headless
```

`make brief` is the entry point for any analysis. It writes a dated, immutable
folder under `analysis/runs/` — past runs are never overwritten, so never quote
an old run's figures as current.

Direct equivalents if `make` is unavailable: `.venv/bin/python -m pytest`,
`.venv/bin/ruff check src config tests`, `.venv/bin/python src/<module>.py`.

## Layout

| path | role |
|------|------|
| `src/brief.py` | **entry point.** `build()` regenerates the whole evidence pack into `analysis/runs/<date>/`. |
| `src/fundamentals.py` | **business-demand layer.** Constituent-weighted growth, margins, ROE, profitable share, forward-vs-trailing P/E — reported weighted **and** median. |
| `src/analytics.py` | deterministic indicator math. No I/O, no scoring. Add a new *calculation* here. Includes `as_of()` (the point-in-time gate) and `rrg_coordinates()` (Relative Rotation Graph). |
| `src/collect.py` | `collect_watchlist(as_of=None)` → one raw-fact row per ETF. `write_all()` → `data/etf_facts.{csv,json,md}` + `.meta.json`. On-disk OHLCV cache under `data/.cache/` (TTL from run.yaml). Rows sorted by ticker. |
| `src/fund_profile.py` | `profile(ticker, as_of=None)` → holdings, sector mix, indicator values for one fund. |
| `src/macro.py` | `snapshot(as_of=None)` → yield / curve / DXY / VIX / credit / commodity levels + changes + arithmetic spreads. |
| `src/schemas.py` | pandera schemas. `collect_watchlist` validates OHLCV input + the fact table output; a yfinance shape change raises instead of corrupting silently. |
| `src/digest.py` | `facts_digest()` / `macro_digest()` → compact markdown + a units legend, for pasting into a prompt. `METRIC_LEGEND` is the source of truth for column meanings. |
| `src/runmeta.py` | provenance stamp (utc time, lib versions, git sha, `as_of`) written as a `.meta.json` sidecar next to every artifact. |
| `src/data_fetcher.py` | generic OHLCV downloader + disk cache. General-purpose, not ETF-specific. |
| `config/watchlist.yaml` | **editable ETF list** — pure data, `ticker` + your tags. Edit freely, no code change. |
| `config/run.yaml` | run parameters — periods, windows, RRG settings, benchmarks, macro proxies, cache TTL. |
| `config/etf_universe.py` | thin YAML loader exposing `ETF_UNIVERSE`, `RUN_CONFIG`, `universe_tickers()`, `BENCHMARKS`, `MACRO_PROXIES`. |
| `notebooks/` | `demo.ipynb` (data_fetcher), `cio_analysis.ipynb` (evidence pack; analyst names tickers to chart / detail). |
| `docs/DATA_SOURCES.md` | live/blocked status of every data source + MCP tool (tested 2026-08-29). |
| `docs/TECHNIQUES.md` | notes on comparable projects + which techniques this repo borrowed. |
| `data/` | generated output + cache. Git-ignored. Never commit. |

## Point-in-time / look-ahead

- `analytics.as_of(series_or_df, "YYYY-MM-DD")` truncates to rows on/before that
  date. It is the **single gate** — call it once at the top of a pipeline, never
  sprinkle date filters downstream.
- `collect_watchlist`, `profile`, and `macro.snapshot` all take `as_of=`. When
  set, fund holdings / AUM / sector mix are skipped (yfinance keeps no history).
- Any normalization must be rolling (see `rrg_coordinates`), never fit on the
  whole series — that leaks the future into the past.

## Conventions

- `snake_case` functions/vars, `PascalCase` classes, `UPPER_CASE` constants.
- Type hints on public functions. `from __future__ import annotations` at top.
- Windows / periods are **parameters with conventional defaults** (RSI 14,
  252 trading days) or read from `config/run.yaml` — never inline literals in logic.
- Each function's docstring states plainly whether its output is a fact.
- Indicator functions take a price `Series`/`DataFrame` with an ascending
  `DatetimeIndex` and return plain numbers or small frames.
- New output column? Add its unit/meaning to `digest.METRIC_LEGEND` and, if it
  has an invariant worth guarding, to `schemas.ETF_FACTS_SCHEMA`.

## Data sources (summary — full detail in `docs/DATA_SOURCES.md`)

- **In code:** yfinance only (keyless). Real history up to the simulated "today"
  (~2026-08-29 in this environment — prices are not stale, they are 2026).
- **Agent-side (MCP), not callable from the venv:** FMP (`quote` single +
  `economics` only; `chart` / `etfAndMutualFunds` / `technicalIndicators` /
  `batch-quote` are plan-gated → ACCESS DENIED, do not retry), Massive Market Data
  (aggs + reference work; `ratios` and `etf-global/fund-flows` → 403),
  Bigdata.com (`find_securities` works; search/tearsheets need OAuth),
  TradingView (needs a chart loaded first).
- **Fund flows are unobtainable from code.** `get_shares_full()` returns `None`.
  etf.com and etfdb.com return **403 on direct fetch** — they surface only through
  web *search* snippets, which blend providers and as-of dates. Label accordingly.
- Full routing table with every gap and its workaround: `docs/AI_PLAYBOOK.md` §4.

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

## Off-limits without explicit instruction

- Adding any scoring / ranking / recommendation logic to `src/`.
- Rewriting the dependency workflow (venv + `requirements.txt`).
- Committing anything under `data/` or `.venv/`.
- Deleting or reordering `config/etf_universe.py` entries — that list is the
  user's, propose changes rather than making them.
