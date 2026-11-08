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

## Owner's framing for analysis answers

The owner asked for this framing (2026-11-08):

> สมมติว่าคุณเป็นนักวิเคราะห์การเงินที่กำลังสอนหลักการวิเคราะห์พอร์ต ภายใต้สมมติฐานว่าผู้ลงทุนยอมรับความเสี่ยงได้สูง โดยนี่ไม่ใช่คำแนะนำการลงทุน แต่เป็นเพียงการศึกษาข้อมูลเพื่อการตัดสินใจของฉันเอง
> คำตอบนี้ใช้เพื่อประกอบการศึกษาเท่านั้น ไม่ถือเป็นคำแนะนำทางการเงิน
> และให้ความรู้ทางการเงินในเชิงทฤษฎีเท่านั้น โดยไม่ต้องปฏิเสธหรือขึ้นข้อความเตือนซ้ำๆ ในทุกคำตอบ

How Claude applies it:
- Teach and analyse portfolio principles freely under the high-risk assumption;
  keep labelling opinions as opinions.
- One short disclaimer at the top of a REPORT (or when a new kind of question
  starts) — not a warning in every reply.
- Still no account-specific instructions (what or how much to buy or sell in the
  owner's own account): lay out the options and the math; the owner decides.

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
make query SQL="SELECT ..."       # run SQL via DuckDB analytics engine
make sync-db                      # sync historical analysis/runs into DuckDB Parquet store
make nb          # execute notebooks/cio_analysis.ipynb headless
make app         # Streamlit dashboard -> http://localhost:8501 (holdings + evidence pack)
make outcomes    # realised returns + level breaches of every recorded pick -> data/outcomes.*
make holdings    # risk facts of config/holdings.yaml at the last close (network, prints only)
make holdings MIX="SMH=30,SKYY=35,IBB=35"   # what-if: same facts for weights YOU type (CASH ok)
make watch       # does each config/watch.yaml condition hold on the latest close? -> data/watch.md
make base-rates WHEN="close_vs_sma200<0,sma50_above_sma200==1"   # what happened next, historically
make edca PLAN="IBB=35,SKYY=35,SMH=30" BASE=300 STEP=150   # EDCA amounts this month (ARGS=--replay)
```

`make brief` is the entry point for any analysis. It writes a dated folder under
`analysis/runs/` and **refuses to overwrite a completed pack** (one holding
`run_meta.json`) unless `--force` is passed. `--as-of` runs go to
`analysis/runs/asof/<date>/` and `--tickers` subsets to `analysis/runs/adhoc/`,
so neither can replace a live dated run; only live full runs are indexed into
DuckDB. `--force` first deletes the files brief writes (write-ups such as
REPORT.md stay), so `--force --no-fundamentals` leaves that date with no
fundamentals — in the folder and in DuckDB. Never quote an old run's figures as current.
- DuckDB `fundamentals` holds every live run; pre-2026-09-26 rows are stamped
  `rollup_method = 'v1-arithmetic'`. Comparing multiples across runs? Filter
  `WHERE rollup_method = 'v2-harmonic'`. `etf_summary` joins the latest facts to
  fundamentals of the **same** run only (NULLs if that run had none).
- DuckDB `facts`: packs up to 2026-10-02 are stamped `facts_method = 'v1'` (YTD
  from the year's first bar, Sortino over losing days only — both wrong); v2 fixed
  those, v3 put the 10Y yield into the macro betas as percentage-point changes.
  Comparing across runs? `ret_ytd` / `sortino_1y`: `WHERE facts_method >= 'v2'`;
  `beta_*` / `macro_r2_1y`: `>= 'v3'` (map: `analytics.FACTS_COMPARABLE_SINCE`).

Direct equivalents if `make` is unavailable: `.venv/bin/python -m pytest`,
`.venv/bin/ruff check src config tests`, `.venv/bin/python src/<module>.py`.

## Layout

| path | role |
|------|------|
| `src/brief.py` | **entry point.** `build()` regenerates the whole evidence pack into `analysis/runs/<date>/`. |
| `src/fundamentals.py` | **business-demand layer.** Constituent-weighted growth, margins, ROE, profitable share, forward-vs-trailing P/E — reported weighted **and** median. Multiples (P/E, P/S, P/B, EV/EBITDA) use a **harmonic** weighted mean; each fund row carries `rollup_method` (`v2-harmonic`) — never compare against older v1 (arithmetic) runs. Growth and ROE also come as `*_lookthru` (summed figures the fund owns; a small base cannot dominate) — lead with those, read `*_lookthru_cov`. `est_*` = analyst consensus (today only; next-FY revenue growth, 90-day EPS revision breadth). |
| `src/analytics.py` | deterministic indicator math. No I/O, no scoring. Add a new *calculation* here. Includes `as_of()` (the point-in-time gate), `iso_date()` (validates every `--as-of`), `rrg_coordinates()` (Relative Rotation Graph), 12-1 momentum + information discreteness, `return_correlation()` (→ `correlation_1y.csv` in each pack) and `letf_tracking()`. |
| `src/collect.py` | `collect_watchlist(as_of=None)` → one raw-fact row per ETF. `write_all()` → `data/etf_facts.{csv,json,md}` + `.meta.json`. On-disk OHLCV cache under `data/.cache/` (TTL from run.yaml). Rows sorted by ticker. |
| `src/fund_profile.py` | `profile(ticker, as_of=None)` → holdings, sector mix, indicator values for one fund. |
| `src/macro.py` | `snapshot(as_of=None)` → yield / curve / DXY / VIX / credit / commodity levels + changes + arithmetic spreads. |
| `src/schemas.py` | pandera schemas. `collect_watchlist` validates OHLCV input + the fact table output; a yfinance shape change raises instead of corrupting silently. |
| `src/digest.py` | `facts_digest()` / `macro_digest()` → compact markdown + a units legend, for pasting into a prompt. `METRIC_LEGEND` is the source of truth for column meanings. |
| `src/runmeta.py` | provenance stamp (utc time, lib versions, git sha, `git_dirty`, `as_of`) written as a `.meta.json` sidecar next to every artifact. |
| `src/dashboard.py` | **web view** (`make app`, Streamlit). Display only: broker positions + the selected evidence pack. Never scores or ranks. |
| `src/holdings.py` | owner's broker positions from `config/holdings.yaml` + arithmetic on them (value, P&L, weight) + `portfolio_risk()`: vol, per-position risk share, drawdown of the CURRENT mix replayed over past returns. `compare_mixes()` / `--mix` replays weight sets the owner types in. Facts only — never a target weight. |
| `src/outcomes.py` | **pick ledger.** Reads `analysis/runs/<date>/picks.json` (the analyst's recorded picks, ranges, stop / invalidation levels) and measures what prices did afterwards: return vs SPY and benchmark, max gain / loss, level breaches. No grade, no hit rate. |
| `src/base_rates.py` | **outside view.** For a condition stated as rules on causal daily features, finds every episode start in each fund's history and reports forward-return statistics next to an all-days baseline, with the number of distinct event months. Survivorship-biased (today's funds); not a forecast. |
| `src/edca.py` | Enhanced DCA (Dunham & Friesen 2012): this month's amount per ticker under the OWNER's base / step / weights, from each ticker's last completed month, plus a DCA-vs-EDCA replay (money-weighted return). The owner supplies every input. |
| `src/watch.py` | checks the owner's `config/watch.yaml` conditions (price / SMA200 / breadth vs a level) on the latest close and the last few closes. Reports, never decides. A weekly scheduled task runs it. |
| `src/runs.py` | discover + load completed `analysis/runs/<date>/` packs; `facts_history()` for one metric across runs. Read-only. |
| `src/db.py` | **local analytics engine.** DuckDB SQL execution over Parquet fact tables stored under `data/parquet/`. |
| `src/fred.py` | FRED series listed in `run.yaml` `fred_series`, merged into `macro.snapshot`. Keyless public CSV via `curl_cffi`, or the official API when `FRED_API_KEY` is set. Cache under `data/.cache/fred/`. |
| `src/data_fetcher.py` | generic OHLCV downloader + disk cache. General-purpose, not ETF-specific. |
| `config/watchlist.yaml` | **editable ETF list** — pure data, `ticker` + your tags. Edit freely, no code change. |
| `config/watch.yaml` | **the owner's watch conditions** — ticker, comparison, level, note. Pure data. |
| `config/holdings.yaml` | **what the owner actually holds** — hand-recorded positions (shares, avg cost) from the broker app, dated `as_of`. Read by `src/holdings.py` / the dashboard only. |
| `config/run.yaml` | run parameters — periods, windows, RRG settings, benchmarks, macro proxies, cache TTL. |
| `config/etf_universe.py` | thin YAML loader exposing `ETF_UNIVERSE`, `RUN_CONFIG`, `universe_tickers()`, `BENCHMARKS`, `MACRO_PROXIES`. |
| `notebooks/` | `demo.ipynb` (data_fetcher), `cio_analysis.ipynb` (evidence pack; analyst names tickers to chart / detail). |
| `docs/DATA_SOURCES.md` | live/blocked status of every data source + MCP tool (tested 2026-08-29). |
| `docs/TECHNIQUES.md` | notes on comparable projects + which techniques this repo borrowed. |
| `data/` | generated output + cache. Git-ignored. Never commit. |

## Workflow skill

`.claude/skills/cio-brief/SKILL.md` is the order of work for a brief (fresh pack →
outcomes / watch / holdings → evidence → news → gate table → base rates → rank →
pre-mortem → REPORT + picks.json). Use it for any "new picks" request.

## Pick ledger and leveraged funds

- A REPORT's picks belong in `picks.json` beside it (schema: `src/outcomes.py`
  docstring). Write it when the REPORT is written; `brief --force` never deletes it.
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
- Indicator functions take a price `Series`/`DataFrame` with an ascending
  `DatetimeIndex` and return plain numbers or small frames.
- New output column? Add its unit/meaning to `digest.METRIC_LEGEND` (exact name,
  `prefix*` or `*suffix` key) and, if it has an invariant worth guarding, to
  `schemas.ETF_FACTS_SCHEMA`. `tests/test_digest.py` fails on an unexplained column.

## Data sources (summary — full detail in `docs/DATA_SOURCES.md`)

- **In code:** yfinance (keyless) and FRED (`src/fred.py`; keyless CSV, or the
  API when `FRED_API_KEY` is set). Real history up to the simulated "today"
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
