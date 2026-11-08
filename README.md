# ETF analysis

Market-data toolkit for sub-sector ETF analysis. Python + Jupyter.

**Working with an AI agent here?** Read [docs/AI_PLAYBOOK.md](docs/AI_PLAYBOOK.md) —
the operating manual: what to run, what the numbers mean, what is missing and how
to fill it. [AGENTS.md](AGENTS.md) covers working on the *code* (every AI tool reads it;
`CLAUDE.md` imports it). The reusable
analysis prompt is [prompts/cio-etf-brief.md](prompts/cio-etf-brief.md).

**Priority of evidence:** business demand outranks price action. Lead with
`fundamentals.csv`; technicals are a veto and a timing tool, not a driver.

## Setup

```bash
make setup      # venv (python 3.13) + deps + jupyter kernel
```

Or manually:

```bash
/usr/local/bin/python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name portfolio-management
```

Always call the venv explicitly (`.venv/bin/python`); bare `python` on this box
is 3.14 with a broken `ensurepip`.

## Design split

**Code fetches and computes facts. It does not score, rank, or recommend.**
Every function is deterministic math or a raw fund fact. Interpretation — regime,
valuation, momentum read, which ETFs and in what order — is the analyst's / Claude's
job, done from the tables the code produces.

| path | purpose |
|------|---------|
| `src/brief.py` | **entry point** — `make brief` regenerates the whole evidence pack into `analysis/runs/<date>/` |
| `src/fundamentals.py` | **business-demand layer** — constituent-weighted growth, margins, ROE, profitable share, fwd-vs-trailing P/E, reported weighted **and** median |
| `src/analytics.py` | deterministic indicators only: SMA/EMA, `moving_average_frame`, `last_ma_cross`, RSI, ATR, `period_returns`, `cagr`, `ann_vol`, `max_drawdown`, `dist_from_high`, `swing_levels`, `relative_strength`, `rrg_coordinates` (Relative Rotation Graph), `as_of` (point-in-time gate). No score, no labels. |
| `src/collect.py` | `collect_watchlist(as_of=None)` — one raw-fact row per ETF. `write_all()` → `data/etf_facts.{csv,json,md}` + `.meta.json`. On-disk OHLCV cache. |
| `src/fund_profile.py` | `profile(ticker, as_of=None)` — holdings concentration, sector mix, indicator values for one fund |
| `src/macro.py` | `snapshot(as_of=None)` — yield/curve/DXY/VIX/credit/commodity levels + changes + arithmetic spreads. No regime call. |
| `src/schemas.py` | pandera schemas; `collect` validates its OHLCV input and fact-table output |
| `src/digest.py` | `facts_digest()` / `macro_digest()` — compact markdown + units legend for prompts |
| `src/runmeta.py` | provenance sidecar (`.meta.json`): utc time, lib versions, git sha, `git_dirty`, `as_of` |
| `src/fred.py` | FRED macro series (list in `config/run.yaml` `fred_series`) merged into `macro.snapshot` |
| `src/dashboard.py` | **web view** (`make app`, Streamlit). Display only: broker positions + the selected evidence pack. Never scores or ranks. |
| `src/holdings.py` | owner's broker positions from `config/holdings.yaml` + arithmetic on them (value, P&L, weight, risk share, drawdown of the mix). Facts only. |
| `src/review.py` | `make review`: applies the owner's `config/target.yaml` rules to `config/holdings.yaml` → `data/review.md` (gate, challengers, drift, rule-implied actions, risk). Never invents a weight. |
| `src/outcomes.py` | realised returns and stop / invalidation breaches of the picks recorded in `analysis/runs/<date>/picks.json` |
| `src/runs.py` | discover + load completed `analysis/runs/<date>/` packs; `facts_history()` for one metric across runs. Read-only. |
| `src/snapshots.py` | `make snapshot` (weekly): today's analyst estimates (`est_*`) and ETF assets → `analysis/snapshots/<New York date>/`. Refuses a week with no estimates (exit 2); flags one without assets (exit 3). |
| `src/db.py` | DuckDB SQL over the Parquet copy of every live run (`make query`, `make sync-db`) |
| `src/data_fetcher.py` | generic OHLCV downloader + disk cache; general-purpose |
| `config/watchlist.yaml` | **editable ETF list** — pure data, `ticker` + your tags. Edit freely. |
| `config/holdings.yaml` | **what the owner actually holds** — hand-recorded broker positions, dated `as_of`. Read by `src/holdings.py`, `src/review.py` and the dashboard. When updating it from a broker screenshot, also record `cash_usd` (uninvested USD); without it `make review` computes weights as if cash were 0. |
| `config/target.yaml` | **the owner's target rules** — target weights and gate / drift / band rules. Read by `src/review.py` only. |
| `config/run.yaml` | run params — periods, windows, RRG, benchmarks, macro proxies, cache TTL |
| `config/etf_universe.py` | thin YAML loader (`ETF_UNIVERSE`, `RUN_CONFIG`, `universe_tickers()`, …) |
| `notebooks/` | `demo.ipynb` (data_fetcher), `cio_analysis.ipynb` (evidence pack) |
| `docs/AI_PLAYBOOK.md` | **operating manual for AI** — commands, column meanings, gaps + workarounds |
| `docs/DATA_SOURCES.md` | live/blocked status of every data source + MCP tool |
| `docs/TECHNIQUES.md` | comparable projects + borrowed techniques |
| `AGENTS.md` | rules + commands + gotchas for AI coding agents (one file for every tool) |
| `CLAUDE.md` | imports `AGENTS.md`, adds Claude Code specifics; `.claude/settings.json` holds its deny rules + hooks |
| `tests/` | pytest — analytics, fundamentals roll-up, schemas, config; offline |
| `prompts/cio-etf-brief.md` | **reusable analysis prompt** — no dates or findings baked in |
| `analysis/runs/<date>/` | dated evidence packs, never overwritten |
| `analysis/snapshots/<date>/` | weekly estimate + ETF-asset history (`fundamentals.csv`, `constituents.csv`, `etf_assets.csv`). Irreplaceable: tracked in git, never overwritten. |
| `Makefile` | `setup / check / test / lint / typecheck / fmt / brief / macro / collect / fundamentals / profile / nb / nb-clean / check-picks / query / sync-db` |
| `data/` | generated output + cache. Git-ignored. |

## CIO sub-sector ETF workflow

```bash
make brief                                        # EVERYTHING -> analysis/runs/<date>/
make brief ARGS="--as-of 2026-06-30"              # point-in-time, no look-ahead
make fundamentals T="GDXJ COPX ARKG"              # business-demand metrics only
make macro ARGS="--md"                            # macro measurements, markdown digest
make collect                                      # price/trend facts only
make profile T=GDXJ                               # deep profile per fund
jupyter lab notebooks/cio_analysis.ipynb          # charts
make app                                          # Streamlit dashboard: holdings + evidence pack, localhost:8501
make outcomes                                     # what every recorded pick (picks.json) did since -> data/outcomes.*
make holdings                                     # risk of the current holdings mix (vol, risk share, drawdown)
make holdings MIX="SMH=30,SKYY=35,IBB=35"         # what-if: the same facts for weights you choose (CASH allowed)
make watch                                        # which config/watch.yaml conditions hold on the latest close
make base-rates WHEN="drawdown_252d<-0.3"         # what happened next, historically, after that condition began
make edca PLAN="IBB=35,SKYY=35" BASE=300 STEP=150 # your EDCA amounts this month (ARGS=--replay for DCA vs EDCA)
```

Past runs live in `analysis/runs/<date>/` and are never overwritten — don't quote
an old run as current.

Engine is **yfinance only**. Valuation multiples, fund flows, sentiment, and the
precise Treasury curve / CPI come from MCP tools (FMP, Massive, Bigdata) called
from the Claude session — status and routing in `docs/DATA_SOURCES.md`.

## Quick use

```python
from data_fetcher import DataFetcher

f = DataFetcher(cache_dir="data")

prices  = f.get_prices(["AAPL", "MSFT"], start="2020-01-01")   # tidy OHLCV
close   = f.get_close(["AAPL", "MSFT"], start="2020-01-01")    # wide adj_close
returns = f.get_returns(["AAPL", "MSFT"], start="2020-01-01")  # daily simple returns

f.get_info(["AAPL", "MSFT"])   # name, sector, mcap, PE, beta ...
f.get_dividends("AAPL")
```

CLI:

```bash
python src/data_fetcher.py AAPL MSFT SPY --start 2021-01-01 --out prices.csv
```

## Notes

- Second call with same args reads the disk cache. Pass `refresh=True` to re-download.
- `auto_adjust=True` by default → OHLC already split/dividend adjusted; `adj_close` == `close`.
- Cache format defaults to parquet (`pyarrow`); falls back to csv if the engine is missing.
