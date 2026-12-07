# Beat-QQQ Research Lab & Portfolio Toolkit

Dual-purpose Python + Jupyter workspace:
1. **Beat-QQQ Research Lab (`src/lab/`, `experiments/`):** Rapidly test any new investment hypothesis across 5 channels (`stocks`, `leverage`, `return_stacking`, `thematic_1x`, `regime_sizing`) against one canonical **`QQQ` yardstick** (`20:80` lump+DCA & `100:0`, `36/60/84m` + Year-7 flexible exit, `15 bp/side`, `FRED DFF`, auto zero-look-ahead guard, true `TWR Max DD`, `Abandonment`, `THB DEXTHUS`, and a central `experiments/ledger.csv` tracking cumulative trials `M`).
2. **Live Portfolio Ops (`make brief`, `make review`, `make edca`, `make pillar-check`):** Deterministic market-data toolkit, business-demand fundamentals, holdings risk, and 6-month Kill-Switch diagnostics.

**Working with an AI agent here?**
- Testing a new Beat-QQQ idea? Read [experiments/README.md](experiments/README.md) (`test-idea` skill).
- Market / ETF analysis? Read [docs/AI_PLAYBOOK.md](docs/AI_PLAYBOOK.md) and [prompts/cio-etf-brief.md](prompts/cio-etf-brief.md).
- Working on code? Read [AGENTS.md](AGENTS.md) (`CLAUDE.md` and `GEMINI.md` import it).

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

**Code fetches and computes facts. It does not recommend.** Every function is
deterministic math or a raw fund fact, with one stated exception: `src/prior.py`
ranks funds on the price signals that `make signal-test` measured, as a prior to
argue with. Interpretation — regime, valuation, which ETFs and in what order — is
the analyst's / Claude's job, done from the tables the code produces.

| path | purpose |
|------|---------|
| `src/brief.py` | **entry point** — `make brief` regenerates the whole evidence pack into `analysis/runs/<date>/` |
| `src/lab/` | **Beat-QQQ Research Lab** — shared zero-look-ahead evaluation engine (`engine.py`) + pluggable idea CLI & ledger (`registry.py`: `make idea-new`, `make idea-run`, `make idea-board`) |
| `experiments/` | **Research Hub** — `README.md` (5 Beat-QQQ channels & rules), `ledger.csv` (master Leaderboard & Graveyard tracking cumulative trials `M`), and pluggable `ideas/<NNN>_<slug>.py` modules |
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
| `src/review.py` | `make review`: **the portfolio-management page.** Applies the owner's `config/target.yaml` rules to `config/holdings.yaml` → `data/review.md`: a decision sheet (sell / hold / add / wait per position, the rule that fired, what would change it), a fresh selection (what the same rules pick today with no target list, beside the names in target.yaml), rule-named replacements for a SELL, what changed since the last review, then gates, challengers, drift, risk and loss at exit. Never invents a weight; with `auto_select: true` in target.yaml it rewrites the targets to the fresh selection (slot weights kept, levels from the pack, log in `analysis/target_changes.csv`). |
| `src/outcomes.py` | what every pick in `analysis/runs/<date>/picks.json` did: return, rank among the funds it competed with, stop / invalidation breaches and what followed them, its evidence prior on the pick date, and the Brier score of any stated probability |
| `src/signal_test.py` | `make signal-test`: point-in-time rank IC of each price fact (and the prior composite) against forward 1m / 3m / 6m returns on this watchlist → `data/signal_test.md` |
| `src/leverage_test.py` | `make leverage-test`: the locked RAM-style entry / exit rules R1-R6 for a leveraged sleeve (2x, H3 3x) beside a held core, against holding the core and a same-average-exposure comparator, on a memory basket and three holdouts, plus today's rule states → `data/leverage_test.md` (`leverage_rules.py` and `leverage_sim.py` hold the rules and the switch engine) |
| `src/rule_replay.py` | `make rule-replay`: the trend gate of `review` replayed on each fund's history next to holding it (return a year with idle cash at 0% and at the fed funds rate, worst drawdown, time in market, switches) → `data/rule_replay.md`; `review` quotes it as `gate_record` |
| `src/fund_holdings.py` | every holding of a fund (Alpha Vantage `ETF_PROFILE`, free key), cached a month; `fundamentals` reads the heaviest `lookthru_max_holdings` names instead of yfinance's ten |
| `src/edgar.py` | SEC N-PORT (free, no key; `SEC_EDGAR_CONTACT` in the User-Agent): official fund flows and net assets → `flows.csv` in the pack, and each fund's filed holdings for the look-through when no current list exists |
| `src/xbrl.py` | reported revenue by company and quarter from SEC XBRL frames (free, no key), with the date each figure was due: the only free history of company fundamentals |
| `src/business_test.py` | `make business-test`: each fund's past holdings (N-PORT, from the filing date) and their reported revenue growth (from the filing deadline) against the fund's forward return → `data/business_test.md`. Trailing growth, not consensus |
| `src/dolthub.py` | the only DoltHub client: weekly snapshots of analyst consensus (sales, EPS) for a list of tickers, chunked, retried and cached on disk in `data/.cache/dolthub/` |
| `src/consensus_test.py` | `make consensus-test`: each fund's past holdings (N-PORT) against the consensus revenue growth and EPS revisions of those holdings from DoltHub snapshots (from 2021-05), next to trailing growth, on the same fund-days → `data/consensus_test.md`. Locked verdict rule |
| `src/rating_test.py` | `make rating-test`: each fund's past holdings (N-PORT) against the change in analysts' ratings of those holdings over about three months (FMP monthly counts, from 2019-05; the pack's `fmp_rec_chg_3m_wt`) and forward 1m / 3m / 6m / 12m returns → `data/rating_test.md`. Locked verdict rule |
| `src/growth_replay.py` | `make growth-replay`: 3–7Y 1x ETF replay across operating modes (`drift`, `cashflow`, `reb_6m`, `reb_12m`, `band_5pp`, `cycle_tp`, `deep_dip`, `deep_dip_cap`, `e2e_harvest`), point-in-time rotation, matched-span multi-pillar cohorts (`--preset multi-pillar`), true TWR DD / abandonment / THB, and broken-pillar / DRAM stress tests → `data/growth_replay*.md` |
| `src/pillar_check.py` | `make pillar-check`: 6-month Multi-Pillar health & two-tier Kill-Switch diagnostic (`OK` / `YELLOW` / `RED` / `UNKNOWN`) on business trajectory, ETF wrapper & `DRAM` vs `MEM` tracking, 1Y correlation & look-through stock overlap, and `deep_dip_cap` drift → `data/pillar_check.md`. Facts and risk prompts only (no ranks or target weights) |
| `src/kfrench.py` | point-in-time Ken French Data Library zip downloader + CSV parser (10/49 industries, 6 Size×B/M, F-F factors, daily/monthly/ex-div/firms/size, SHA-256 vintage pinning) |
| `src/beat_qqq_data.py` | data gate, QQQ/NDX/IXIC benchmark splice, and daily/monthly return panels for `make beat-qqq-test` (Part A Ken French design/confirm beds, Part B U1/U2/named ETF beds + MEM/DRAM proxies + FRED DEXTHUS) |
| `src/beat_qqq_sim.py` | daily mark-to-market lump+monthly DCA simulator (`20:80` / `50:50`, fixed `m=60`/`84` and flexible Yr 5–7 exit), path pain metrics, closure, contribution shock, THB, and abandonment engines |
| `src/beat_qqq_rules.py` | 43 pre-registered point-in-time portfolio procedure configs (18 families `A01`–`A18` plus variants) plus `A00` QQQ reference and descriptive Part B named hypotheses `H1`–`H4` |
| `src/beat_qqq_stats.py` | block-bootstrap inference (`pw`/`12`/`24`/`60m`), White/Hansen SPA, Romano-Wolf StepM, CSCV PBO, Deflated Sharpe Ratio, HAC cross-checks, circular cohort-block & whole-month input bootstrap, placebo, and effective sample size (`n_eff`) |
| `src/beat_qqq_test.py` | `make beat-qqq-test`: locked 3-stage procedure test (`--stage design\|confirm\|etf`) against QQQ → `data/beat_qqq_test_<stage>.{md,csv}` + `analysis/beat_qqq_trials.csv`. Never ranks today's funds or emits target weights |
| `src/openfigi.py` | CUSIP → US ticker through OpenFIGI's free mapping API, cached; what turns a filing's holdings into symbols |
| `src/analyst_trends.py` | change in analysts' ratings on each fund's holdings over about three months (Finnhub, free key) → `analyst_trends.csv` in the pack |
| `src/fmp.py` | the only FMP REST client (paid Starter, `FMP_API_KEY`): cached, a 402 never retried, US listings only. Feeds `fmp_ratings.csv` (analyst rating history per fund) and the `fmp_*` / `*_fill_*` TTM columns in `constituents.csv` / `fundamentals.csv` |
| `src/price_check.py` | a second source for the last close (Nasdaq quote API, no key); `review` prints how many of its closes matched and warns on a mismatch |
| `src/catalysts.py` | dated catalysts: the weight of each fund's holdings reporting earnings within 7 / 14 / 30 days (Finnhub calendar, free key) → `catalysts.csv` in the pack |
| `src/prior.py` | the evidence prior: each fund's percentile on `prior_signals` (run.yaml) → `prior.csv` / `prior.md` in every full pack. The only ranking in the code; price history only |
| `src/runs.py` | discover + load completed `analysis/runs/<date>/` packs; `facts_history()` for one metric across runs. Read-only. |
| `src/snapshots.py` | `make snapshot` (weekly): today's analyst estimates (`est_*`) and ETF assets → `analysis/snapshots/<New York date>/`. Refuses a week with no estimates (exit 2); flags one without assets (exit 3). |
| `src/db.py` | DuckDB SQL over the Parquet copy of every live run (`make query`, `make sync-db`) |
| `src/data_fetcher.py` | generic OHLCV downloader + disk cache; general-purpose |
| `config/watchlist.yaml` | **editable ETF list** — pure data, `ticker` + your tags. Edit freely. |
| `config/holdings.yaml` | **what the owner actually holds** — hand-recorded broker positions, dated `as_of`. Read by `src/holdings.py`, `src/review.py` and the dashboard. When updating it from a broker screenshot, also record `cash_usd` (uninvested USD); without it `make review` computes weights as if cash were 0. |
| `src/edca.py` | `make edca`: the monthly EDCA system — the owner's `config/edca.yaml` plan, the Dunham-Friesen step rule per fund, buys only where `make review` says HOLD or ADD, a monthly ledger in `analysis/edca/ledger.csv`, and a DCA-vs-EDCA replay |
| `config/edca.yaml` | **the owner's EDCA plan** — monthly base and step, funds (or follow target.yaml), what to do with a fund the review blocks; `confirmed: false` until the owner puts in real amounts |
| `config/target.yaml` | **the owner's target rules** — target weights and gate / drift / band rules. Read by `src/review.py` only. |
| `.env` / `.env.example` | free API keys (FRED, Alpha Vantage, Finnhub) and the SEC contact address; `.env` is git-ignored |
| `config/run.yaml` | run params — periods, windows, RRG, benchmarks, macro proxies, cache TTL |
| `config/etf_universe.py` | thin YAML loader (`ETF_UNIVERSE`, `RUN_CONFIG`, `universe_tickers()`, …) |
| `notebooks/` | `demo.ipynb` (data_fetcher), `cio_analysis.ipynb` (evidence pack) |
| `docs/AI_PLAYBOOK.md` | **operating manual for AI** — commands, column meanings, gaps + workarounds |
| `docs/TOOLS.md` | **tool index for AI** — which command / SQL view / API / MCP tool answers which stock or ETF question |
| `docs/DATA_SOURCES.md` | live/blocked status of every data source + MCP tool |
| `docs/TECHNIQUES.md` | comparable projects + borrowed techniques |
| `AGENTS.md` | rules + commands + gotchas for AI coding agents (one file for every tool) |
| `CLAUDE.md` | imports `AGENTS.md`, adds Claude Code specifics; `.claude/settings.json` holds its deny rules + hooks |
| `tests/` | pytest — analytics, fundamentals roll-up, schemas, config; offline |
| `prompts/cio-etf-brief.md` | **reusable analysis prompt** — no dates or findings baked in |
| `analysis/runs/<date>/` | dated evidence packs, never overwritten |
| `analysis/snapshots/<date>/` | weekly estimate + ETF-asset history (`fundamentals.csv`, `constituents.csv`, `etf_assets.csv`). Irreplaceable: tracked in git, never overwritten. |
| `Makefile` | `make help` lists every target |
| `data/` | generated output + cache. Git-ignored. |

## Beat-QQQ Research Lab & CIO workflow

```bash
# --- Beat-QQQ Research Lab (throw in any new idea) ---
make idea-board                                   # Leaderboard & Graveyard of every tested idea (experiments/ledger.csv)
make idea-new NAME=vol-managed-qld CHANNEL=leverage  # scaffold experiments/ideas/<NNN>_<name>.py
make idea-run ID=000                              # run auto zero-look-ahead + 3-7Y QQQ yardstick + log to ledger

# --- Live Portfolio Ops & Evidence Pack ---
make brief                                        # EVERYTHING -> analysis/runs/<date>/
make brief ARGS="--as-of 2026-06-30"              # point-in-time, no look-ahead
make fundamentals T="GDXJ COPX ARKG"              # business-demand metrics only
make macro ARGS="--md"                            # macro measurements, markdown digest
make collect                                      # price/trend facts only
make profile T=GDXJ                               # deep profile per fund
jupyter lab notebooks/cio_analysis.ipynb          # charts
make app                                          # Streamlit dashboard: holdings + evidence pack, localhost:8501
make outcomes                                     # what every recorded pick (picks.json) did since -> data/outcomes.*
make signal-test                                  # which pack facts ranked forward returns on this watchlist
make leverage-test                                # RAM-style leveraged sleeve: locked rules vs holding the core
make growth-replay                                # 3-7Y 1x ETF replay & multi-pillar stress tests (ARGS="--preset multi-pillar --horizons 36 60 84 --stress")
make pillar-check                                 # 6-month Multi-Pillar health & Kill-Switch diagnostic (PILLARS="SMH=40,DRAM=20,VGT=25,CIBR=15")
make beat-qqq-test ARGS="--stage design"          # locked 43-procedure test vs QQQ (design|confirm|etf)
make rule-replay                                  # what the sell-below-SMA200 rule did on each fund vs holding it
make review                                       # THE portfolio page: sell / hold / add / wait per position, by your rules
make holdings                                     # risk of the current holdings mix (vol, risk share, drawdown)
make holdings MIX="SMH=30,SKYY=35,IBB=35"         # what-if: the same facts for weights you choose (CASH allowed)
make watch                                        # which config/watch.yaml conditions hold on the latest close
make base-rates WHEN="drawdown_252d<-0.3"         # what happened next, historically, after that condition began
make edca                                         # this month's EDCA under config/edca.yaml, following make review (ARGS=--replay)
make edca PLAN="IBB=35,SKYY=35" BASE=300 STEP=150 # one-off EDCA calculator, no config / review / ledger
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
