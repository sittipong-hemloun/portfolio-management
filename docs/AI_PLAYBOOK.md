# AI playbook — how to get data out of this project

Read this before answering any market question with this repo. It tells you what
to run, what the numbers mean, what is missing, and how to fill the gaps.

---

## 0. Sixty-second version

```bash
make brief                    # full evidence pack -> analysis/runs/<today>/
```

Then read, in this order:

1. `analysis/runs/<date>/macro.md` — what regime you are in
2. `analysis/runs/<date>/fundamentals.csv` — **is the business growing?** ← the priority
3. `analysis/runs/<date>/facts.md` — what price is doing, and whether it contradicts #2
4. `analysis/runs/<date>/run_meta.json` — when this was pulled, so you can date every claim
5. `make outcomes` → `data/outcomes.md` — what every past pick actually did (§3b)

Then fill the gaps in §4 from the web and MCP tools, and only then form a view.

---

## 1. Commands

| Goal | Command |
|---|---|
| Everything, dated folder | `make brief` |
| Everything, point-in-time | `make brief ARGS="--as-of 2026-06-30"` |
| Just some names (-> `runs/adhoc/`) | `.venv/bin/python src/brief.py --tickers GDXJ COPX ARKG` |
| Fast (skip constituent pass) | `make brief ARGS="--no-fundamentals"` |
| Business metrics only | `make fundamentals T="GDXJ COPX ARKG"` |
| Price/trend facts only | `make collect` |
| Macro only | `make macro ARGS="--md"` |
| One fund in depth | `make profile T=GDXJ` |
| What past picks did since | `make outcomes` (`ARGS="--as-of 2026-10-30"` to cut the window) |
| Risk of the owner's current mix | `make holdings` (prints; network) |
| The owner's rules applied to holdings | `make review` → `data/review.md` (`MIX="IBB=50,CASH=50" ARGS="--top 15"`) |
| Base rate for a situation | `make base-rates WHEN="close_vs_sma200<0,sma50_above_sma200==1"` (`ARGS="--tickers SMH SOXX --period max"`) |
| EDCA amounts under the owner's rule | `make edca PLAN="IBB=35,SKYY=35" BASE=300 STEP=150` (`ARGS=--replay` for DCA vs EDCA history) |
| Owner's watch conditions | `make watch` → `data/watch.md` (edit `config/watch.yaml`) |
| Risk of weights the owner proposes | `make holdings MIX="SMH=30,SKYY=35,IBB=35"`; compare several: `ARGS='--mix "A=1" --mix "B=1,CASH=1"'` |
| Verify the toolkit | `make check` (lint + typecheck + tests, offline) |

**Always use `.venv/bin/python`.** Bare `python` is 3.14 here with a broken
`ensurepip`; the venv is 3.13.

Live full runs are written to `analysis/runs/<date>/`. A folder that already
holds `run_meta.json` is refused unless you pass `--force` (so a second run on the
same day fails loudly instead of replacing the first). `--as-of` runs go to
`analysis/runs/asof/<date>/`, `--tickers` subsets to
`analysis/runs/adhoc/<date>_<tickers>/`; neither is indexed into DuckDB or used as
a fundamentals snapshot. Put your own write-ups in the dated folder they cite.
`--force` first deletes the files brief writes (write-ups such as REPORT.md stay),
so `--force --no-fundamentals` leaves that date with no fundamentals — in the
folder and in DuckDB.

**Comparing across runs in DuckDB** (`make query`) — formulas changed, so filter:
- `fundamentals` holds every live run; pre-2026-09-26 rows are stamped
  `rollup_method = 'v1-arithmetic'`. Comparing multiples across runs? Filter
  `WHERE rollup_method = 'v2-harmonic'`. `etf_summary` joins the latest facts to
  fundamentals of the **same** run only (NULLs if that run had none).
- `facts`: packs up to 2026-10-02 are stamped `facts_method = 'v1'` (YTD from the
  year's first bar, Sortino over losing days only — both wrong); v2 fixed those,
  v3 put the 10Y yield into the macro betas as percentage-point changes.
  `ret_ytd` / `sortino_1y`: `WHERE facts_method >= 'v2'`; `beta_*` /
  `macro_r2_1y`: `>= 'v3'` (map: `analytics.FACTS_COMPARABLE_SINCE`).

---

## 2. Reading `fundamentals.csv` — the business-demand table

This is the file that answers "which sub-industry actually has demand." Lead with it.

| Column | Meaning |
|---|---|
| `rev_growth_lookthru` | **lead with this.** Revenue growth of what the fund *owns* (w/ps of each holding's sales, summed now vs a year ago). Weighted by owned prior revenue, so a 2,600% grower on a tiny base barely moves it (UFO: 0.03 vs `_wt` 2.36). Excludes currency-mismatched holdings — check `rev_growth_lookthru_cov` (miners run low) |
| `rev_growth_wt` / `rev_growth_med` | revenue growth, weighted arithmetic mean and median, decimal |
| `earnings_growth_lookthru` | same, for earnings; only holdings with positive earnings now and a year ago. One-off quarters still pass through (NTNX EPS +3,100% lifts QTUM/SKYY) — read with `_med` |
| `earnings_growth_wt` | earnings growth, decimal |
| `roe_lookthru` | owned net income / owned book. Loss-makers pull it down; negative book is dropped (`pb_nonpos`). Rebuilt from P/B and margin, not yfinance's ROE field. Use instead of `roe_wt`, which one near-zero-equity holding can wreck (SKYY 47.9 from NTNX's reported ROE of 374) |
| `net_margin_wt`, `gross_margin_wt`, `roe_wt` | profitability |
| `est_rev_growth_1y_lookthru` (`_0y_` too) | **forward demand:** analyst consensus revenue growth for next fiscal year (0y = current FY), weighted by owned sales like `rev_growth_lookthru`. `_med` / `_cov` include currency-mismatched holdings the look-through drops |
| `est_eps_up90_1y_share` / `est_eps_down90_1y_share` | share of covered weight whose next-FY EPS consensus is higher / lower than 90 days ago — **revision breadth**, by direction, so loss-makers count |
| `est_eps_rev90_1y_med` | median % change of next-FY EPS consensus over 90 days (positive base only) |
| `est_eps_up30_1y_n` / `est_eps_down30_1y_n` | analyst revisions up / down in the last 30 days, summed over holdings (counts of revisions, not of holdings) |
| `profitable_weight` | how much of the basket **earns money** |
| `n_profitable` | how many of the holdings are profitable |
| `fwd_pe_wt`, `trail_pe_wt` | forward and trailing P/E — **harmonic** weighted mean (inverse of the weighted earnings yield) |
| `fwd_over_trail_pe` | **below 1 = market expects earnings to grow.** The single most useful forward-looking number in the file. Computed only over holdings with a valid forward **and** trailing P/E |
| `fwd_over_trail_cov` | share of the fund's weight that ratio is built from |
| `ev_ebitda_wt`, `ps_wt`, `ps_med`, `pb_wt` | valuation — harmonic weighted mean |
| `*_nonpos` / `*_invalid` | holdings dropped from a multiple: non-positive (no earnings), or a known data error (P/E below 1; P/S, P/B, EV/EBITDA of a currency-mismatched holding) |
| `ccy_mismatch_weight` | weight in holdings whose quote currency ≠ reporting currency (TSM, ASML, most TSX/ASX/LSE miners). Their P/S, P/B, EV/EBITDA are excluded — yfinance mixes the two currencies (TSM P/S read 0.53) |
| `rollup_method` | `v2-harmonic`. Runs before 2026-09-26 are `v1-arithmetic` (stamped so in DuckDB and in as-of snapshots) — do not compare multiples across methods |
| `top1_weight`, `top3_weight` | concentration — how much is really one stock |
| `weight_covered`, `*_cov` | **how much of the fund these numbers describe** |

`constituents.csv` keeps the raw yfinance values plus `currency`,
`financial_currency` and `ccy_mismatch`; exclusions happen only at roll-up. The
P/E floor catches large unit errors (KAP.IL: KZT EPS against a USD price gave a
forward P/E of 0.03) but **not** small ones — a CNY EPS against a USD price is
off ~7x and can pass. Eyeball a mismatched holding's P/E before leaning on it.

### Three traps, all of which have already bitten

1. **Always quote the median next to the weighted figure.** When they diverge,
   one or two holdings are driving the weighted number. Before v2 this was mostly
   an artifact of averaging multiples arithmetically: ARKG's "weighted P/S of
   139x vs median 15.7x", and CIBR/IGV's fwd/trail of ~0.04 (from CRWD's
   trailing P/E of ~8,656), both came from that. The harmonic mean removes the
   high-outlier distortion, but a weighted figure can still lean on a few names
   — so keep quoting both. Growth and ROE `_wt` are still arithmetic and still
   break on one holding (KBWB revenue growth 0.96 from COF's acquisition of
   Discover; median 0.21): quote `*_lookthru` first. Growth inputs are
   yfinance's latest quarter vs a year earlier, not TTM, and include M&A.
2. **Check `profitable_weight` before calling anything a growth story.** A basket
   can post triple-digit revenue growth with 14% of its weight profitable. That is
   a different risk than the same growth at 100% profitable.
3. **Check `weight_covered`.** These are top-holdings roll-ups, typically 40–60% of
   the fund. Say so when you quote them. They are *not* vendor ETF multiples.

---

## 3. Reading `facts.md` / `facts.csv` — price and structure

Units are documented in `src/digest.py::METRIC_LEGEND` and printed under every
digest. Returns and ratios are **decimals** (0.12 = +12%), never percents.

The columns that carry the most information, and why:

- `last_ma_cross_dir` + `last_ma_cross_days_since` — **the discriminator.** A +29%
  month inside a 42-day-old *death* cross with the trough 21 days back is a
  counter-trend bounce. A +27% month in a 291-day-old *golden* cross at a new
  high is a trend. These look identical in a returns column and opposite here.
- `dist_from_252d_high`, `close_over_sma200` — extension. `+52%` over the SMA200
  is a very different entry than `+10%`.
- `rrg_ratio` / `rrg_momentum` / `rrg_quadrant` — relative rotation vs the fund's
  own benchmark. Quadrant names are geometric, not advice.
- `ret_12_1` / `ret_12_1_over_vol` / `fip_id_12_1` — **momentum as the research
  measures it.** `ret_12_1` is the return from 12 months to 1 month ago (the
  latest month is skipped; it tends to reverse). `_over_vol` divides it by the
  window's annualised vol — a ratio, comparable across a 15%-vol and a 60%-vol
  fund. `fip_id_12_1` (Da, Gurun & Warachka 2014) says how the move arrived:
  negative = many small days in its direction (the kind that has persisted),
  positive = a few big jumps (the kind that has not). External evidence, not yet
  tested on this watchlist — quote it as context, not as a verdict.
- `nearest_fund_1y` / `nearest_fund_corr_1y` + **`correlation_1y.csv`** — return
  correlation between watchlist funds over 252 bars (a pair needs 126 shared
  days). Use it for the picks' pairwise correlations and their correlation with
  the owner's holdings. A leveraged fund's nearest is usually its own underlying
  (URAA ↔ URA 0.99): that is the same bet at 2x, not a sibling.
- `obv_trend_63d` — **volume confirmation.** Positive means the advance is being
  bought. Price highs with negative OBV is a non-confirmation worth naming.
- `sharpe_1y`, `sortino_1y`, `max_dd_1y`, `ann_vol_1y` — risk. Sharpe/Sortino use a live 3M T-bill.
  `ret_ytd` and `sortino_1y` changed formula on 2026-10-05 (`facts_method` v1 → v2):
  do not compare them with packs up to 2026-10-02.
- `beta_tnx_1y` / `beta_dxy_1y` / `beta_wti_1y` + `*_tstat`, `macro_r2_1y` — joint
  daily sensitivity to the 10Y yield, the dollar and oil over 252d. `beta_tnx_1y`
  is per +1 percentage point (100bp) of yield: TLT ≈ -0.13. **Read the t-stat
  first:** |t| under ~2 means the beta is noise for that window (KRE and SMH
  read |t| ≈ 0.3 on 2026-10-05). From `facts_method` v3 only; v1/v2 betas used
  % changes of the yield level and are not comparable.
- `pivots_below` / `pivots_above` + `atr14` — build entry and stop levels from
  these, not from round numbers.

---

- `letf_*` — only on watchlist rows tagged `leverage` (URAA, TTXU, SH today).
  `letf_vs_lx_<w>` = fund return − L × underlying, split into `letf_path_<w>`
  (what an ideal daily-reset fund would have done: the volatility / path effect)
  and `letf_cost_<w>` (fees, financing, index mismatch). `letf_var_drag_1y` is the
  yearly log return the reset gives up at the trailing variance: at ~50% underlying
  vol a 2x fund gives up ~25%/yr, so it needs a steady trend to win. The path term
  is positive in a steady trend either way and negative in a choppy market — read
  the 3m and 12m windows together. `letf_underlying` may be a proxy (URAA's index
  blends URA and URNM); say so when quoting.

## 3b. Past picks and the owner's mix

- **`picks.json`** sits beside each REPORT (`analysis/runs/<date>/picks.json`;
  schema in the `src/outcomes.py` docstring): ticker, the REPORT's rank, the quoted
  base close, upside range, horizon, every stop / invalidation **price** with its
  basis (`close` or `weekly_close`), and optionally the siblings `considered`.
  Write it in the same turn as the REPORT. Macro invalidations ("10Y through 5%")
  go in `note`; only price levels are checked.
- **`make outcomes`** measures each entry from its base close to the data end:
  `ret`, `excess_vs_ref` (SPY), `excess_vs_bench`, `max_gain` / `max_loss`,
  `reached_upside_low`, `horizon_elapsed`, `first_breach_date`. Read it before a
  new brief and say what it shows — including when a stop you wrote was hit.
  With a dozen overlapping picks over weeks, any hit rate is noise. `horizon_elapsed: False` means the stated holding period has
  not run yet — say so before calling a pick wrong.
- **`make holdings`** prints the owner's positions at the last close, each
  position's `risk_share` (share of the mix's variance; sums to 1), the mix's vol,
  max drawdown and worst 21-day return over the trailing common window, and the
  correlation matrix. It describes today's mix replayed over the past, not the
  owner's realised P&L, and it never proposes weights. The dashboard shows the same
  behind an opt-in button.
- **`make holdings MIX="..."`** (what-if) replays weight sets the OWNER types in —
  one or several (`--mix` repeats) — next to the current holdings, all on the same
  window. `CASH` is a zero-return slice. `%` or plain numbers; only proportions
  matter. If they ask for your opinion on weights, label it as opinion.
- **`make review`** → `data/review.md` applies the owner's `config/target.yaml`
  rules to `config/holdings.yaml`. Read warnings at the top first, especially a
  stale holdings.yaml. Section 4 lists each position's rule-implied action
  (HOLD / ADD / TRIM / SELL / WAIT / FROZEN, with USD and shares; FROZEN = the
  owner's `freeze: true`, no trade): it is the result of the owner's own rules, not
  advice. WAIT shows the condition it waits for. Options under SELL are listed, not
  chosen. Say so when quoting. When you update `config/holdings.yaml` from a broker
  screenshot, record `cash_usd` (uninvested USD) as well — without it every weight
  is computed as if cash were 0.
- **Concentration block** (`make review`, Section 5 `### การกระจุกตัว`): funds with
  1y daily correlation >= `cluster_rho` are one theme; the block lists each theme's
  share of the account and ENB (effective number of independent bets; 1.0 = one bet).
  A theme over `max_cluster_pct` turns a new ADD into WAIT (`cluster_cap`) when
  `on_cluster_cap: wait`; held positions are never trimmed by it, only warned. The
  cap clusters held + targeted funds only; each `MIX=` block is clustered on its own
  (with the holdings), so a what-if ticker never changes Section 4. Quote ENB (shown
  with the invested %) and the cap rule beside any pick that shares a theme with a
  holding.

- **`make base-rates`** — the outside view before an opinion. State the
  situation a candidate is in as rules (features: `close_vs_sma200`,
  `close_vs_sma50`, `drawdown_252d`, `ret_21d`, `ret_63d`, `rsi14`,
  `sma50_above_sma200`), and quote the forward-return median, quartiles and
  `share_positive` NEXT TO the all-days baseline. Quote `n_event_months`, not just
  the event count: semis break their SMA200 in the same week, so ten events can be
  one. Survivorship-biased and short for thematic funds; it informs, it decides
  nothing.

### Macro: watch the per-row `as_of`

`macro.csv` carries an `as_of` column **per proxy**, and they do not always agree —
futures (gold, copper, WTI) often settle a session ahead of the equity-linked
series. A recent run had commodities at 2026-08-28 while yields and VIX were still
2026-08-27. That is not a bug; it is why the column exists. **Quote the per-row
date, never a single "as of" for the whole macro table**, and be careful comparing
a commodity move against a yield move pulled from different sessions.

## 4. What the code CANNOT give you, and where to get it

This is the important section. Do not silently omit these — state them.

| Gap | Status | How to fill it |
|---|---|---|
| **Fund flows** | No source reachable from code. `yfinance.get_shares_full()` returns `None`; Massive `etf-global/fund-flows` returns **403**; FMP `etfAndMutualFunds` is **plan-gated**. | WebSearch for `"<TICKER> ETF net flows"` (etf.com, VettaFi, etfdb). **Direct WebFetch of etf.com and etfdb.com returns HTTP 403** — the numbers surface only through search snippets, which blend providers and as-of dates. Say that when you quote them. |
| **Vendor ETF multiples** | Not obtainable. | Use `fundamentals.csv` (constituent roll-up) and label it as your own construction. The issuer's own fund page (e.g. globalxetfs.com) often publishes a headline P/E — and it can differ a lot from the constituent roll-up, because methodologies differ on loss-makers. Quote the range, not one number. |
| **Analyst estimate revisions** | Partly in code since 2026-10-05: `est_*` columns in `fundamentals.csv` (yfinance earningsTrend — consensus today and 90 days ago, 30-day revision counts). Today-only per fetch; a `--as-of` pack has them only from a snapshot that collected them. History is being built: `make snapshot` (weekly) records them, with ETF assets, under `analysis/snapshots/<date>/` — usable as a revision series after ~8–12 weekly snapshots; fewer than that, say so. No price targets or ratings. | `analysis/snapshots/` for the weekly history; FMP `analyst` per constituent, or WebSearch, for anything beyond that. |
| **Inflation Breakevens / Fed Funds / M2 / Credit Spread** | Resolved via FRED (`src/fred.py`). | Official FRED series are included directly in `make macro` and `macro.csv` (DFF, M2SL, T10YIE, T5YIE, STLFSI4, BAMLH0A0HYM2). **In `--as-of` packs:** observations are held back until their release lag has passed (`fred_release_lag_bdays`), but values are the latest revision, not the vintage known on that date. For headline CPI/PCE point prints and FOMC calendar, use WebSearch or FMP `economics`. |
| **Real-time / latest quote** | yfinance daily bars can lag a session. | **Massive** `/v2/aggs/ticker/{T}/range/1/day/{from}/{to}` is authoritative and has been a full day ahead of yfinance. Always cross-check the last close before quoting a price. |
| **Dated catalysts** | None. | WebSearch. Demand a *date* — "strong secular demand" is not a catalyst. |

### MCP tool status (verified 2026-08-29/30 — re-verify if a call fails)

| Server | Works | Blocked |
|---|---|---|
| **Massive Market Data** | `/v2/aggs/...`, `/v3/reference/tickers/...` | `/stocks/financials/v1/ratios` → 403; `/etf-global/v1/fund-flows` → 403 |
| **FMP** | `quote` (single), `economics` (treasury-rates, indicators, calendar) | `chart`, `etfAndMutualFunds`, `technicalIndicators`, `batch-quote` → ACCESS DENIED. **Do not retry these.** |
| **Bigdata.com** | `find_securities` | search/tearsheets need OAuth |
| **TradingView** | `tv_launch`, `tv_health_check` | data tools need a chart loaded first (`chart_set_symbol`) |
| **WebSearch / WebFetch** | news, flows, catalysts, analyst views | etf.com, etfdb.com, sprott.com → 403 on direct fetch |

---

## 5. Editing the watchlist

`config/watchlist.yaml` is **yours** — pure data, no logic. Add or remove tickers
freely; only `ticker` is required. `sub_sector`, `group` and `benchmark` are
editorial tags used for grouping and relative-strength comparison.

`config/run.yaml` holds run parameters: `price_period`, return/RS windows, RRG
settings, benchmarks, macro proxies, cache TTL, and `risk_free_annual` (`auto`
fetches the live 3M bill; set a decimal to pin it).

---

## 6. Discipline when you write the answer

- **Date every number.** "GDXJ $128.80 (2026-08-28 close)". Never an undated price.
- **Separate fact from opinion** explicitly. Measurements are facts; the regime
  label, the ranking and any "cheap/expensive" call are opinions.
- **Say what you could not verify.** An honest "fund flows unavailable" beats an
  invented figure. Every gap in §4 belongs in a limitations section.
- **Cross-check the latest close** against Massive before quoting a price.
- **Prefer the median** when weighted and median diverge, and show both.
- **Run a pre-mortem** before the ranking is final (prompt: "Pre-mortem"): three
  concrete failure reasons per pick, each mapped to an invalidation line or a
  watch condition. Evidence for it is modest (it surfaces more reasons and cuts
  overconfidence; Veinott, Klein & Wiggins 2010), and it costs one paragraph.
- **Record your picks** in `picks.json` next to the REPORT, with price levels you
  would actually act on — the ledger is how the next brief learns anything.
  `make check-picks` validates every ledger offline (types, ranges, dates, duplicates).
