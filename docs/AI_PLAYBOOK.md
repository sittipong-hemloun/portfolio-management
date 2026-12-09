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
4. `analysis/runs/<date>/prior.md` — where each fund ranks on the price facts that have
   ordered forward returns here: a prior to argue with, not a pick list (§3c)
5. `analysis/runs/<date>/run_meta.json` — when this was pulled, so you can date every claim
6. `make outcomes` → `data/outcomes.md` — what every past pick actually did (§3b)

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
| Which pack facts ranked forward returns here | `make signal-test` → `data/signal_test.md` (`ARGS="--as-of 2026-06-30"`) |
| What the owner's sell-on-trend rule did historically | `make rule-replay` → `data/rule_replay.md` (`ARGS="--schedule daily --cost-bps 10"`) |
| Whether a rule-timed leveraged sleeve (2x, H3 3x) beside a held core beat holding it (RAM-style, locked rules R1-R6) | `make leverage-test` → `data/leverage_test.md` (`ARGS="--as-of 2026-06-30"` → `data/leverage_test_asof_<date>.md`) |
| Whether the business layer ranked fund returns (trailing growth, SEC data) | `make business-test` → `data/business_test.md` |
| Whether consensus growth / EPS revisions ranked fund returns (DoltHub history) | `make consensus-test` → `data/consensus_test.md` |
| Whether the change in analysts' ratings ranked fund returns (FMP history) | `make rating-test` → `data/rating_test.md` |
| 3–7Y 1x ETF replay (`deep_dip_cap`, TWR DD, THB, broken-pillar & DRAM stresses) | `make growth-replay ARGS="--preset multi-pillar --horizons 36 60 84 --stress"` → `data/growth_replay*.md` |
| 6-month Multi-Pillar health & two-tier Kill-Switch diagnostic (`OK`/`YELLOW`/`RED`) | `make pillar-check` → `data/pillar_check.md` (`PILLARS="SMH=40,DRAM=20,VGT=25,CIBR=15"`) |
| Whether any point-in-time 1x portfolio procedure beat QQQ (Part A design, 1985–2026 KF49/KF10) | `make beat-qqq-test ARGS="--stage design"` → `data/beat_qqq_test_design.md` (refuses on a dirty lock tree unless `--exploratory`; results and the 2026-12-07 erratum in §3b) |
| Sealed confirmation of carried procedures on 1932–1984 KF data — **retired by the owner 2026-12-07** ("ข้ามถาวร"): no PASS is reachable for now; lab verdicts top out at `CANDIDATE` / `HYPOTHESIS` | `make beat-qqq-test ARGS="--stage confirm"` (do not run) |
| Part B ETF translation (U1 SPDRs R6 gate, U2 ETFs, descriptive H1–H4 & DRAM/THB/abandonment stresses) | `make beat-qqq-test ARGS="--stage etf"` → `data/beat_qqq_test_etf.md` |
| Beat-QQQ Research Lab: Leaderboard & Graveyard of all tested ideas (`M` trials) | `make idea-board` (reads `experiments/ledger.csv`) |
| Beat-QQQ Research Lab: scaffold & run any new idea against the canonical 3–7Y QQQ yardstick | `make idea-new NAME=<slug> CHANNEL=<ch>` then `make idea-run ID=<NNN>` → `data/ideas/<NNN>_<slug>.md` |
| Same idea on pre-inception proxies (KF49 industries, MU, ^NDX; 1985+), scoring only cohorts before its pre-registered `oos_before` | `make idea-run ID=<NNN> ARGS="--extend-proxy"` → `data/ideas/<NNN>_<slug>_ext.md`, ledger row `<NNN>X` |
| "Add more after a drawdown" (8 locked dip-add rules, kill-switch, broken pillars, MEM drag) vs QQQ on identical cash flows | `make idea-dip-add IDS=007,008,009,010` → `data/ideas/dip_add_stress.md`, ledger row `S001` |
| Risk of the owner's current mix | `make holdings` (prints; network) |
| The owner's rules applied to holdings | `make review` → `data/review.md` (`MIX="IBB=50,CASH=50" ARGS="--top 15"`) |
| Base rate for a situation | `make base-rates WHEN="close_vs_sma200<0,sma50_above_sma200==1"` (`ARGS="--tickers SMH SOXX --period max"`) |
| This month's EDCA (the owner's plan, following the review unless `on_blocked: buy`; take profit / buy-back reserve when the owner set levels) | `make edca` → `data/edca.md` + `analysis/edca/ledger.csv` (`ARGS=--replay` for DCA vs EDCA history and the owner's levels replayed from every start month) |
| One-off EDCA amounts for weights typed in | `make edca PLAN="IBB=35,SKYY=35" BASE=300 STEP=150` |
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

**FMP fill (since 2026-12-03).** `constituents.csv` also carries `fmp_*` TTM figures for
the US holdings yfinance left blank or unusable, and `fundamentals.csv` the roll-up with
them standing in: `<field>_fill_wt / _med / _cov` for trail_pe, ps, pb, ev_ebitda,
net_margin, gross_margin, roe. FMP converts a foreign filer's statements, so a
currency-mismatched holding counts there (SMH `ps_cov` 0.82, `ps_fill_cov` 1.00 on the
2026-11-28 holdings). Quote the yfinance figure first and the `_fill_` one beside it,
with both coverages; do not compare a `_fill_` value with an older pack's plain one.

**How much of the fund the numbers describe** changed on 2026-11-14: with
`ALPHAVANTAGE_API_KEY` set the roll-up reads the heaviest 25 holdings
(`lookthru_max_holdings`) instead of yfinance's ten. `weight_covered` went from
34% to 65% for SKYY, 69% to 99% for SMH, 51% to 72% for IBB — and the business
numbers moved with it: SKYY's consensus growth 23.8% → 14.1%, SMH's 45.8% → 32.8%,
ARKG's 18.6% → 4.6%, URA's 10.0% → 20.5%. The top ten of a cap-weighted fund are
its fastest growers. Funds whose full list is not cached yet (25 free calls a day)
are still read to ten: check `n_holdings` before comparing two funds, and never
compare these numbers with packs up to 2026-11-12.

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
  own benchmark. Quadrant names are geometric, not advice. In `make signal-test`
  (2026-11-12) neither coordinate ranked 1-month forward returns (|t| < 0.5): use
  the quadrant to describe, not to rank.
- `ret_12_1` / `ret_12_1_over_vol` / `fip_id_12_1` — **momentum as the research
  measures it.** `ret_12_1` is the return from 12 months to 1 month ago (the
  latest month is skipped; it tends to reverse). `_over_vol` divides it by the
  window's annualised vol — a ratio, comparable across a 15%-vol and a 60%-vol
  fund. `fip_id_12_1` (Da, Gurun & Warachka 2014) says how the move arrived:
  negative = many small days in its direction (the kind that has persisted),
  positive = a few big jumps (the kind that has not). Tested on this watchlist
  (`make signal-test`, 2026-11-12: rank IC -0.05 at 1 month, t -3.2, same sign in
  both halves of the history): lower has been better. A tilt, not a verdict.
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
- `chandelier_stop` — a trailing reference level: highest high of the last 22 bars
  minus 3 x ATR(22) (`chandelier` in run.yaml). It rises with new highs, so it shows
  when a stop typed weeks ago has gone stale. A close below it means the fund gave
  back 3 ATRs from its recent high. A fact for comparison, never the owner's rule.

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
  - `universe_pctile` / `excess_vs_universe` place each pick among the OTHER
    ranking-universe funds over its own window (0.5 = the middle fund). This is the
    selection measure: SPY flat while every thematic fund falls is a market effect,
    a pick at the 10th percentile of its own universe is a selection miss.
  - `ret_at_first_breach` / `ret_since_first_breach` split a pick at the first level
    it broke: the second number is what the fund did afterwards (negative = leaving
    at the level avoided that; positive = it was a whipsaw). Read them before
    arguing that stops are too tight or too loose.
  - `entry_prior_tercile` is the evidence prior the pick had on its base date (§3c).
  - `p_beat_ref` / `p_upside_before_stop` are the probabilities the REPORT stated;
    `beat_ref_at_horizon` / `upside_before_stop` resolve them, and the Calibration
    block gives the Brier score (0.25 = what always saying 50% scores).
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
  rules to `config/holdings.yaml`. **This is the portfolio-management page: which
  position the rules sell, hold, add to, or keep waiting.** Read warnings at the top
  first, especially a stale holdings.yaml. Then the **decision sheet**
  (`## สรุป`): one row per position with `action`, `why` (the rule that fired),
  `flip` (what a failed gate needs), `weight` now → after, `exit` (level and
  distance), `prior`, `if_unfrozen` (what the gate rules would say about a frozen
  position: a preview, not a trade) and `replace_with`. Under it: what changed
  since the previous review (`data/review_history.json`).
  `replace_with` lists the challengers that pass the owner's `replace_*` rules
  (growth at least `slow_growth`, prior third, look-through quality, profitable
  share, revision breadth, a different theme from what stays): Section 2 shows every challenger and the rule
  it failed. They are named, never bought; no weight is invented. A pack without
  `prior.csv` qualifies nobody (`prior_unknown`), and a challenger whose correlation
  with a fund you keep is missing fails as `theme_unknown_vs_X`: a rule that cannot
  be checked does not pass. `exit_if: {when:
  close_below_chandelier}` is a trailing exit: the level is recomputed each day.
  `gate_record` is the evidence behind any `gate_fail_trend` row: what the trend
  gate did on that fund's own history next to holding it (`make rule-replay`).
  With `auto_select: true` (the owner's setting since 2026-11-14) review first
  rewrites target.yaml to the fresh selection: the first line of
  `### ถ้าคัดใหม่วันนี้` says what moved (`target.yaml เปลี่ยนอัตโนมัติ: SKYY → IGV
  (35%)`) and where each new level came from, or why it refused (stale pack, blank
  holdings, old prices). Every swap is a row of `analysis/target_changes.csv`; quote
  it when asked why the mix changed. A swapped-out fund that is held turns into a SELL.
  `auto_min_edge` (0.04 since 2026-11-15) is the lead a rival needs over a fund already
  in `targets`; the `incumbent` column marks who has that head start, and a line
  `คงไว้ด้วยระยะกันสลับ` names a target that stayed although a rival led it. A target that
  fails a gate or a `replace_*` rule is replaced whatever the lead.
- **`make edca`** → `data/edca.md`: the monthly contribution plan. It runs
  `make review` first, then for each fund of `config/edca.yaml` (or the weighted
  targets of target.yaml) computes the Dunham-Friesen amount — its share of
  `base`, plus its share of `step` after a down month, minus it after an up
  month, from the last COMPLETED calendar month. The owner states the plan as
  `monthly_range: [least, most]` in their own `currency` (base = the middle, step =
  half the width, so the month's total stays inside the range); `est_shares` goes
  through the day's exchange rate. `make edca BUDGET=6000` is a month with less
  money: a rule total above the budget is scaled down, every fund alike.
  `invest_now` is the rule's amount only where the review's row is HOLD or ADD;
  otherwise it is `held_back` with the review's reason (`on_blocked: buy` ignores
  the review). Read the top line first: `confirmed: false` means the owner has not
  confirmed the currency and amounts, and nothing is written to the ledger.
  `ARGS="--as-of 2026-10-31"` is a replay of a past month: it writes
  `data/edca_asof_<date>.md`, never the ledger, and follows a review only if that
  review is dated on or before the as-of date. Without an exchange rate `est_shares`
  is blank, never a guess. `analysis/edca/ledger.csv` holds one block per buy month; the owner
  records fills in `actual_usd` / `note`, which a rerun keeps. `est_shares` is an
  estimate at the last completed close, not an order. A monthly scheduled task
  (`portfolio-monthly-edca`) reruns it; say what it printed, do not add to it.
  Since 2026-11-15 the plan is ALL IN AIS with `on_blocked: buy` (the page says when it
  buys against the review). Optional `take_profit` / `deploy` blocks, the owner's
  numbers, act on the last completed month-end close: a sale goes to a USD reserve in
  the ledger (`kind`, `reserve_usd`), a deep drawdown spends part of it. Until the owner
  types levels the page says "ยังไม่ได้ตั้ง"; do not suggest numbers as theirs. The
  replay of their levels is evidence, not a tuner: quote it with its episode counts.
- **`make business-test`** → `data/business_test.md`. Each fund's N-PORT holdings from
  the day they were filed, each holding's reported revenue growth from its filing
  deadline, against the fund's forward return. On 2026-11-14: 64 funds, 2019-12 to
  2026-11, about 40 scored a day (13 foreign-heavy or bank funds never are):
  - ranking: weight-averaged trailing growth had rank IC 0.00 at 1 month (t 0.0),
    -0.03 at 3 months (t -0.5), -0.05 at 6 months (t -0.6); the two halves disagree in
    sign. The weighted median and the 6-month change are no better (best t 0.9);
  - as a gate: funds above `min_growth` (0) did not beat the rest (-0.4% a month,
    t -0.4); above `slow_growth` (7%) they led by +0.5% a month, +1.1% a quarter, not
    significant (t 1.0, 0.8).
  So there is no evidence here that faster TRAILING revenue growth of the holdings
  ranked these funds. It is not a test of the gate's own input (consensus for next
  year has no free history), and its figure agrees with the pack's (`rev_growth_wt`,
  rank correlation 0.65 with `rev_growth_lookthru` on the same day). Say both things
  when the business metric is used to order funds, as the fresh selection does.
- **`make consensus-test`** → `data/consensus_test.md`. The same point-in-time frame as
  `make business-test`, but the signal is what analysts expected: consensus next-year
  sales growth of the holdings (primary: `cons_growth_wt` at 3 months), the share of
  holdings with rising EPS consensus, and trailing growth on the same fund-days. Weekly
  DoltHub snapshots from 2021-05. The verdict (evidence / no evidence / inconclusive) is
  a locked rule printed at the top; "inconclusive" is not "does not work". It is a close
  cousin of the gate's input, not the gate. First run (2026-11-29, 64 funds, month-ends
  2021-06 to 2026-10, 74 snapshots, none failed; 58% of holdings had a consensus figure,
  median weight covered 81%):
  - verdict **no evidence**: `cons_growth_wt` at 3 months had rank IC -0.02 (t -0.3,
    21 periods), halves -0.19 and +0.13. 1 and 6 months were no better (t -0.3, -0.3);
    the weighted median was slightly negative throughout;
  - on the same fund-days, trailing growth was no worse (3 months: IC +0.03 vs +0.00;
    6 months +0.07 vs +0.01, every t below 1.2);
  - as a gate: above `slow_growth` (7%) vs the rest, +0.3 points a quarter (t 0.2);
    `min_growth` (0) left too few funds below it to read;
  - `eps_up_share` (EPS revision breadth) was the only positive signal: IC +0.07 at
    3 months (t 1.7, 15 of 20 periods positive), +0.10 at 6 months (t 1.4). Exploratory:
    it was one of several signals tried and does not clear t 2;
  - caveat: XBI's `cons_growth_wt` sits near 1.3 because pre-revenue holdings hit the
    3.0 clip (median signal not affected); one of ~47 funds ranked a day.
  So consensus next-year sales growth did not rank these funds in 2021-2026 any better
  than trailing growth did. At t -0.3 over 21 periods the +-2 standard-error range of the
  3-month IC is about -0.18 to +0.14, which still contains the 0.08-0.13 of the repo's
  best price signals: "no evidence" is not "consensus does not matter". Say so whenever the business metric is used to order funds.
- **`make rating-test`** → `data/rating_test.md`. The same point-in-time frame, but the
  signal is the change in analysts' ratings of the holdings over about three months: FMP's
  monthly counts (the pack's `fmp_rec_chg_3m_wt`, same arithmetic), read on the first of
  each month from months that had ended, the newest month required to be the one just
  ended and the comparison month 75-120 days before it. Primary at 3 months; verdict rule
  locked in the 2026-12-03 spec before the run. First run (2026-12-03, 64 funds, first of
  each month 2019-05 to 2026-12, about 43 scored a day; 64% of top-25 holdings US-listed,
  96% of those with an FMP history, median weight with a change 79%; 1,325 symbols asked,
  none failed):
  - verdict **no evidence**: `fmp_rec_chg_3m_wt` at 3 months had rank IC +0.02 (t 0.3,
    25 periods), halves +0.06 and -0.03. 1 month +0.01 (t 0.5); 6 months -0.08 (t -1.3,
    12 periods); 12 months -0.09 (t -1.3, 6 periods, reported, not judged);
  - exploratory: the upgraded share +0.05 at 3 months (t 1.0); the downgraded share -0.03
    at 3 months (the expected sign, t -0.6) but +0.07 and +0.14 at 6 and 12 months (the
    wrong sign); the level (`fmp_rec_score_wt`) -0.03 (t -0.5), as the research expects;
  - net upgraded (`> 0`) vs the rest: +0.3 points a month (t 0.7), -0.2 a quarter
    (t -0.1), -4.6 over six months (t -1.6);
  - days with no fund scored: 2019-05 to 2019-11 (before the first N-PORT filings) and
    2020-11, 2020-12, 2021-02, 2021-03 (FMP lacks 2020-08 to 2020-11, so no month 75-120
    days back exists).
  So the change in analysts' ratings of the holdings did not rank these funds in
  2019-2026: the third business-layer signal with no evidence, after trailing and
  consensus growth. The +-2 standard-error range of the 3-month IC is about -0.09 to
  +0.12, which still reaches the 0.08-0.13 of the repo's best price signals, and the
  test reads ratings a month later than the live pack does (Womack's upgrade drift lasts
  about a month): "no evidence" is not "ratings do not matter". Say so when
  `fmp_rec_*` is quoted beside a fund; Finnhub's `rec_*` is the same idea from another
  source and was not tested directly.
- **`make beat-qqq-test`** (`ARGS="--stage design"`, `--stage confirm`, `--stage etf`) →
  `data/beat_qqq_test_<stage>.md` + `analysis/beat_qqq_trials.csv`. Locked three-stage
  test (`docs/superpowers/specs/2026-12-05-beat-qqq-procedure-test-design.md`,
  `SPEC_BLOB_SHA = 4cd45c6649d8c004a0f83e3ed1e5ac910044b935`, `seed = 20261205`,
  `M = 188`, Ken French vintage `2026-12-05`) asking whether any of 43 pre-registered
  point-in-time 1x portfolio configurations (18 families `A01`–`A18` + variants) raises
  both median wealth and the chance of beating `QQQ` (`20:80` lump+monthly DCA, `m=60` and
  `m=84`, plus flexible Yr 5–7 exit). **`E1`** = ln(median W_k) − ln(median W_QQQ);
  **`E2`** = P(W_k > W_QQQ) − 0.5, so `E2 = +0.129` is a ~62.9% beat rate and
  `E2 = -0.500` a 0% one (a tie never counts as a beat). Never ranks today's funds or
  outputs target weights. Benchmark caveat: Part A's `QQQ` is the adjusted `QQQ` close only
  from `1999-03-10`; before that it is a proxy, `^NDX` price return + an assumed `1.0%/yr`
  yield − `0.20%/yr` ER (sensitivity rows at `0%` and `2%`), and design-stage signals before
  `1985-10` use `^IXIC`. In the sealed confirm stage the benchmarks are Ken French's VW
  market (`B1`) and large-growth `BIG LoBM` (`B2`), not QQQ. First run (**2026-12-06**) —
  **read the 2026-12-07 erratum at the end of this entry before quoting it**:
  - **`--stage design`** (`2026-12-06T05:10:50Z`, `git_sha = bf3465f`, `407` common
    84m-complete cohorts `1985-11..2019-09`, outcomes through `2026-09`): verdict
    **`CARRY=0, UNPROVEN=0, FAIL=43, REF=1`** (`A00`). Not one of the 43 procedures had
    `E1 > 0` or `E2 > 0` at either `m=60` or `m=84`. Family stats: `SPA consistent p =
    1.0000`, `StepM rejected = 0`, `PBO(S=8) = 0.4857` (`S=16`: `0.6764`). Approximate
    `n_eff`: `9.7–17.9` (median `11.6`) at `m=60`, `9.2–16.1` (median `10.2`) at `m=84`.
    Top-3 by `min(t_C60, t_C84)` (the report's order; all `FAIL`): `A06_v1`
    (`E1_60 = -0.084`, `E2_60 = -0.338`, `n_eff = 14.0 / 10.9`), `A03_v2` (`E1_60 = -0.050`,
    `E2_60 = -0.048`, `E1_84 = -0.144`, `E2_84 = -0.050`, `n_eff = 17.9 / 16.1`), `A13_v1`
    (`E1_60 = -0.024`, `E2_60 = -0.257`, `E1_84 = -0.039`, `E2_84 = -0.281`,
    `n_eff = 11.8 / 9.9`). By `E2`, `A06_v1` was among the farthest from `QQQ`. Point-in-time repo
    analog `A17_i..iii` failed sharply (`E1_60 = -0.159..-0.157`, `E2_60 = -0.249..-0.254`,
    `E1_84 = -0.357..-0.383`, `n_eff = 13.7–14.2 / 13.5–13.8`, `min_t = -2.29..-2.31`).
  - **`--stage confirm`** (`2026-12-06T05:43:59Z`, `git_sha = c1c4a10`, `rerun = False`):
    `carried = NONE` → **`confirm_data_touched = False`**: no portfolio or benchmark
    outcome for a `1932–1984` start was computed. The design stage's data gate and signal
    lookbacks did read that period's raw returns, as the spec allows (its report prints a
    few raw-data facts from it). Final Part A verdicts: **`43 FAIL, 0 PASS, 0 UNPROVEN`**.
  - **`--stage etf`** (`2026-12-06T09:57:29Z`, `git_sha = 0fbff16`, `15 bp/side`,
    `B = QQQ`):
    - `U1` (11 Select Sector SPDRs, `237` cohorts `2000-04..2019-12`) and `U2` (25
      Industry ETFs, descriptive only, `237` cohorts): all 43 configurations again posted
      negative `E1` and `E2` at both `m=60` and `m=84`. Caveats: `A11_v1` holds 100% T-bills
      on U1/U2 (no industry market caps), so its rows are cash, not the procedure; nine
      60-month-lookback configs and `A09` measured cash or `QQQ` itself in many early
      cohorts (erratum item 5); U1/U2 are survivor-built from Yahoo (U1 median 9 eligible
      funds, U2 as few as 2) (best `U1` `E1_60`:
      `A13 -0.024 / E2_60 -0.323`, `n_eff 11.3`; best `U2` `E1_60`: `A13_v1 -0.016 /
      E2_60 -0.297`, `n_eff 9.0`). R6 had `0` provisional PASS configs (`final_pass =
      NONE`).
    - Named hypotheses `H1`–`H4` (`178` cohorts `2005-03..2019-12`, **descriptive only —
      `verdict = HYPOTHESIS`, NEVER `PASS`**, selected with 2026 hindsight; whole-month
      input-bootstrap 90% CIs & `n_eff`; base `MEM` net of `0.65%` ER + `0.7%` swap
      spread):
      - `H1` (`100% MEM`): `m=60` `E1 +0.043 [-0.235, +0.945]`, `E2 +0.129 [-0.213,
        +0.478]`, `n_eff 10.5`; `m=84` `E1 +0.092 [-0.365, +1.469]`, `E2 +0.140 [-0.270,
        +0.500]`, `n_eff 6.7`; `twrDD_min -76.9%`. Turns negative at `equal drag_-3pct`
        (`E1_60 -0.057`), `kr_45_45_10 base_with_swap` (`E1_60 -0.010`), THB cash flows
        (`E1_60_THB -0.030`), `closure_to_SMH_1m_cash` (`E1_60 -0.156`), and behavioral
        abandonment (trigger rate `78.7%` by `m=60` (140/178) / `87.1%` by `m=84` (155/178);
        `ab_E1_60 -0.183`, `ab_E2_60 -0.337`).
      - `H2` (`35 SMH / 30 MEM / 20 VGT / 15 IGV`, `deep_dip`): `m=60` `E1 +0.109 [-0.100,
        +0.499]`, `E2 +0.343 [-0.185, +0.472]`, `n_eff 7.6`; `m=84` `E1 +0.158 [-0.151,
        +0.822]`, `E2 +0.354 [-0.236, +0.500]`, `n_eff 4.2`; `twrDD_min -63.4%`;
        abandonment `23.0%` (`0/120` in 2010s).
      - `H3` (`40 SMH / 20 MEM / 25 VGT / 15 IGV`, `deep_dip`): `m=60` `E1 +0.105 [-0.092,
        +0.444]`, `E2 +0.331 [-0.186, +0.478]`, `n_eff 7.2`; `m=84` `E1 +0.162 [-0.140,
        +0.743]`, `E2 +0.354 [-0.247, +0.500]`, `n_eff 4.1`; `twrDD_min -62.4%`;
        abandonment `22.5%` (`0/120` in 2010s); the only named hypothesis positive on both
        `E1` and `E2` at `equal drag_-8pct` (`+0.024 / +0.011` at `m=60`; `+0.033 / +0.112`
        at `m=84`) and, **at `m=60` only**, under `closure_to_SMH_1m_cash` on both proxies
        (`+0.009 / +0.045` equal, `+0.015 / +0.034` kr_45_45_10). At `m=84` `H2` and `H4`
        are positive on both proxies under closure too (`H2 +0.066 / +0.129`,
        `+0.024 / +0.096`; `H4 +0.091 / +0.140`, `+0.052 / +0.090`), so the 7-year data do
        not single `H3` out (descriptive; hindsight-chosen mixes).
      - `H4` (`60 SMH / 40 MEM`, `band_5pp`): `m=60` `E1 +0.103 [-0.155, +0.541]`, `E2
        +0.236 [-0.202, +0.472]`, `n_eff 6.6`; `m=84` `E1 +0.171 [-0.207, +0.815]`, `E2
        +0.281 [-0.259, +0.500]`, `n_eff 4.1`; `twrDD_min -66.1%`; negative in `2000s`
        (`E1_60 -0.044`).
      - Every `H1`–`H4` 90% CI crosses zero (`p_C60_worst = 0.29–0.56`,
        `p_C84_worst = 0.11–0.18`; the smallest single-block p is `0.046`, `H3` at `m=84`
        with 60-month blocks — basic bootstrap, liberal at single-block level, see erratum
        item 4). Leave-one-sleeve-out by decade: the `2000s` outperformance of `H2` and
        `H3` depended entirely on the surviving 3-maker `MEM` basket (dropping it:
        `E1_60 -0.119 / -0.121`, `E2_60 -0.500`); `H4` already trailed `QQQ` in the
        `2000s` (`E1_60 -0.044`) and fell further without `MEM` (`-0.190`).
      - All 41 / 40 / 41 `H2` / `H3` / `H4` abandonments fell in the 58 cohorts that started
        in the `2000s` (about 70% of that decade), where abandonment turned `E1_60` negative
        (`-0.099 / -0.093 / -0.092`); `0/120` in the 2010s.
  - **Erratum (2026-12-07, final-review fix wave, branch `fix/beat-qqq-final-review`).**
    1. *Provenance.* The design run (`2026-12-06T05:10:50Z`) and the ETF run
       (`09:57:30Z` in its sidecar; `09:57:29Z` in the report header) started from dirty
       trees (`git_dirty = true` in both sidecars). Their cited commits (`bf3465f`,
       `0fbff16`) do not contain that stage's code: the design stage was first committed in
       `6f946b6` (`2026-12-06T12:11:03+07:00`) and the ETF stage in `854a7d7`
       (`16:59:14+07:00`). Each run's results were stamped (`generated_utc`, written when it
       finished computing) 13 s / about 1 min 44 s before that commit; the start times were
       not recorded, so both runs began from the working tree earlier still. That tree was
       not recorded, so it is not proven identical to those commits. The confirm run
       (`c1c4a10`) was clean. `analysis/beat_qqq_trials.csv` now has a `git_dirty` column
       (design true, confirm false, etf true); design and ETF now refuse a dirty
       `src/beat_qqq*.py` / `src/kfrench.py` / `config/run.yaml` unless `--exploratory`.
    2. *Data gate under ruling R26 (GATE-1).* The corrected QQQ-vs-FMP rule checks every
       pair of consecutive common months. Re-run on the published inputs (KF sha256
       identical; the pre-fix check reproduces the design meta line exactly), the gate
       **ABORTS** at the `2000-07/2000-08` pair: 2-month gap `56.2bp`, each month alone
       under 50bp (`-31.9bp`, `-20.8bp`). Max over all pairs `82.0bp` (`1999-10/1999-11`,
       a breach month that nets with `1999-12` to `1.2bp`). **Resolved (ruling R30,
       2026-12-07):** the gap is a vendor disagreement in the fractional-price era (raw
       closes differ, e.g. 2000-06-30 Yahoo `93.4375` vs FMP `93.19`; against `^NDX` both
       vendors' QQQ deviate ~60–70bp/month in 1999–2000, mean |gap| 62.9bp Yahoo vs 71.3bp
       FMP, neither clearly closer), not a parser
       bug. The owner chose the vendor-swap check in item 6, which changes no verdict, so
       the published **43 FAIL** stands with this abort on record.
    3. *Spec v2's "measured" figures vs the committed gate (GATE-3).* Spec §1 quotes
       `0.55% > 0.25pp`, `19/57,265 = 0.033% > 2.0pp`, max `9.50pp` (`1990-01 Toys`), and
       QQQ `333` months, median `0.36bp`, `1999-11/12` net 2-month `0.07pp`. The committed
       gate printed, on the run: `54859` industry-months, share > 25bp `0.57%`, share >
       200bp `0.035%` (19 industry-months), max `950.5bp`; QQQ `332` common months, median
       `0.36bp`, max 1m `83.2bp`, max 2m `1.2bp` (compounded). Both are stated here; the
       spec is not edited.
    4. *Bootstrap size (D1).* Every p-value above comes from a basic, recentred stationary
       bootstrap. Its measured null size at nominal 5% (T ≈ 490) is ~6.5–9% per single
       block and ~5.5% under the every-block rule used for decisions.
    5. *ETF lookback (ETF-1/2).* Every series in that run's ETF bed started at QQQ's first
       day (1999-03-10). At each rule's own lookback, at the cohort's t0, on U1 (237
       cohorts):
       - `A15`, `A15_v1`, `A15_v2`, `A16` and `A16_v1` (value sleeve), `A17_i/ii/iii` and
         `A18_on_A17_ii` had no selectable SPDR in 48/237 cohorts (20.3%; 60-month
         lookback). `A17` and `A18_on_A17_ii` hold 100% T-bills for the whole window in
         those cohorts.
       - `A11` had none in 12/237 (5.1%).
       - `A11_v1` had none in 237/237: it needs `panel.size`, so it is not translatable;
         R6 is now `N/A` for it.
       - `A09` had under 120 months of QQQ history at 45.6% of t0s. It held 100% B for the
         whole window in 20.7% (`m=60`) / 10.5% (`m=84`) of cohorts. That is an exact tie
         with `A00`, and a tie never counts as a beat.
       - Every other selecting config had 9–11 eligible SPDRs at t0 (U2: 2–24). The
         report's "9/9/11" counts are at lookback 0.
       - U2 shares were the same (20.3%, 5.1%).
       - The fixed bed keeps each ETF's history from its own listing. On it these become
         45/237 (19.0%) and 9/237 (3.8%), with cohort sets unchanged (237 U1, 178 named).
       Counts come from a data-only script on the bed as built then; no simulation was run.
    6. *Vendor-swap check (owner-approved, ruling R29).* `make beat-qqq-test
       ARGS="--stage design --exploratory --b-source fmp --stem data/beat_qqq_test_design_fmpB"`
       (`2026-12-07T06:43:58Z`, `git_sha = eef7ea2`, `git_dirty = false`) re-ran the design
       stage with B = FMP's dividend-adjusted QQQ from 1999-03-10 instead of Yahoo's. The KF
       vintage, the `^NDX` pre-splice proxy, the config and the seed were the same. The gate
       (Yahoo as the second source) aborted at the same `2000-07/2000-08` pair (`0.56pp`)
       and, by R29, did not stop the run.
       - **Verdicts unchanged:** `43 FAIL`, `CARRY = 0`, no endpoint above 0. Best:
         `E1_60 -0.0239`, `E2_60 -0.0455`, `E1_84 -0.0381`, `E2_84 -0.0504`.
       - Largest changes: `|ΔE1|` at most `0.0013` (`m=60`, `A06`) and `0.0015` (`m=84`,
         `A13_v3`); `|ΔE2|` at most `0.0049` (`A15_v2` at `m=60`, `A06` at `m=84`).
       - The top-3 by `min_t` are the same.
       - Family stats, published → FMP-B:
         - SPA consistent p `1.0000` → `1.0000`
         - StepM rejections `0` → `0` at every block
         - PBO(S=8) `0.4857` → `0.5000`, so under FMP-B the family gate (`PBO >= 0.50`)
           would trip on PBO as well as SPA; no config was right-signed, so no verdict
           depends on it. PBO(S=16) `0.6764` → `0.6775`
       - `A00` median W60 `1.6094` → `1.6094`; W84 `2.2415` → `2.2394`.
       - `M` was `248`, against the published `188`: growth_replay now counts 120 arms, and
         the ETF stage's 47 configs are counted. `M` feeds DSR only, which is no design gate.
       - Outputs: `data/beat_qqq_test_design_fmpB.*` (exploratory, not the locked result).
    7. *Wording corrected in place above:* E1/E2 defined; "procedure families" →
       configurations; top-3 metric named; sealed-data wording limited to what
       `confirm_data_touched = False` guarantees; H3's closure claim limited to `m=60`; the
       leave-one-sleeve-out sentence no longer credits `H4`; both p ranges quoted; H1's
       trigger rate given per horizon; abandonment caveat added.
- **`make rule-replay`** → `data/rule_replay.md`. The trend gate alone (close above
  SMA200, no fresh death cross), decided weekly, traded one bar later, 5 bp a switch,
  cash at 0%. On 2026-11-13, 60 funds with 5+ years:
  - worst drawdown was shallower with the rule in 94% of funds (median 18 points);
  - return was LOWER in 72% of funds (median -2.4% a year). It added return only in
    the weakest third by long-run return (funds that went nowhere: URA, FCG, TAN,
    MSOS); in the other two thirds it cost 2.1% and 4.5% a year and beat holding in
    1 fund of 10;
  - a 3-10% band around the SMA200 or a monthly schedule did not change this.
  So a `gate_fail_trend` SELL or WAIT is drawdown insurance with a measured premium,
  not a return rule. Say both numbers when quoting one, and say that the business
  leg — the owner's priority — cannot be replayed at all. `on_trend_fail` /
  `on_business_fail` in target.yaml let the owner give the two legs different
  policies; `max_loss_per_position_pp` adds a weight cap from the exit distance
  (`risk_cap_pct` in the loss-at-exit block). Both are off until the owner sets them. Section 4 lists each position's rule-implied action
  (HOLD / ADD / TRIM / SELL / WAIT / FROZEN, with USD and shares; FROZEN = the
  owner's `freeze: true`, no trade): it is the result of the owner's own rules, not
  advice. WAIT shows the condition it waits for. Options under SELL are listed, not
  chosen. Say so when quoting. When you update `config/holdings.yaml` from a broker
  screenshot, record `cash_usd` (uninvested USD) as well — without it every weight
  is computed as if cash were 0.
- **Loss-at-exit block** (`make review`, Section 5 `### ถ้าราคาปิดหลุด exit_if`): per
  position, the distance from the last close to the owner's `exit_if` level and the
  points of the account lost if it is sold exactly there (`loss_at_exit_pp` at the
  weight after the listed trades, `loss_at_target_pp` at the full target weight).
  The lines under it add the bounded losses, and name what no exit rule covers: held
  positions and targets without an `exit_if`. Arithmetic on the owner's rules; a gap
  through a level loses more. `trail_ref` is the pack's `chandelier_stop`.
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

## 3c. Evidence prior and signal test — what the price facts are worth here

- **`make signal-test`** → `data/signal_test.md`. On days one horizon apart since
  2006, the ranking universe (watchlist minus leveraged rows and the `hedge` group)
  is ranked on each price fact as it stood that day, and that rank is compared with
  the rank of the next 1m / 3m / 6m / 12m return. Read `mean_ic`, `t_ic`, `n_periods` and
  BOTH `ic_*_half` columns. On 2026-11-12:
  - trend / momentum facts ranked forward returns: `dist_from_252d_high`,
    `ret_12_1_over_vol`, `close_over_sma200` — IC +0.06 to +0.14, t 2.0 to 3.9,
    positive in both halves;
  - `ann_vol_1y` ranked them the WRONG way (IC -0.05 to -0.12, t about -2.5): the
    most volatile funds returned less, not more;
  - RRG coordinates carried nothing at 1 month.
  - 12m added 2026-11-29 (owner asked about one-year holds): `prior` IC +0.19,
    t 3.2, positive in 15 of 19 years, both halves positive but fading (+0.26 then
    +0.13); top third minus bottom third +7.4 points a year, t only 1.8. Only 19
    non-overlapping years: one bad year moves it a lot.
  Re-run before quoting. Survivorship-biased (today's funds), about 60 rows tested
  at once, and an IC near 0.1 tilts the odds across many picks — it calls no winner.
  Fundamentals and volume facts are NOT tested (no history).
- **`prior.md` / `prior.csv`** in each full pack: each fund's percentile on
  `prior_signals` (config/run.yaml) and its third (`prior_tercile`). The same
  composite is the `prior` row of the signal test (2026-11-12: IC +0.07 / +0.11 /
  +0.12 at 1m / 3m / 6m; top third minus bottom third about 1.5 points a quarter,
  t 1.6). How to use it:
  1. Business demand still leads — the prior sees price history and nothing else.
  2. A pick in the **bottom third** says so in the REPORT, names the demand evidence
     that outweighs it, and carries a lower stated probability.
  3. Between two candidates equal on demand, prefer the higher prior.
  4. A top-third rank is not a reason to buy. 12 of the 18 picks recorded up to
     2026-11-08 were top-third on their base date and, measured on 2026-11-11, had
     averaged 3.6 points BELOW the universe median: momentum reverses, sometimes
     for months. Entry levels, stops and size still do their own work.
- Leveraged long funds show their underlying's rank (`prior_via`); hedges, inverse
  funds and funds with under a year of history have none (`prior_note`).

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
| **Fund flows** | In code since 2026-11-14, official but slow: `flows.csv` in the pack (SEC N-PORT, `src/edgar.py`) gives net sales minus redemptions over a quarter in USD and as a share of net assets, with `flow_report_date` one to five months back. 69 of 74 funds. Nothing fresher is reachable: `yfinance.get_shares_full()` returns `None`; Massive `etf-global/fund-flows` → **403**; FMP is plan-gated; etf.com / etfdb.com → 403 on direct fetch. | Quote `flows.csv` with its report date. Read heavy inflows as crowding, not confirmation (Brown, Davies & Ringgenberg 2021). For this month's flows only search snippets exist (they blend providers and dates): say so. |
| **Vendor ETF multiples** | Not obtainable. | Use `fundamentals.csv` (constituent roll-up) and label it as your own construction. The issuer's own fund page (e.g. globalxetfs.com) often publishes a headline P/E — and it can differ a lot from the constituent roll-up, because methodologies differ on loss-makers. Quote the range, not one number. |
| **Analyst estimate revisions** | Partly in code since 2026-10-05: `est_*` columns in `fundamentals.csv` (yfinance earningsTrend — consensus today and 90 days ago, 30-day revision counts). Today-only per fetch; a `--as-of` pack has them only from a snapshot that collected them. History is being built: `make snapshot` (weekly) records them, with ETF assets, under `analysis/snapshots/<date>/` — usable as a revision series after ~8–12 weekly snapshots; fewer than that, say so. No price targets or ratings. | `analysis/snapshots/` for the weekly history; FMP `analyst` per constituent, or WebSearch, for anything beyond that. |
| **Inflation Breakevens / Fed Funds / M2 / Credit Spread** | Resolved via FRED (`src/fred.py`). | Official FRED series are included directly in `make macro` and `macro.csv` (DFF, M2SL, T10YIE, T5YIE, STLFSI4, BAMLH0A0HYM2). **In `--as-of` packs:** observations are held back until their release lag has passed (`fred_release_lag_bdays`), but values are the latest revision, not the vintage known on that date. For headline CPI/PCE point prints and FOMC calendar, use WebSearch or FMP `economics`. |
| **Real-time / latest quote** | yfinance daily bars can lag a session. | **Massive** `/v2/aggs/ticker/{T}/range/1/day/{from}/{to}` is authoritative and has been a full day ahead of yfinance. Always cross-check the last close before quoting a price. |
| **Dated catalysts** | Earnings dates in code since 2026-11-14: `catalysts.csv` in the pack (Finnhub calendar, `FINNHUB_API_KEY`) gives, per fund, the weight of its holdings reporting within 7 / 14 / 30 days and the first names with dates. Only holdings in `constituents.csv`, US listings; the calendar does not say whether a date is confirmed. Nothing else is covered (FDA dates, FOMC, product events). | `catalysts.csv` for earnings; WebSearch for the rest. Demand a *date* — "strong secular demand" is not a catalyst. |
| **Analyst rating direction** | `analyst_trends.csv` in the pack (Finnhub `stock/recommendation`): per fund, the weighted change in its holdings' mean rating over about three months (`rec_chg_3m_wt`), the shares upgraded / downgraded, and `rec_cov` (weight described). The cache fills over several runs (300 new companies a run). Since 2026-12-03 also `fmp_ratings.csv` (`fmp_rec_*`): the same measure from FMP's monthly counts, every US holding in one run, and in `--as-of` packs when it has a fundamentals snapshot for its holdings (the first is 2026-08-29), reading only months that ended before the cutoff (a month's row may change until it ends) (the counts are FMP's history today). The two vendors count analysts differently. | Read the change with `rec_cov` / `fmp_rec_cov` beside it; compare the two sources' directions, not their levels; the level (`rec_score_wt`) is not a signal (Womack 1996; Jegadeesh et al. 2004). Whether the change ranked funds here is untested. |

### MCP tool status (verified 2026-08-29/30 — re-verify if a call fails)

| Server | Works | Blocked |
|---|---|---|
| **Massive Market Data** | `/v2/aggs/...`, `/v3/reference/tickers/...` | `/stocks/financials/v1/ratios` → 403; `/etf-global/v1/fund-flows` → 403 |
| **FMP** (Starter, re-verified 2026-12-03) | `quote` (single symbol), `chart` (EOD + intraday), `statements` (annual + quarterly, with filing dates), `analyst` (price targets, grades, annual estimates), `etfAndMutualFunds` (info, sector / country weights), `technicalIndicators`, `economics`, `news`, `secFilings`, `insiderTrades` | `batch-quote`, ETF holdings, 13F, earnings transcripts, quarterly estimates, non-US symbols → HTTP 402. **Do not retry these.** Full matrix: `DATA_SOURCES.md`. |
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
- **State two probabilities per pick** and record them in `picks.json`:
  `p_beat_ref` (beats SPY at the short end of the horizon) and
  `p_upside_before_stop` (the low end of the upside range is reached before any
  level breaks). Start from the base rate (`make base-rates`, `share_positive`) and
  the prior's third, then adjust; a number above 0.6 needs a reason you can name.
  Without a stated probability the ledger can never say whether the confidence
  was earned.
- **Record your picks** in `picks.json` next to the REPORT, with price levels you
  would actually act on — the ledger is how the next brief learns anything.
  `make check-picks` validates every ledger offline (types, ranges, dates, duplicates).
