# Pre-registration: 10-year DCA question (written 2026-12-12T16:01Z, before any run below)

Question (owner's prompt, 2026-12-12): with 7,500 THB a month for 120 months, which option
gives the highest terminal THB that can actually be held to the end? Locked limits: 1x only,
no higher DCA, deep drawdowns accepted, at most 5 years in a row behind QQQ, no trade orders.

## What is already known (not re-tested)

- B001: 43 point-in-time procedures on KF49/KF10 1985-2026, all FAIL vs QQQ at 60/84m. They include
  A15 (long-term reversal, losers of t-59..t-12) and A17 (top 4 industries by 60-month return
  held through the window, E1_60 about -0.16), A12 (equal weight) and A13 (core + satellite).
- B003/B004/B005: trailing revenue growth, consensus growth and analyst-rating change of the
  holdings did not rank ETFs (no evidence). Business-demand look-through has no point-in-time
  history longer than ~7 years, so it cannot be tested at 120 months: cited, not re-run.
- B006: the SMA200 trend gate lowered CAGR in 72% of funds.
- H001-H004 / 007-010: memory and AI-pillar mixes were chosen with 2026 hindsight; on
  1985-2005 proxy cohorts H2-H4 were a coin flip and H1 (memory) barely positive with -92% DD.

What is new here, and the only reason to run anything: the 120-month horizon and the
owner's own THB cash flow (80,042 THB already in DRAM + 7,500 THB a month).

## Data boundary

Ken French data from 1985-01 only (the design period). The sealed 1932-1984 confirmation set
stays untouched: the owner retired the confirm stage (2026-12-07) but did not unseal the data.
Opening 1926-1984 for the base rate is a separate decision for the owner.

## Test K (standalone script `kf_decade.py`, KF49 VW monthly, 1985-01..last KF month)

- Formation month s: every month-end with 120 months of history (first 1994-12).
- R-W "last decade's winners": top 5 industries by cumulative return over months s-119..s,
  equal weight. The lump and every monthly contribution are split equally across the same
  5 industries for the whole window; no sale, no rebalance, no re-selection.
- R-L "last decade's losers" (10-year reversal): bottom 5, same mechanics.
- REF-M (control, not a trial): KF US market value-weighted (Mkt-RF + RF), same flows.
- Yardstick: repo QQQ proxy (`beat_qqq_data.qqq_proxy`), same flows.
- Costs: industries 0.40%/yr (sector-ETF level), market 0.03%/yr, QQQ proxy already net of
  0.20%. No trading cost beyond that (cash-flow only, no turnover).
- Cash flows in THB at FRED DEXTHUS month-end: 80,042 THB plus 7,500 THB at month-end s, then
  7,500 THB at each of the next h-1 month-ends; value at month-end s+h. h in {60, 84, 120}.
- Descriptive base rate: for every s with 120 forward months, the next-decade rank (1 = best)
  of each of the past top 5 and bottom 5, and P(industry beats the KF market over the next 120
  months) for past top 5, past bottom 5 and all industries.
- Verdict (locked): a rule "beats QQQ" only if, at BOTH 84m and 120m, the median terminal THB
  ratio vs QQQ is > 1 AND P(beat) > 50%. Otherwise FAIL. With about 2 independent decades,
  even a pass is labelled exploratory.
- trials_added = 2 (R-W, R-L). Logged as ledger row B007.

## Lab runs (via `make idea-run`, canonical yardstick + horizons 36/60/84/120)

Both use names chosen with 2026 knowledge: `hindsight=True`, verdict capped at HYPOTHESIS.
- 011 `mem100_120m`: MEM 100% (same cost basis as 007: ER 0.65% + 0.7%/yr), cash-flow mode,
  plus the `--extend-proxy` run (MU before 2003-12) as the out-of-sample look. trials 1 (+1 X).
- 012 `qqq70_mem30_120m`: QQQ 70% core + MEM 30% satellite, cash-flow rebalance with a 5pp
  band. trials 1 (+1 X).

## Owner yardstick (standalone `owner_yardstick.py`, outside the engine)

Same THB cash flow as Test K, monthly, for QQQ, KF market, MEM 100, QQQ/MEM 70/30 and 50/50,
SOXX 100 (hindsight), over every start with 120 months of data. Reported: terminal THB
p10/p50/p90, P(beat QQQ), TWR max DD, longest run behind QQQ (vs the 60-month limit),
abandonment (lab rule: switch to QQQ when value/QQQ <= 0.75 or TWR DD <= -50%), fees paid over
the window, and sensitivity of terminal value to the last 36 months.

## Pre-mortem (descriptive)

DCA started 2000-03 for 120 months (QQQ, KF market, KF Chips, MU), in THB, plus the
scenario model's downturn and commodity-decade cases and the broken-pillar stress (S001).

## Addendum before the lab runs (2026-12-12T16:04Z, file time; nothing in the lab has run yet)

- 012 uses the engine's `cashflow` mode: each contribution goes to the sleeve below its target,
  nothing is sold. The engine applies a 5pp band only in `dynamic` mode (which sells), so the
  band in the line above is dropped, to match the owner's no-sale habit.
- Test K has run, and its result is in kf_decade.md. The lab specs above are unchanged.
