# Pre-registration: Fundamental-Verified Contrarian DCA (FV-dip) — EXPLORATORY

Written 2026-12-08, before any run of `fv_dip_sim.py` or `dip_event_study.py`. Not edited after
the first run (results go to `REPORT.md`). New exploratory trials, NOT in `experiments/ledger.csv`.

Owner's idea (2026-12-08): keep only pillars whose statements / EPS still grow strongly, and send
the monthly DCA into a pillar in a heavy correction (-20% to -40% from its high), capped at
target + 15pp, on the belief that `deep_dip_cap` beats QQQ best when the business is not broken.

Known before this test (FACT, repo): the deep-dip edge in `growth_replay` comes entirely from the
MEM sleeve (RESEARCH_2026-12-05 §4.2); portfolios without MEM get zero edge; the edge sits in
about two episodes (2008-09, 2021-22). A kill-switch that stopped MEM buys in 2008-09 turned H1's
E1 from +0.041 to -0.037 (RESEARCH_2026-12-07 §4).

## Test A — portfolio replay (`fv_dip_sim.py`)

- Engine: `src/growth_replay.simulate_window` unchanged; the dip step is replaced in-process by a
  copy that adds the band floor and the gate (code in the script). MEM = repo proxy (MU + SK
  hynix + Samsung, USD, net of fee_core), same panel as `make growth-replay`.
- Portfolios (hindsight names): H3 = SMH 40 / MEM 20 / VGT 25 / IGV 15;
  H2 = SMH 35 / MEM 30 / VGT 20 / IGV 15.
- 20:80 lump + monthly DCA, 15 bp/side, horizons 60m and 84m, every start on the shared history,
  QQQ drift as the yardstick (same contributions).
- Variants (all reported, none dropped):
  - V0 `cashflow` (no dip routing)
  - V1 `deep_dip_cap`: dd252 <= -25%, cap target + 15pp (the playbook rule)
  - V2 band: -40% <= dd252 <= -20%, cap + 15pp, deepest in band (owner's literal band)
  - V3 = V1 + gate G1 on MEM
  - V4 = V2 + gate G1 on MEM
  - V5 = V1 + gate G2 on MEM
- Gates (point-in-time: only quarters whose FMP `filingDate` is on/before the signal month-end):
  - G1 "business not broken": Micron latest quarterly revenue YoY > 0
  - G2 "growing strongly": Micron latest quarterly revenue YoY >= +15% AND diluted EPS > 0 AND
    EPS above the same quarter a year earlier
  - A gated-out MEM loses only dip routing (still gets ordinary cash-flow money). The dip money then
    goes to the next deepest eligible sleeve, else cash-flow (same as the repo's blocked rule).
  - SMH / VGT / IGV are ungated: no point-in-time fundamentals before 2019 (limitation, stated).
- Metrics per variant: bQQQ (share of starts ending above QQQ), median and p10 multiple,
  median of (multiple / QQQ multiple), TWR max DD (worst), max sleeve weight p95.
- Decision rule fixed now: a gate "helps" only if, against its ungated twin (V3 vs V1, V4 vs V2,
  V5 vs V1), it raises BOTH bQQQ and the median multiple-ratio at BOTH 60m and 84m for BOTH
  portfolios. Anything else = "no evidence the gate helps".

## Test B — dip x fundamentals event study, all funds (`dip_event_study.py`)

- Funds: the 64 funds of `data/business_test_growth_wt.csv` (trailing, 2019-11+) and of
  `data/consensus_test_cons_growth_wt.csv` (consensus sales growth, 2021-06+). Both panels are
  point-in-time (built by `make business-test` / `make consensus-test`).
- State at each month-end t: dd252 = close / max(close, last 252 trading days) - 1.
  Dip bins: D0 > -10%, D1 -10..-20%, D2 -20..-40% (owner's band), D3 < -40%.
  Fundamental bins (same thresholds on both panels): F- < 0, F0 0..10%, F+ > 10%.
- Outcome: forward 6m and 12m total return (adjusted close, month-end to month-end) minus QQQ's.
- Statistic: mean of each cell per date (equal weight across funds), then the mean over dates
  with a Newey-West t (lag = horizon - 1). Paired contrasts on dates where both cells exist:
  - C1 = D2xF+ minus D0xF+ ("buy the dipped strong instead of the non-dipped strong")
  - C2 = D2xF+ minus D2xF- ("does the fundamental filter help inside the band")
  - C3 = D3xF+ minus D2xF+ ("deeper than -40%")
- Report every cell with n (fund-months) and number of distinct dates; count distinct dip episodes
  (a fund's run of consecutive D2/D3 months = one episode).
- Reading rule fixed now: |t| < 2 = no evidence either way. One window (2019-2026) with a 2022
  bear market inside it: whatever shows up is a description of one cycle, not a law.
