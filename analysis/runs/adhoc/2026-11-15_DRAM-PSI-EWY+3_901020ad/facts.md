| ticker | quote_date | close | ret_1m | ret_3m | ret_6m | ret_12m | ret_12_1 | fip_id_12_1 | close_over_sma200 | sma50_above_sma200 | rsi14 | dist_from_252d_high | ann_vol_1y | max_dd_1y | sharpe_1y | dollar_vol_20d_vs_63d | obv_trend_21d | obv_trend_63d | cmf20 | cmf_delta_10_60 | nearest_fund_1y | nearest_fund_corr_1y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DRAM | 2026-11-13 | 42.40 | -14.0% | -29.8% | -17.0% |  |  |  |  |  | 41.48 | -47.5% | +89.2% | -54.2% | 1.17 | +1.1% | -0.16 | -0.08 | -0.13 | -0.24 | EWY | 0.95 |
| EWY | 2026-11-13 | 142.78 | -8.6% | -22.9% | -20.2% | +52.2% | +66.5% | -0.08 | -12.9% | True | 41.36 | -34.9% | +60.2% | -39.9% | 0.93 | +1.5% | -0.12 | -0.14 | -0.14 | -0.27 | DRAM | 0.95 |
| PSI | 2026-11-13 | 114.20 | -13.0% | -27.4% | -23.0% | +46.7% | +68.7% | -0.14 | -13.2% | True | 43.52 | -39.2% | +57.8% | -48.4% | 0.88 | +32.7% | -0.39 | -0.24 | -0.26 | -0.34 | SOXL | 0.97 |
| QQQ | 2026-11-13 | 679.89 | -6.6% | -6.8% | -3.9% | +10.0% | +17.8% | -0.07 | -0.2% | True | 42.82 | -10.5% | +21.5% | -14.8% | 0.36 | +22.7% | -0.17 | -0.08 | -0.20 | -0.33 | USD | 0.90 |
| SOXL | 2026-11-13 | 58.32 | -45.7% | -61.5% | -64.5% | +33.5% | +145.8% | -0.19 | -53.0% | False | 37.37 | -80.6% | +147.6% | -86.4% | 0.94 | +30.4% | -0.20 | -0.12 | -0.16 | -0.16 | PSI | 0.97 |
| USD | 2026-11-13 | 54.89 | -33.3% | -42.5% | -42.4% | -1.8% | +47.3% | -0.15 | -30.2% | True | 34.58 | -51.5% | +81.0% | -55.6% | 0.34 | +25.8% | -0.19 | -0.10 | -0.16 | -0.14 | SOXL | 0.94 |

**Legend** (all returns/ratios are decimals unless shown as %):
- `quote_date` — date of the last price bar used (YYYY-MM-DD)
- `close` — last close, fund currency
- `ret_*` — trailing total return, DECIMAL (0.12 = +12%); ret_ytd = since the prior year's last close (first close for a fund listed this year)
- `ret_12_1` — 12-1 momentum: return from 252 bars ago to 21 bars ago (skips the latest month, the standard formation window in momentum research), DECIMAL
- `fip_id_12_1` — information discreteness over the 12-1 window (Da, Gurun & Warachka 2014): sign(ret_12_1) x (share of down days - share of up days), -1..1. NEGATIVE = the move came continuously (many small days its way); POSITIVE = it came from a few large days
- `nearest_fund_1y` — the OTHER watchlist fund whose daily returns correlate most with this one over the last 252 bars (full matrix: correlation_1y.csv)
- `nearest_fund_corr_1y` — that correlation, -1..1. ~0.9+ means the two are close to one bet
- `close_over_sma*` — (close / SMA) - 1, decimal
- `sma*` — simple moving average of close over N bars (sma200 = 200 bars), price units
- `sma50_above_sma200` — boolean fact
- `rsi14` — Wilder RSI(14), 0-100
- `ann_vol_1y` — annualised stdev of daily returns, last 252d, decimal
- `max_dd_1y` — worst peak-to-trough over last 252d, decimal (negative)
- `dist_from_252d_high` — (close / 252d high) - 1, decimal (0 = at the high)
- `sharpe_1y` — annualised Sharpe, last 252d, rf = run.yaml risk_free_annual
- `dollar_vol_20d_vs_63d` — 20d avg dollar volume vs 63d avg, decimal (participation trend)
- `obv_trend_*` — OBV change over N days / (avg volume x N); >0 = volume skewed to up days. COMPARE the 10/21/63d windows — a sign flip from long to short means the long window is a STALE signal (old decline), not a current one
- `cmf*` — Chaikin Money Flow over N days (-1.0 to 1.0; >0 = net buying accumulation / inflow, <0 = distribution / outflow)
- `cmf_delta_*` — spread of short CMF minus long CMF (>0 = accelerating net inflow / positive inflection)