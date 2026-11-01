| ticker | quote_date | close | ret_1m | ret_3m | ret_6m | ret_12m | ret_12_1 | fip_id_12_1 | close_over_sma200 | sma50_above_sma200 | rsi14 | dist_from_252d_high | ann_vol_1y | max_dd_1y | sharpe_1y | dollar_vol_20d_vs_63d | obv_trend_21d | obv_trend_63d | cmf20 | cmf_delta_10_60 | nearest_fund_1y | nearest_fund_corr_1y |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BBH | 2026-10-30 | 257.98 | +8.1% | +26.3% | +40.9% | +46.6% | +35.7% | 0.00 | +24.8% | True | 67.52 | +0.0% | +22.5% | -10.5% | 1.64 | +19.8% | 0.16 | 0.16 | 0.12 | -0.01 | QQQ | 0.23 |
| CLOU | 2026-10-30 | 28.02 | -3.4% | +8.5% | +33.1% | +18.4% | +22.5% | -0.04 | +18.9% | True | 41.72 | -8.6% | +33.4% | -27.2% | 0.55 | -13.0% | -0.28 | 0.05 | -0.05 | 0.07 | XLK | 0.39 |
| DRAM | 2026-10-30 | 48.01 | -22.6% | -6.1% | +18.8% |  |  |  |  |  | 41.04 | -40.5% | +86.4% | -44.4% | 1.48 | -9.9% | -0.39 | 0.05 | -0.01 | 0.05 | PSI | 0.84 |
| PSI | 2026-10-30 | 118.63 | -23.9% | -14.7% | -12.2% | +51.0% | +98.4% | -0.18 | -9.2% | True | 36.36 | -36.8% | +54.5% | -37.6% | 0.96 | +31.6% | -0.41 | 0.00 | -0.06 | -0.11 | XLK | 0.86 |
| QQQ | 2026-10-30 | 690.49 | -6.9% | -1.3% | +2.6% | +9.1% | +17.3% | -0.07 | +1.8% | True | 34.93 | -9.1% | +20.3% | -11.7% | 0.34 | +12.2% | -0.34 | -0.09 | -0.02 | -0.02 | XLK | 0.96 |
| XLK | 2026-10-30 | 179.51 | -9.3% | +0.9% | +11.2% | +18.7% | +30.7% | -0.18 | +6.1% | True | 36.85 | -11.1% | +27.1% | -15.9% | 0.62 | +21.0% | -0.21 | -0.01 | 0.03 | 0.06 | QQQ | 0.96 |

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