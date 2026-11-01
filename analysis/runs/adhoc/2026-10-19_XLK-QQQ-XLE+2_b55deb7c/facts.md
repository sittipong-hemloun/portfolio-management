| ticker | quote_date | close | ret_1m | ret_3m | ret_6m | ret_12m | close_over_sma200 | sma50_above_sma200 | rsi14 | dist_from_252d_high | ann_vol_1y | max_dd_1y | sharpe_1y | dollar_vol_20d_vs_63d | obv_trend_21d | obv_trend_63d | cmf20 | cmf_delta_10_60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DRAM | 2026-10-16 | 46.45 | -19.6% | -12.5% | +30.5% |  |  |  | 27.10 | -42.5% | +87.1% | -44.4% | 1.48 | -24.6% | -0.37 | -0.04 | 0.04 | -0.07 |
| QQQ | 2026-10-16 | 709.80 | -0.9% | +2.1% | +9.6% | +18.4% | +5.4% | True | 35.14 | -6.6% | +19.8% | -12.0% | 0.75 | +4.0% | -0.05 | -0.08 | 0.06 | -0.11 |
| XLE | 2026-10-16 | 68.24 | +6.5% | +18.5% | +25.7% | +62.6% | +19.7% | True | 69.70 | +0.0% | +22.0% | -15.0% | 2.13 | +11.6% | 0.17 | 0.17 | 0.07 | 0.24 |
| XLK | 2026-10-16 | 183.47 | -2.3% | +4.5% | +19.1% | +29.7% | +9.7% | True | 33.44 | -9.2% | +26.5% | -15.9% | 0.96 | +13.7% | -0.09 | -0.08 | 0.07 | -0.09 |
| XOP | 2026-10-16 | 200.38 | +4.5% | +18.3% | +26.6% | +62.4% | +20.8% | True | 64.82 | +0.0% | +28.8% | -18.5% | 1.69 | +0.5% | -0.01 | 0.16 | -0.05 | 0.15 |

**Legend** (all returns/ratios are decimals unless shown as %):
- `quote_date` — date of the last price bar used (YYYY-MM-DD)
- `close` — last close, fund currency
- `ret_*` — trailing total return, DECIMAL (0.12 = +12%); ret_ytd = since the prior year's last close (first close for a fund listed this year)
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