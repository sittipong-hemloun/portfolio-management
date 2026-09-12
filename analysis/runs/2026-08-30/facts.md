| ticker | name | sub_sector | group | quote_date | close | ret_1m | ret_3m | ret_6m | ret_12m | rs_3m | rs_6m | rrg_ratio | rrg_momentum | rrg_quadrant | close_over_sma200 | sma50_above_sma200 | rsi14 | dist_from_252d_high | ann_vol_1y | max_dd_1y | sharpe_1y | dollar_vol_20d_vs_63d | obv_trend_21d | obv_trend_63d |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FCG | First Trust Natural Gas | Natural gas E&P | energy_niche | 2026-08-28 | 30.78 | +6.9% | +8.5% | +11.3% | +32.6% | -3.2% | -2.0% | 99.71 | 101.17 | improving | +12.3% | True | 59.10 | -5.4% | +28.1% | -19.7% | 1.01 | +5.5% | 0.14 | -0.01 |
| GDXJ | VanEck Junior Gold Miners | Small/mid-cap gold miners | precious_metals | 2026-08-28 | 128.80 | +30.0% | +8.0% | -17.5% | +69.9% | -3.0% | -4.1% | 99.07 | 98.59 | lagging | +10.0% | False | 61.56 | -17.5% | +56.0% | -41.3% | 1.16 | +7.7% | 0.39 | -0.01 |

**Legend** (all returns/ratios are decimals unless shown as %):
- `quote_date` — date of the last price bar used (YYYY-MM-DD)
- `close` — last close, fund currency
- `ret_*` — trailing total return, DECIMAL (0.12 = +12%); ret_ytd = year-to-date
- `rs_*` — change in price/benchmark ratio over the window, decimal
- `rrg_ratio` — RRG RS-Ratio, ~100-centred (>100 = outperforming benchmark trend)
- `rrg_momentum` — RRG RS-Momentum, ~100-centred (>100 = RS-Ratio rising)
- `rrg_quadrant` — leading | weakening | lagging | improving (geometric region only)
- `close_over_sma*` — (close / SMA) - 1, decimal
- `sma50_above_sma200` — boolean fact
- `rsi14` — Wilder RSI(14), 0-100
- `ann_vol_1y` — annualised stdev of daily returns, last 252d, decimal
- `max_dd_1y` — worst peak-to-trough over last 252d, decimal (negative)
- `dist_from_252d_high` — (close / 252d high) - 1, decimal (0 = at the high)
- `sharpe_1y` — annualised Sharpe, last 252d, rf = run.yaml risk_free_annual
- `dollar_vol_20d_vs_63d` — 20d avg dollar volume vs 63d avg, decimal (participation trend)
- `obv_trend_*` — OBV change over N days / (avg volume x N); >0 = volume skewed to up days. COMPARE the 10/21/63d windows — a sign flip from long to short means the long window is a STALE signal (old decline), not a current one