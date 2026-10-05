| ticker | name | sub_sector | group | quote_date | close | ret_1m | ret_3m | ret_6m | ret_12m | rs_3m | rs_6m | rrg_ratio | rrg_momentum | rrg_quadrant | close_over_sma200 | sma50_above_sma200 | rsi14 | dist_from_252d_high | ann_vol_1y | max_dd_1y | sharpe_1y | dollar_vol_20d_vs_63d | obv_trend_21d | obv_trend_63d | cmf20 | cmf_delta_10_60 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TTXU | Direxion Daily Technology Top 5 Bull 2X ETF | 2x daily-reset leveraged top-5 US technology mega-caps | ai_automation | 2026-10-02 | 37.45 | +8.5% | +23.8% | +138.3% |  | +13.4% | +61.5% | 101.03 | 99.85 | weakening | +45.5% | True | 63.35 | -1.8% | +61.4% | -51.5% | 0.87 | -20.6% | 0.15 | 0.06 | -0.08 | 0.20 |
| URAA | Direxion Daily Uranium Bull 2X ETF | 2x daily-reset leveraged uranium miners (swaps + URA/URNM/NLR) | energy_transition | 2026-10-02 | 19.40 | -22.0% | -23.7% | -45.2% | -49.8% | -35.8% | -48.9% | 98.25 | 99.72 | lagging | -42.3% | False | 36.16 | -68.3% | +97.3% | -69.1% | -0.26 | -20.4% | -0.33 | 0.00 | -0.23 | -0.17 |

**Legend** (all returns/ratios are decimals unless shown as %):
- `name` — fund name (watchlist tag)
- `sub_sector` — your sub-sector tag from config/watchlist.yaml (not computed)
- `group` — your group tag from config/watchlist.yaml (not computed)
- `quote_date` — date of the last price bar used (YYYY-MM-DD)
- `close` — last close, fund currency
- `ret_*` — trailing total return, DECIMAL (0.12 = +12%); ret_ytd = year-to-date
- `rs_*` — change in price/benchmark ratio over the window, decimal
- `rrg_ratio` — RRG RS-Ratio, ~100-centred (>100 = outperforming benchmark trend)
- `rrg_momentum` — RRG RS-Momentum, ~100-centred (>100 = RS-Ratio rising)
- `rrg_quadrant` — leading | weakening | lagging | improving (geometric region only)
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