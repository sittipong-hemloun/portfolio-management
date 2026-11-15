# Evidence prior

Signals (config/run.yaml `prior_signals`): `ret_12_1_over_vol` (higher is better), `close_over_sma200` (higher is better), `dist_from_252d_high` (higher is better). 67 funds ranked (watchlist minus leveraged rows and hedges).

- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)
- `prior_tercile` — top / middle / bottom third of the ranked funds
- `<signal>_pctile` — percentile on that signal alone
- `prior_via` — a leveraged long fund shows its underlying's rank
- `prior_note` — why a fund has no rank

| ticker | prior_pctile | prior_tercile | ret_12_1_over_vol_pctile | close_over_sma200_pctile | dist_from_252d_high_pctile | prior_via | prior_note |
|---|---|---|---|---|---|---|---|
| IHF | 1.00 | top | 0.85 | 0.97 | 1.00 |  |  |
| IBB | 0.99 | top | 0.84 | 0.96 | 0.93 |  |  |
| MLPX | 0.97 | top | 0.91 | 0.70 | 0.91 |  |  |
| CIBR | 0.96 | top | 0.88 | 0.93 | 0.70 |  |  |
| PEJ | 0.93 | top | 0.67 | 0.82 | 0.94 |  |  |
| BUG | 0.93 | top | 0.78 | 1.00 | 0.66 |  |  |
| FCG | 0.93 | top | 0.81 | 0.78 | 0.85 |  |  |
| MOO | 0.89 | top | 0.79 | 0.72 | 0.90 |  |  |
| KIE | 0.89 | top | 0.54 | 0.88 | 0.99 |  |  |
| KRE | 0.87 | top | 0.72 | 0.79 | 0.88 |  |  |
| XBI | 0.84 | top | 0.82 | 0.81 | 0.75 |  |  |
| WCLD | 0.84 | top | 0.63 | 0.99 | 0.76 |  |  |
| ARKG | 0.81 | top | 1.00 | 0.94 | 0.42 |  |  |
| XRT | 0.81 | top | 0.57 | 0.84 | 0.96 |  |  |
| SKYY | 0.79 | top | 0.70 | 0.91 | 0.72 |  |  |
| KBWB | 0.78 | top | 0.66 | 0.75 | 0.84 |  |  |
| PHO | 0.76 | top | 0.28 | 0.90 | 0.97 |  |  |
| IFRA | 0.75 | top | 0.64 | 0.64 | 0.82 |  |  |
| PSCE | 0.73 | top | 0.96 | 0.51 | 0.61 |  |  |
| OIH | 0.70 | top | 0.87 | 0.55 | 0.57 |  |  |
| IGV | 0.70 | top | 0.34 | 0.85 | 0.79 |  |  |
| IAI | 0.70 | top | 0.36 | 0.76 | 0.87 |  |  |
| PAVE | 0.66 | middle | 0.61 | 0.63 | 0.73 |  |  |
| FDN | 0.66 | middle | 0.51 | 0.69 | 0.78 |  |  |
| IGPT | 0.64 | middle | 0.94 | 0.61 | 0.39 |  |  |
| JETS | 0.63 | middle | 0.40 | 0.73 | 0.69 |  |  |
| QTUM | 0.61 | middle | 0.75 | 0.58 | 0.48 |  |  |
| SMH | 0.60 | middle | 0.97 | 0.46 | 0.34 |  |  |
| SOXX | 0.58 | middle | 0.99 | 0.48 | 0.27 |  |  |
| IHI | 0.57 | middle | 0.04 | 0.87 | 0.81 |  |  |
| SOXQ | 0.55 | middle | 0.93 | 0.49 | 0.28 |  |  |
| DTCR | 0.54 | middle | 0.73 | 0.43 | 0.51 |  |  |
| FAN | 0.52 | middle | 0.49 | 0.54 | 0.58 |  |  |
| PPA | 0.51 | middle | 0.39 | 0.52 | 0.67 |  |  |
| ROBO | 0.49 | middle | 0.60 | 0.42 | 0.52 |  |  |
| ITA | 0.48 | middle | 0.33 | 0.57 | 0.63 |  |  |
| GRID | 0.46 | middle | 0.58 | 0.37 | 0.55 |  |  |
| XHB | 0.46 | middle | 0.21 | 0.66 | 0.64 |  |  |
| XSD | 0.43 | middle | 0.76 | 0.45 | 0.24 |  |  |
| ITB | 0.42 | middle | 0.16 | 0.67 | 0.60 |  |  |
| WOOD | 0.40 | middle | 0.27 | 0.60 | 0.54 |  |  |
| AIS | 0.39 | middle | 0.90 | 0.31 | 0.16 |  |  |
| ARKX | 0.37 | middle | 0.42 | 0.40 | 0.46 |  |  |
| COPX | 0.36 | middle | 0.69 | 0.21 | 0.33 |  |  |
| XAR | 0.34 | middle | 0.30 | 0.33 | 0.49 |  |  |
| SHLD | 0.33 | bottom | 0.22 | 0.39 | 0.43 |  |  |
| UFO | 0.31 | bottom | 0.55 | 0.30 | 0.15 |  |  |
| XME | 0.30 | bottom | 0.43 | 0.24 | 0.31 |  |  |
| BOTZ | 0.28 | bottom | 0.25 | 0.28 | 0.40 |  |  |
| GDXJ | 0.27 | bottom | 0.46 | 0.27 | 0.19 |  |  |
| SIL | 0.25 | bottom | 0.52 | 0.18 | 0.18 |  |  |
| BLOK | 0.24 | bottom | 0.24 | 0.25 | 0.36 |  |  |
| LIT | 0.22 | bottom | 0.48 | 0.13 | 0.21 |  |  |
| BETZ | 0.22 | bottom | 0.03 | 0.34 | 0.45 |  |  |
| BATT | 0.19 | bottom | 0.37 | 0.16 | 0.25 |  |  |
| SILJ | 0.18 | bottom | 0.45 | 0.12 | 0.13 |  |  |
| SOCL | 0.16 | bottom | 0.01 | 0.36 | 0.30 |  |  |
| NUKZ | 0.16 | bottom | 0.10 | 0.19 | 0.37 |  |  |
| MSOS | 0.13 | bottom | 0.31 | 0.22 | 0.10 |  |  |
| IDRV | 0.12 | bottom | 0.07 | 0.15 | 0.22 |  |  |
| TAN | 0.10 | bottom | 0.12 | 0.10 | 0.12 |  |  |
| URA | 0.09 | bottom | 0.13 | 0.07 | 0.07 |  |  |
| URAA | 0.09 | bottom | 0.13 | 0.07 | 0.07 | URA | not_in_ranking_universe |
| URNM | 0.07 | bottom | 0.15 | 0.06 | 0.06 |  |  |
| REMX | 0.07 | bottom | 0.18 | 0.04 | 0.04 |  |  |
| NLR | 0.04 | bottom | 0.06 | 0.09 | 0.09 |  |  |
| WGMI | 0.03 | bottom | 0.19 | 0.01 | 0.01 |  |  |
| URNJ | 0.01 | bottom | 0.09 | 0.03 | 0.03 |  |  |
| BTAL |  |  |  |  |  |  | not_in_ranking_universe |
| DBMF |  |  |  |  |  |  | not_in_ranking_universe |
| SH |  |  |  |  |  |  | not_in_ranking_universe |
| TTXU |  |  |  |  |  |  | not_in_ranking_universe |
| UUP |  |  |  |  |  |  | not_in_ranking_universe |
| VIXY |  |  |  |  |  |  | not_in_ranking_universe |

A rank on price history only, not a recommendation. It has ordered this watchlist's forward returns slightly better than chance (`make signal-test`, row `prior`), with long stretches where it did not. It sees no business demand, valuation or news: lead with fundamentals, and say so plainly when a pick sits in the bottom third here.
