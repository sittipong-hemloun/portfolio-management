# Evidence prior

Signals (config/run.yaml `prior_signals`): `ret_12_1_over_vol` (higher is better), `close_over_sma200` (higher is better), `dist_from_252d_high` (higher is better). 67 funds ranked (watchlist minus leveraged rows and hedges).

- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)
- `prior_tercile` — top / middle / bottom third of the ranked funds
- `<signal>_pctile` — percentile on that signal alone
- `prior_via` — a leveraged long fund shows its underlying's rank
- `prior_note` — why a fund has no rank

| ticker | prior_pctile | prior_tercile | ret_12_1_over_vol_pctile | close_over_sma200_pctile | dist_from_252d_high_pctile | prior_via | prior_note |
|---|---|---|---|---|---|---|---|
| IHF | 0.99 | top | 0.76 | 0.94 | 1.00 |  |  |
| IBB | 0.99 | top | 0.79 | 0.96 | 0.96 |  |  |
| MLPX | 0.97 | top | 0.99 | 0.69 | 0.90 |  |  |
| XBI | 0.96 | top | 0.82 | 0.87 | 0.85 |  |  |
| CIBR | 0.94 | top | 0.88 | 0.93 | 0.67 |  |  |
| MOO | 0.93 | top | 0.84 | 0.73 | 0.91 |  |  |
| BUG | 0.91 | top | 0.81 | 1.00 | 0.66 |  |  |
| ARKG | 0.90 | top | 0.93 | 0.97 | 0.54 |  |  |
| KIE | 0.88 | top | 0.51 | 0.88 | 0.97 |  |  |
| KRE | 0.87 | top | 0.69 | 0.78 | 0.88 |  |  |
| PEJ | 0.85 | top | 0.58 | 0.82 | 0.93 |  |  |
| SKYY | 0.84 | top | 0.70 | 0.91 | 0.70 |  |  |
| WCLD | 0.82 | top | 0.60 | 0.99 | 0.73 |  |  |
| FCG | 0.81 | top | 0.85 | 0.67 | 0.72 |  |  |
| KBWB | 0.78 | top | 0.66 | 0.75 | 0.82 |  |  |
| XRT | 0.78 | top | 0.48 | 0.81 | 0.94 |  |  |
| PHO | 0.75 | top | 0.25 | 0.90 | 0.99 |  |  |
| IFRA | 0.75 | top | 0.67 | 0.63 | 0.84 |  |  |
| PAVE | 0.73 | top | 0.61 | 0.64 | 0.76 |  |  |
| FDN | 0.72 | top | 0.52 | 0.72 | 0.78 |  |  |
| IAI | 0.69 | top | 0.37 | 0.76 | 0.87 |  |  |
| IGV | 0.69 | top | 0.36 | 0.84 | 0.81 |  |  |
| JETS | 0.67 | top | 0.42 | 0.79 | 0.75 |  |  |
| IGPT | 0.66 | middle | 0.94 | 0.61 | 0.37 |  |  |
| PSCE | 0.64 | middle | 0.97 | 0.34 | 0.58 |  |  |
| SMH | 0.63 | middle | 0.96 | 0.54 | 0.36 |  |  |
| SOXX | 0.61 | middle | 1.00 | 0.55 | 0.25 |  |  |
| OIH | 0.60 | middle | 0.87 | 0.42 | 0.52 |  |  |
| QTUM | 0.57 | middle | 0.75 | 0.60 | 0.45 |  |  |
| SOXQ | 0.57 | middle | 0.91 | 0.58 | 0.30 |  |  |
| IHI | 0.55 | middle | 0.04 | 0.85 | 0.79 |  |  |
| DTCR | 0.54 | middle | 0.73 | 0.46 | 0.46 |  |  |
| FAN | 0.52 | middle | 0.55 | 0.49 | 0.60 |  |  |
| ROBO | 0.51 | middle | 0.63 | 0.43 | 0.57 |  |  |
| XSD | 0.49 | middle | 0.78 | 0.57 | 0.24 |  |  |
| PPA | 0.48 | middle | 0.34 | 0.51 | 0.69 |  |  |
| GRID | 0.46 | middle | 0.64 | 0.33 | 0.55 |  |  |
| XHB | 0.45 | middle | 0.21 | 0.66 | 0.63 |  |  |
| ITA | 0.43 | middle | 0.30 | 0.52 | 0.64 |  |  |
| AIS | 0.42 | middle | 0.90 | 0.37 | 0.16 |  |  |
| ITB | 0.40 | middle | 0.10 | 0.70 | 0.61 |  |  |
| COPX | 0.39 | middle | 0.72 | 0.24 | 0.39 |  |  |
| ARKX | 0.37 | middle | 0.40 | 0.45 | 0.48 |  |  |
| WOOD | 0.36 | middle | 0.33 | 0.48 | 0.49 |  |  |
| XAR | 0.34 | middle | 0.27 | 0.36 | 0.51 |  |  |
| UFO | 0.33 | bottom | 0.54 | 0.28 | 0.15 |  |  |
| SHLD | 0.31 | bottom | 0.13 | 0.40 | 0.42 |  |  |
| XME | 0.31 | bottom | 0.43 | 0.21 | 0.31 |  |  |
| BOTZ | 0.28 | bottom | 0.28 | 0.25 | 0.40 |  |  |
| SIL | 0.27 | bottom | 0.57 | 0.19 | 0.18 |  |  |
| GDXJ | 0.25 | bottom | 0.45 | 0.27 | 0.19 |  |  |
| MSOS | 0.24 | bottom | 0.31 | 0.39 | 0.13 |  |  |
| BATT | 0.22 | bottom | 0.39 | 0.16 | 0.27 |  |  |
| LIT | 0.21 | bottom | 0.49 | 0.12 | 0.21 |  |  |
| BLOK | 0.19 | bottom | 0.24 | 0.22 | 0.34 |  |  |
| BETZ | 0.18 | bottom | 0.03 | 0.30 | 0.43 |  |  |
| SILJ | 0.16 | bottom | 0.46 | 0.15 | 0.12 |  |  |
| NUKZ | 0.15 | bottom | 0.16 | 0.18 | 0.33 |  |  |
| SOCL | 0.13 | bottom | 0.01 | 0.31 | 0.28 |  |  |
| IDRV | 0.12 | bottom | 0.07 | 0.13 | 0.22 |  |  |
| TAN | 0.10 | bottom | 0.12 | 0.10 | 0.10 |  |  |
| URAA | 0.09 | bottom | 0.18 | 0.06 | 0.07 | URA | not_in_ranking_universe |
| URA | 0.09 | bottom | 0.18 | 0.06 | 0.07 |  |  |
| REMX | 0.07 | bottom | 0.22 | 0.03 | 0.04 |  |  |
| URNM | 0.06 | bottom | 0.15 | 0.07 | 0.06 |  |  |
| NLR | 0.04 | bottom | 0.06 | 0.09 | 0.09 |  |  |
| WGMI | 0.03 | bottom | 0.19 | 0.01 | 0.01 |  |  |
| URNJ | 0.01 | bottom | 0.09 | 0.04 | 0.03 |  |  |
| BTAL |  |  |  |  |  |  | not_in_ranking_universe |
| DBMF |  |  |  |  |  |  | not_in_ranking_universe |
| SH |  |  |  |  |  |  | not_in_ranking_universe |
| TTXU |  |  |  |  |  |  | not_in_ranking_universe |
| UUP |  |  |  |  |  |  | not_in_ranking_universe |
| VIXY |  |  |  |  |  |  | not_in_ranking_universe |

A rank on price history only, not a recommendation. It has ordered this watchlist's forward returns slightly better than chance (`make signal-test`, row `prior`), with long stretches where it did not. It sees no business demand, valuation or news: lead with fundamentals, and say so plainly when a pick sits in the bottom third here.
