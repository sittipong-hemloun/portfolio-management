# Evidence prior

Signals (config/run.yaml `prior_signals`): `ret_12_1_over_vol` (higher is better), `close_over_sma200` (higher is better), `dist_from_252d_high` (higher is better). 67 funds ranked (watchlist minus leveraged rows and hedges).

- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)
- `prior_tercile` — top / middle / bottom third of the ranked funds
- `<signal>_pctile` — percentile on that signal alone
- `prior_via` — a leveraged long fund shows its underlying's rank
- `prior_note` — why a fund has no rank

| ticker | prior_pctile | prior_tercile | ret_12_1_over_vol_pctile | close_over_sma200_pctile | dist_from_252d_high_pctile | prior_via | prior_note |
|---|---|---|---|---|---|---|---|
| BUG | 1.00 | top | 0.97 | 1.00 | 0.93 |  |  |
| IBB | 0.99 | top | 0.91 | 0.97 | 0.99 |  |  |
| MLPX | 0.97 | top | 1.00 | 0.81 | 0.94 |  |  |
| CIBR | 0.96 | top | 0.87 | 0.94 | 0.88 |  |  |
| IHF | 0.94 | top | 0.93 | 0.84 | 0.85 |  |  |
| XBI | 0.93 | top | 0.78 | 0.93 | 0.91 |  |  |
| PEJ | 0.91 | top | 0.70 | 0.90 | 0.97 |  |  |
| ARKG | 0.90 | top | 0.99 | 0.96 | 0.57 |  |  |
| WCLD | 0.88 | top | 0.66 | 0.99 | 0.82 |  |  |
| PHO | 0.87 | top | 0.54 | 0.91 | 0.99 |  |  |
| KIE | 0.85 | top | 0.60 | 0.88 | 0.96 |  |  |
| IFRA | 0.84 | top | 0.75 | 0.75 | 0.87 |  |  |
| MOO | 0.82 | top | 0.85 | 0.66 | 0.84 |  |  |
| FCG | 0.81 | top | 0.79 | 0.73 | 0.76 |  |  |
| XRT | 0.79 | top | 0.54 | 0.79 | 0.90 |  |  |
| SKYY | 0.78 | top | 0.63 | 0.87 | 0.68 |  |  |
| PAVE | 0.76 | top | 0.67 | 0.67 | 0.81 |  |  |
| KRE | 0.75 | top | 0.76 | 0.64 | 0.74 |  |  |
| PSCE | 0.73 | top | 0.96 | 0.52 | 0.60 |  |  |
| OIH | 0.72 | top | 0.94 | 0.57 | 0.56 |  |  |
| KBWB | 0.70 | top | 0.69 | 0.61 | 0.66 |  |  |
| IGV | 0.69 | top | 0.36 | 0.82 | 0.78 |  |  |
| IAI | 0.67 | top | 0.43 | 0.69 | 0.79 |  |  |
| JETS | 0.66 | middle | 0.45 | 0.78 | 0.65 |  |  |
| PPA | 0.64 | middle | 0.57 | 0.60 | 0.71 |  |  |
| ITA | 0.63 | middle | 0.49 | 0.63 | 0.69 |  |  |
| FDN | 0.61 | middle | 0.31 | 0.70 | 0.72 |  |  |
| IHI | 0.60 | middle | 0.10 | 0.85 | 0.75 |  |  |
| XHB | 0.58 | middle | 0.34 | 0.72 | 0.63 |  |  |
| IGPT | 0.57 | middle | 0.81 | 0.48 | 0.38 |  |  |
| QTUM | 0.55 | middle | 0.64 | 0.55 | 0.47 |  |  |
| FAN | 0.54 | middle | 0.61 | 0.49 | 0.54 |  |  |
| ITB | 0.52 | middle | 0.25 | 0.76 | 0.62 |  |  |
| GRID | 0.51 | middle | 0.52 | 0.51 | 0.59 |  |  |
| SMH | 0.49 | middle | 0.88 | 0.31 | 0.34 |  |  |
| SHLD | 0.48 | middle | 0.42 | 0.58 | 0.53 |  |  |
| SOXX | 0.46 | middle | 0.90 | 0.37 | 0.25 |  |  |
| SOXQ | 0.45 | middle | 0.82 | 0.39 | 0.29 |  |  |
| DTCR | 0.43 | middle | 0.73 | 0.34 | 0.43 |  |  |
| ROBO | 0.42 | middle | 0.51 | 0.45 | 0.50 |  |  |
| XSD | 0.40 | middle | 0.72 | 0.40 | 0.26 |  |  |
| XAR | 0.39 | middle | 0.40 | 0.46 | 0.51 |  |  |
| ARKX | 0.37 | middle | 0.46 | 0.42 | 0.44 |  |  |
| AIS | 0.36 | middle | 0.84 | 0.27 | 0.18 |  |  |
| WOOD | 0.34 | middle | 0.24 | 0.54 | 0.49 |  |  |
| UFO | 0.33 | bottom | 0.58 | 0.33 | 0.16 |  |  |
| BOTZ | 0.31 | bottom | 0.21 | 0.36 | 0.46 |  |  |
| COPX | 0.30 | bottom | 0.48 | 0.18 | 0.31 |  |  |
| XME | 0.28 | bottom | 0.37 | 0.22 | 0.35 |  |  |
| NUKZ | 0.27 | bottom | 0.18 | 0.28 | 0.40 |  |  |
| MSOS | 0.25 | bottom | 0.39 | 0.24 | 0.15 |  |  |
| BATT | 0.24 | bottom | 0.33 | 0.16 | 0.28 |  |  |
| SOCL | 0.22 | bottom | 0.01 | 0.43 | 0.32 |  |  |
| BETZ | 0.21 | bottom | 0.03 | 0.30 | 0.41 |  |  |
| GDXJ | 0.19 | bottom | 0.27 | 0.25 | 0.21 |  |  |
| BLOK | 0.18 | bottom | 0.15 | 0.21 | 0.37 |  |  |
| SIL | 0.16 | bottom | 0.30 | 0.19 | 0.19 |  |  |
| LIT | 0.15 | bottom | 0.28 | 0.13 | 0.22 |  |  |
| SILJ | 0.13 | bottom | 0.22 | 0.12 | 0.13 |  |  |
| IDRV | 0.12 | bottom | 0.04 | 0.15 | 0.24 |  |  |
| TAN | 0.10 | bottom | 0.19 | 0.10 | 0.12 |  |  |
| URNM | 0.09 | bottom | 0.16 | 0.07 | 0.06 |  |  |
| URA | 0.07 | bottom | 0.13 | 0.06 | 0.07 |  |  |
| URAA | 0.07 | bottom | 0.13 | 0.06 | 0.07 | URA | not_in_ranking_universe |
| NLR | 0.06 | bottom | 0.07 | 0.09 | 0.09 |  |  |
| URNJ | 0.04 | bottom | 0.12 | 0.04 | 0.03 |  |  |
| REMX | 0.03 | bottom | 0.06 | 0.03 | 0.04 |  |  |
| WGMI | 0.01 | bottom | 0.09 | 0.01 | 0.01 |  |  |
| BTAL |  |  |  |  |  |  | not_in_ranking_universe |
| DBMF |  |  |  |  |  |  | not_in_ranking_universe |
| DRAM |  |  |  |  | 0.10 |  | no_signal: ret_12_1_over_vol, close_over_sma200 |
| SH |  |  |  |  |  |  | not_in_ranking_universe |
| TTXU |  |  |  |  |  |  | not_in_ranking_universe |
| UUP |  |  |  |  |  |  | not_in_ranking_universe |
| VIXY |  |  |  |  |  |  | not_in_ranking_universe |

A rank on price history only, not a recommendation. It has ordered this watchlist's forward returns slightly better than chance (`make signal-test`, row `prior`), with long stretches where it did not. It sees no business demand, valuation or news: lead with fundamentals, and say so plainly when a pick sits in the bottom third here.
