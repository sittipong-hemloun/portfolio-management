# Evidence prior

Signals (config/run.yaml `prior_signals`): `ret_12_1_over_vol` (higher is better), `close_over_sma200` (higher is better), `dist_from_252d_high` (higher is better). 67 funds ranked (watchlist minus leveraged rows and hedges).

- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)
- `prior_tercile` — top / middle / bottom third of the ranked funds
- `<signal>_pctile` — percentile on that signal alone
- `prior_via` — a leveraged long fund shows its underlying's rank
- `prior_note` — why a fund has no rank

| ticker | prior_pctile | prior_tercile | ret_12_1_over_vol_pctile | close_over_sma200_pctile | dist_from_252d_high_pctile | prior_via | prior_note |
|---|---|---|---|---|---|---|---|
| BUG | 1.00 | top | 0.91 | 1.00 | 0.93 |  |  |
| IBB | 0.99 | top | 0.76 | 0.97 | 0.97 |  |  |
| CIBR | 0.97 | top | 0.87 | 0.96 | 0.79 |  |  |
| MLPX | 0.96 | top | 0.99 | 0.72 | 0.90 |  |  |
| XBI | 0.94 | top | 0.73 | 0.91 | 0.91 |  |  |
| IHF | 0.93 | top | 0.78 | 0.85 | 0.88 |  |  |
| WCLD | 0.91 | top | 0.70 | 0.99 | 0.81 |  |  |
| PEJ | 0.90 | top | 0.64 | 0.87 | 0.96 |  |  |
| KIE | 0.88 | top | 0.52 | 0.93 | 0.99 |  |  |
| ARKG | 0.87 | top | 0.97 | 0.88 | 0.47 |  |  |
| MOO | 0.85 | top | 0.72 | 0.73 | 0.87 |  |  |
| KRE | 0.84 | top | 0.67 | 0.75 | 0.85 |  |  |
| XRT | 0.82 | top | 0.49 | 0.84 | 0.94 |  |  |
| PHO | 0.81 | top | 0.28 | 0.94 | 0.99 |  |  |
| FCG | 0.79 | top | 0.84 | 0.67 | 0.71 |  |  |
| SKYY | 0.78 | top | 0.75 | 0.82 | 0.63 |  |  |
| IFRA | 0.76 | top | 0.66 | 0.70 | 0.82 |  |  |
| KBWB | 0.75 | top | 0.69 | 0.69 | 0.69 |  |  |
| PSCE | 0.73 | top | 0.88 | 0.52 | 0.59 |  |  |
| OIH | 0.72 | top | 0.85 | 0.55 | 0.57 |  |  |
| IGV | 0.70 | top | 0.45 | 0.79 | 0.72 |  |  |
| PAVE | 0.69 | top | 0.57 | 0.63 | 0.75 |  |  |
| IAI | 0.67 | top | 0.46 | 0.66 | 0.76 |  |  |
| JETS | 0.66 | middle | 0.39 | 0.78 | 0.68 |  |  |
| FDN | 0.64 | middle | 0.49 | 0.64 | 0.66 |  |  |
| IGPT | 0.63 | middle | 0.96 | 0.45 | 0.38 |  |  |
| IHI | 0.61 | middle | 0.04 | 0.90 | 0.84 |  |  |
| PPA | 0.60 | middle | 0.51 | 0.58 | 0.65 |  |  |
| QTUM | 0.58 | middle | 0.79 | 0.51 | 0.43 |  |  |
| FAN | 0.57 | middle | 0.63 | 0.54 | 0.56 |  |  |
| ITB | 0.55 | middle | 0.10 | 0.81 | 0.78 |  |  |
| XHB | 0.54 | middle | 0.16 | 0.76 | 0.74 |  |  |
| DTCR | 0.52 | middle | 0.81 | 0.40 | 0.44 |  |  |
| SMH | 0.51 | middle | 0.94 | 0.33 | 0.34 |  |  |
| ROBO | 0.49 | middle | 0.61 | 0.43 | 0.51 |  |  |
| GRID | 0.48 | middle | 0.55 | 0.48 | 0.53 |  |  |
| ITA | 0.46 | middle | 0.34 | 0.60 | 0.62 |  |  |
| SOXX | 0.45 | middle | 1.00 | 0.31 | 0.24 |  |  |
| SOXQ | 0.43 | middle | 0.90 | 0.36 | 0.28 |  |  |
| SHLD | 0.42 | middle | 0.33 | 0.57 | 0.54 |  |  |
| WOOD | 0.40 | middle | 0.22 | 0.61 | 0.60 |  |  |
| XSD | 0.39 | middle | 0.82 | 0.34 | 0.25 |  |  |
| ARKX | 0.37 | middle | 0.54 | 0.39 | 0.41 |  |  |
| AIS | 0.36 | middle | 0.93 | 0.19 | 0.16 |  |  |
| XAR | 0.34 | middle | 0.27 | 0.42 | 0.49 |  |  |
| BOTZ | 0.33 | bottom | 0.25 | 0.37 | 0.46 |  |  |
| UFO | 0.31 | bottom | 0.60 | 0.28 | 0.18 |  |  |
| XME | 0.30 | bottom | 0.43 | 0.27 | 0.35 |  |  |
| COPX | 0.28 | bottom | 0.58 | 0.13 | 0.29 |  |  |
| BETZ | 0.27 | bottom | 0.03 | 0.46 | 0.50 |  |  |
| SOCL | 0.25 | bottom | 0.01 | 0.49 | 0.37 |  |  |
| SIL | 0.24 | bottom | 0.42 | 0.24 | 0.19 |  |  |
| GDXJ | 0.22 | bottom | 0.31 | 0.30 | 0.22 |  |  |
| NUKZ | 0.21 | bottom | 0.18 | 0.25 | 0.40 |  |  |
| MSOS | 0.19 | bottom | 0.40 | 0.22 | 0.13 |  |  |
| BATT | 0.18 | bottom | 0.37 | 0.12 | 0.26 |  |  |
| BLOK | 0.16 | bottom | 0.24 | 0.18 | 0.32 |  |  |
| SILJ | 0.15 | bottom | 0.36 | 0.16 | 0.15 |  |  |
| LIT | 0.13 | bottom | 0.30 | 0.15 | 0.21 |  |  |
| IDRV | 0.12 | bottom | 0.06 | 0.21 | 0.31 |  |  |
| URNM | 0.10 | bottom | 0.21 | 0.07 | 0.06 |  |  |
| URA | 0.09 | bottom | 0.19 | 0.06 | 0.09 |  |  |
| URAA | 0.09 | bottom | 0.19 | 0.06 | 0.09 | URA | not_in_ranking_universe |
| TAN | 0.07 | bottom | 0.12 | 0.10 | 0.12 |  |  |
| NLR | 0.06 | bottom | 0.07 | 0.09 | 0.10 |  |  |
| URNJ | 0.04 | bottom | 0.13 | 0.04 | 0.03 |  |  |
| WGMI | 0.03 | bottom | 0.15 | 0.01 | 0.01 |  |  |
| REMX | 0.01 | bottom | 0.09 | 0.03 | 0.04 |  |  |
| BTAL |  |  |  |  |  |  | not_in_ranking_universe |
| DBMF |  |  |  |  |  |  | not_in_ranking_universe |
| DRAM |  |  |  |  | 0.07 |  | no_signal: ret_12_1_over_vol, close_over_sma200 |
| SH |  |  |  |  |  |  | not_in_ranking_universe |
| TTXU |  |  |  |  |  |  | not_in_ranking_universe |
| UUP |  |  |  |  |  |  | not_in_ranking_universe |
| VIXY |  |  |  |  |  |  | not_in_ranking_universe |

A rank on price history only, not a recommendation. It has ordered this watchlist's forward returns slightly better than chance (`make signal-test`, row `prior`), with long stretches where it did not. It sees no business demand, valuation or news: lead with fundamentals, and say so plainly when a pick sits in the bottom third here.
