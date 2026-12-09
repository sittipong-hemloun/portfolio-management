# Evidence prior

Signals (config/run.yaml `prior_signals`): `ret_12_1_over_vol` (higher is better), `close_over_sma200` (higher is better), `dist_from_252d_high` (higher is better). 67 funds ranked (watchlist minus leveraged rows and hedges).

- `prior_pctile` — percentile of the fund's mean signal percentile (1 = best)
- `prior_tercile` — top / middle / bottom third of the ranked funds
- `<signal>_pctile` — percentile on that signal alone
- `prior_via` — a leveraged long fund shows its underlying's rank
- `prior_note` — why a fund has no rank

| ticker | prior_pctile | prior_tercile | ret_12_1_over_vol_pctile | close_over_sma200_pctile | dist_from_252d_high_pctile | prior_via | prior_note |
|---|---|---|---|---|---|---|---|
| BUG | 1.00 | top | 0.94 | 1.00 | 0.97 |  |  |
| IBB | 0.99 | top | 0.97 | 0.96 | 0.97 |  |  |
| CIBR | 0.97 | top | 0.90 | 0.99 | 0.97 |  |  |
| IHF | 0.96 | top | 0.99 | 0.87 | 0.88 |  |  |
| XBI | 0.94 | top | 0.91 | 0.93 | 0.90 |  |  |
| MLPX | 0.93 | top | 0.96 | 0.81 | 0.93 |  |  |
| PEJ | 0.91 | top | 0.81 | 0.88 | 0.97 |  |  |
| KIE | 0.90 | top | 0.76 | 0.85 | 0.91 |  |  |
| ARKG | 0.88 | top | 1.00 | 0.94 | 0.54 |  |  |
| WCLD | 0.87 | top | 0.66 | 0.97 | 0.85 |  |  |
| MOO | 0.85 | top | 0.93 | 0.70 | 0.82 |  |  |
| PHO | 0.84 | top | 0.57 | 0.91 | 0.97 |  |  |
| SKYY | 0.82 | top | 0.67 | 0.90 | 0.75 |  |  |
| IFRA | 0.81 | top | 0.70 | 0.75 | 0.84 |  |  |
| XRT | 0.79 | top | 0.58 | 0.79 | 0.87 |  |  |
| PAVE | 0.78 | top | 0.61 | 0.72 | 0.81 |  |  |
| KRE | 0.76 | top | 0.78 | 0.60 | 0.69 |  |  |
| KBWB | 0.75 | top | 0.73 | 0.58 | 0.62 |  |  |
| JETS | 0.73 | top | 0.51 | 0.76 | 0.65 |  |  |
| FCG | 0.72 | top | 0.63 | 0.61 | 0.68 |  |  |
| FAN | 0.70 | top | 0.75 | 0.55 | 0.59 |  |  |
| IGV | 0.69 | top | 0.27 | 0.82 | 0.79 |  |  |
| IAI | 0.67 | top | 0.52 | 0.63 | 0.72 |  |  |
| PPA | 0.66 | middle | 0.45 | 0.66 | 0.76 |  |  |
| ITA | 0.64 | middle | 0.46 | 0.67 | 0.71 |  |  |
| FDN | 0.63 | middle | 0.39 | 0.69 | 0.74 |  |  |
| IHI | 0.61 | middle | 0.19 | 0.84 | 0.78 |  |  |
| OIH | 0.60 | middle | 0.72 | 0.51 | 0.53 |  |  |
| XHB | 0.58 | middle | 0.36 | 0.73 | 0.66 |  |  |
| IGPT | 0.57 | middle | 0.88 | 0.46 | 0.38 |  |  |
| PSCE | 0.55 | middle | 0.64 | 0.48 | 0.56 |  |  |
| DTCR | 0.54 | middle | 0.85 | 0.36 | 0.43 |  |  |
| QTUM | 0.52 | middle | 0.60 | 0.57 | 0.47 |  |  |
| ITB | 0.51 | middle | 0.21 | 0.78 | 0.63 |  |  |
| GRID | 0.49 | middle | 0.49 | 0.52 | 0.57 |  |  |
| SHLD | 0.48 | middle | 0.31 | 0.64 | 0.60 |  |  |
| ROBO | 0.46 | middle | 0.54 | 0.45 | 0.49 |  |  |
| SOXX | 0.45 | middle | 0.87 | 0.33 | 0.24 |  |  |
| SMH | 0.43 | middle | 0.84 | 0.25 | 0.34 |  |  |
| SOXQ | 0.42 | middle | 0.79 | 0.34 | 0.26 |  |  |
| XAR | 0.40 | middle | 0.34 | 0.49 | 0.51 |  |  |
| XSD | 0.39 | middle | 0.69 | 0.37 | 0.28 |  |  |
| WOOD | 0.37 | middle | 0.28 | 0.54 | 0.50 |  |  |
| ARKX | 0.36 | middle | 0.42 | 0.39 | 0.44 |  |  |
| AIS | 0.34 | middle | 0.82 | 0.22 | 0.18 |  |  |
| GDXJ | 0.33 | bottom | 0.37 | 0.42 | 0.25 |  |  |
| UFO | 0.31 | bottom | 0.55 | 0.30 | 0.16 |  |  |
| COPX | 0.30 | bottom | 0.48 | 0.18 | 0.32 |  |  |
| BETZ | 0.28 | bottom | 0.04 | 0.43 | 0.46 |  |  |
| BOTZ | 0.27 | bottom | 0.18 | 0.31 | 0.41 |  |  |
| SIL | 0.25 | bottom | 0.40 | 0.27 | 0.21 |  |  |
| XME | 0.24 | bottom | 0.24 | 0.24 | 0.37 |  |  |
| NUKZ | 0.22 | bottom | 0.15 | 0.28 | 0.40 |  |  |
| SOCL | 0.21 | bottom | 0.01 | 0.40 | 0.35 |  |  |
| MSOS | 0.19 | bottom | 0.43 | 0.19 | 0.12 |  |  |
| BATT | 0.18 | bottom | 0.22 | 0.16 | 0.29 |  |  |
| SILJ | 0.16 | bottom | 0.30 | 0.21 | 0.15 |  |  |
| LIT | 0.15 | bottom | 0.33 | 0.13 | 0.19 |  |  |
| BLOK | 0.13 | bottom | 0.16 | 0.12 | 0.31 |  |  |
| TAN | 0.12 | bottom | 0.25 | 0.10 | 0.10 |  |  |
| IDRV | 0.10 | bottom | 0.09 | 0.15 | 0.22 |  |  |
| URNM | 0.09 | bottom | 0.12 | 0.07 | 0.06 |  |  |
| URA | 0.07 | bottom | 0.10 | 0.06 | 0.07 |  |  |
| URAA | 0.07 | bottom | 0.10 | 0.06 | 0.07 | URA | not_in_ranking_universe |
| NLR | 0.06 | bottom | 0.03 | 0.09 | 0.09 |  |  |
| WGMI | 0.04 | bottom | 0.13 | 0.01 | 0.01 |  |  |
| URNJ | 0.03 | bottom | 0.07 | 0.04 | 0.03 |  |  |
| REMX | 0.01 | bottom | 0.06 | 0.03 | 0.04 |  |  |
| BTAL |  |  |  |  |  |  | not_in_ranking_universe |
| DBMF |  |  |  |  |  |  | not_in_ranking_universe |
| DRAM |  |  |  |  | 0.13 |  | no_signal: ret_12_1_over_vol, close_over_sma200 |
| SH |  |  |  |  |  |  | not_in_ranking_universe |
| TTXU |  |  |  |  |  |  | not_in_ranking_universe |
| UUP |  |  |  |  |  |  | not_in_ranking_universe |
| VIXY |  |  |  |  |  |  | not_in_ranking_universe |

A rank on price history only, not a recommendation. It has ordered this watchlist's forward returns slightly better than chance (`make signal-test`, row `prior`), with long stretches where it did not. It sees no business demand, valuation or news: lead with fundamentals, and say so plainly when a pick sits in the bottom third here.
