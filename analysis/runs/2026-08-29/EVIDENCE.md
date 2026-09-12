# Evidence pack — sub-sector ETF selection

Analysis date **2026-08-29**. Price data: yfinance through **2026-08-27**; latest close
**2026-08-28** cross-checked via Massive/Polygon aggs (yfinance lagged one session).
All figures below were pulled or computed in this session. Facts are dated; opinions are
labelled in the final report, not here.

---

## 1. Macro measurements

| Series | Level | 1m change | Source |
|---|---|---|---|
| UST 3M (BEY) | 3.84% | — | FMP treasury-rates 2026-08-27 |
| UST 2Y | 4.20% | — | FMP |
| UST 10Y | 4.67% | +5bp | FMP |
| UST 30Y | 5.19% | +4.8bp (+20.6bp 3m) | FMP |
| Fed funds effective | 3.63% (Jul avg) | — | FMP economics |
| CPI index | 332.813 (Jul) | +0.07% m/m | FMP economics |
| Unemployment | 4.1% (Jul), from 4.2% | improving | FMP economics |
| DXY | 99.16 | −1.63% | yfinance |
| VIX | 14.51 | −30% | yfinance |
| HYG/LQD | 0.7483 | +0.0027 | yfinance |
| Gold | $4,609.70 | +14.25% | yfinance |
| Silver | $69.43 | +20.0% | yfinance |
| COMEX copper | $6.587/lb (=$14,522/t) | +5.0% | yfinance |
| WTI | $83.53 | −1.1% | yfinance |

**Arithmetic correction:** 10Y − 3M = 4.67 − 3.84 = **+83bp**, not the +99bp my `macro.py`
first reported. `^IRX` quotes a *discount rate*, not a bond-equivalent yield. Use +83bp.

**Key structural facts (dated):**
- 2026-05-22 — Kevin Warsh sworn in as Fed chair, confirmed 54–45, the narrowest in history,
  installed under explicit political pressure to cut.
- 2026-08-13 — $25bn 30Y auction cleared **5.216%, highest since 2001**; bid-to-cover 2.39 and
  dealer takedown 11.5%, both below 12-month averages.
- 2026-08-19/20 — Treasury **doubled long-end buybacks** to ≥$4bn/operation effective 2026-09-09;
  30Y fell 5.26%→5.18% intraday.
- 2026-08-20 — US federal debt passed **$40 trillion**.
- Q2 2026 — central banks bought **288.9t of gold**, record Q2, **+62% y/y**; 45% intend to add more.
- 3M bill (3.84%) sits **above** effective policy (3.63%) — the front end is not pricing easing.

**Regime read (opinion, from two independent agents that converged on mechanism):**
Debasement / fiscal-dominance reflation. One trade in four assets — gold, HY credit, copper and
long-duration equities are all short the real rate and short the dollar. Stress has relocated out
of equity vol and credit spreads and into the **currency and the term premium**. Both a primary and
a deliberately contrarian regime agent independently put **gold and silver miners top of the
favoured list** — the precious-metals call is robust to which regime label is right.

---

## 2. Commodity extension (10y percentile of spot)

| Commodity | Spot | % of 10y max | 1y percentile | Note |
|---|---|---|---|---|
| COMEX copper | $6.587/lb | **98.2%** | 94th (99th of 5y) | record $6.71 on 2026-08-25 |
| Gold | $4,609.70 | 86.7% | 70th | 10y max $5,318 on **2026-01-29** |
| Silver | $69.43 | 60.3% | 55th | 10y max $115.08 on **2026-01-26** |

**Gold/silver ratio 66.4 = 6th percentile of 10 years** (10y mean 80.6) → silver is already
historically *rich* versus gold. Caps the relative case for silver over gold.

**Jan–Feb 2026 crash mechanism (BIS quarterly review):** gold peaked $5,602, silver $121; silver
fell ~30% *in one day*. Trigger was CME margin hikes (gold 6→8%, silver 11→15%) forcing leveraged
retail/spec liquidation, amplified by leveraged-ETF rebalancing, into a 4-year-high dollar. A
**positioning washout, not a fundamental break** — which is why the miners show a July death cross
*and* a +40% month.

---

## 3. Trend structure — the discriminator

| Ticker | MA cross | Days since | 52w high | 1y trough | vs SMA50 | vs SMA200 |
|---|---|---|---|---|---|---|
| **COPX** | **up** | **291** | **today (0d)** | 251d ago | +17.9% | +21.5% |
| **ARKG** | up | 62 | 2d ago | 251d ago | +19.3% | **+51.9%** |
| **GDXJ** | down | 42 (stale) | 125d ago | 250d ago | +26.1% | +15.3% |
| SILJ | down | 35 (stale) | 125d ago | 252d ago | +22.3% | +12.6% |
| BUG | up | 47 | 10d ago | 96d ago | +12.1% | +38.3% |
| **URNM** | **down** | **42** | **146d ago** | **21d ago** | +14.8% | +0.7% |
| REMX | down | 18 | 75d ago | 242d ago | +1.2% | **−7.7%** |

A +29% month inside a 42-day-old death cross with the trough 21 days back (URNM) is **not** the
same event as a +27% month in a 291-day-old golden cross at a new high (COPX). GDXJ/SILJ death
crosses are stale artifacts of the Feb–Jul drawdown — price is 22–26% *above* the SMA50, so a
golden cross is mechanically imminent.

---

## 4. Valuation — holding-weighted from actual constituents

*(This is the gap the plan-gated vendors could not fill; computed from top-10 holdings.)*

| ETF | Fwd P/E | P/B | EV/EBITDA | Net margin | Earnings growth | Median P/S | % of top-10 wt profitable |
|---|---|---|---|---|---|---|---|
| **GDXJ** | **11.7x** | 3.4 | 15.9 | **29%** | **+110%** | — | — |
| SILJ | 13.7x | 4.3 | 11.9 | 24% | +199% | — | — |
| **COPX** | 19.5x | 4.5 | 13.5 | 16% | +234% | — | — |
| ARKG | **negative** | 4.7 | −36 | **−20%** | n/m | **15.7** | **13.7%** |
| BUG | 58.4x | 23.2 | 352 | 7% | +35% (rev +19%) | 9.4 | 46.4% |
| URNM | negative | 6.4 | −8.2 | 11% | — | — | Cameco alone 53x fwd / 76x EV/EBITDA |

ARKG's *weighted* P/S of 138.7 is distorted by ABSI (958x) and CRSP (417x) — the **median 15.7x is
the honest figure**. Only ~14% of ARKG's top-10 weight is in profitable companies; Eli Lilly (4.7%)
is the sole large profitable anchor. TXG revenue growth is **negative** (−12.7%).

---

## 5. Factor identity (6-month daily-return correlations)

| | gold | copper | USD | 10Y | SPX | beta | Downside capture* |
|---|---|---|---|---|---|---|---|
| COPX | 0.62 | **0.81** | −0.56 | −0.44 | 0.73 | 2.70 | 1.78 |
| GDXJ | **0.77** | 0.66 | −0.57 | −0.47 | 0.60 | 2.50 | **1.55** |
| SILJ | 0.74 | 0.70 | −0.56 | −0.46 | 0.63 | 2.68 | 1.78 |
| ARKG | 0.30 | 0.29 | −0.44 | **−0.49** | 0.58 | 1.91 | 1.62 |
| BUG | **0.04** | 0.12 | **−0.05** | −0.14 | 0.34 | 1.00 | **1.21** |
| URNM | 0.54 | 0.56 | −0.41 | −0.31 | 0.64 | 2.39 | 1.79 |
| URA | 0.52 | 0.59 | −0.45 | −0.38 | 0.72 | 2.63 | **1.99** |

\* average return on the 10 worst SPY days of the past year, ÷ SPY's average on those days.

ARKG is a **rate/risk-appetite bet, not a science bet** (10Y −0.49). BUG is **macro-uncorrelated**.

### Cross-candidate correlation — portfolio construction
```
       GDXJ  SILJ  COPX  ARKG   BUG
GDXJ   1.00  0.97  0.87  0.53  0.10
SILJ   0.97  1.00  0.88  0.55  0.12
COPX   0.87  0.88  1.00  0.50  0.14
ARKG   0.53  0.55  0.50  1.00  0.26
BUG    0.10  0.12  0.14  0.26  1.00
```
**GDXJ and SILJ correlate 0.97 — they are the same trade.** Recommending both is one bet dressed
as two. GDXJ/SILJ/COPX as a book: avg pairwise correlation 0.91, 3% diversification benefit.

---

## 6. Latest session — 2026-08-28 (risk-off stress test)

| Ticker | 08-27 | 08-28 | Change |
|---|---|---|---|
| COPX | 96.45 | **94.42** | −2.1% |
| BUG | 44.14 | **42.95** | −2.7% |
| REMX | 79.25 | 77.42 | −2.3% |
| GDXJ | 134.79 | **128.80** | −4.4% |
| SILJ | 33.16 | 31.71 | −4.4% |
| ARKG | 49.87 | **47.64** | −4.5% |
| URA | 48.37 | 45.57 | −5.8% |
| **URNM** | 61.05 | **56.66** | **−7.2%** |

URNM's 56.66 is now **below its SMA200 (60.60)** and below all three nearest pivot supports
(60.37 / 57.67 / 57.24). It broke down.

---

## 7. Sub-sector fundamentals (dated, sourced)

**Gold miners** — record AISC margin **$3,076/oz in Q1 2026, +134% y/y**; industry AISC below
$2,000/oz; WGC notes costs rose 16% in Q1'26 but prices outpaced. Newmont record Q2 FCF $2.2bn;
Agnico record Q2 FCF $1.33bn; AngloGold Q2 FCF $727m (+36% y/y).

**Copper** — ICSG abandoned its 2025 surplus call, now forecasts a **2026 deficit** (~150kt; JPM
~330kt) — first structural shortage since 2009. Freeport's Grasberg full restart slipped 2027→2028.
Kamoa-Kakula constrained by sulfuric acid. Spot TCs went **negative (~−$70/t)** = extreme
concentrate tightness. **Dated policy catalyst:** Commerce recommended a phased **15% tariff on
refined copper from 2027-01-01**, rising to 30% on 2028-01-01; SocGen reads the COMEX premium as
implying only **~14.6% odds** → not priced. Consensus 2026 average forecast ~$12,075/t sits **below**
COMEX spot ~$14,522/t. Caveat: COMEX-LME spread hit ~$690/t in June on tariff expectation, so the
COMEX print overstates the global price.

**Uranium** — spot U3O8 ~**$85/lb, down from ~$97** early in the year. UEC −50% from highs (−24% in
one week); Cameco −30% from peak; Centrus −65%. Cited cause: weaker sentiment toward commodity
equities and lower financial-investor participation.

**Genomics/biotech** — FDA approved 44+ drugs in 2025; M&A at decade highs (~70 deals, incl.
Pfizer/Metsera); record $32bn of secondaries. **2026-06-17** FDA signalled a more flexible approach
for serious disease (UniQure +78%). Press attributes the move to "M&A and lower rates" — the rate
leg is questionable, since the long end is *rising*.

---

## 8. Data limitations (must be disclosed)

- **ETF-level valuation multiples and fund-flow data were NOT obtainable.** FMP
  `etfAndMutualFunds`, `technicalIndicators`, `chart` and `batch-quote` are plan-gated
  (ACCESS DENIED); Massive `ratios` and `etf-global/fund-flows` return 403; yfinance
  `get_shares_full` returns `None`. The valuation table in §4 is my own construction from
  constituent fundamentals, not a vendor ETF multiple, and covers only the top-10 basket
  (41–61% of each fund).
- **No fund-flow evidence of any kind was obtained.** Any flow claim in the final report is
  qualitative and must be labelled as such.
- FMP `economics` returns only 2 rows per request on this plan, so CPI year-over-year could not
  be computed from primary source; the 3.4%/3.7% figures are web-sourced, not vendor-pulled.
- yfinance daily bars lagged one session behind Massive; §6 closes come from Massive.
