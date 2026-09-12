# Evidence log — sub-sector ETF selection, run 2026-09-07

Analysis date **2026-09-08**. All equity prices are **2026-09-04 closes** — the last completed
US session (2026-09-07 was Labor Day, markets shut). Futures/DXY/VIX rows carry 2026-09-07.
Generated pack: `analysis/runs/2026-09-07/` (facts.csv, fundamentals.csv, constituents.csv, macro.md).

---

## 1. Price verification (fact)

Every quoted close was cross-checked against Massive Market Data daily aggregates. yfinance and
Massive **agreed exactly** on this run — no session lag: URNJ 25.96, URNM 57.07, OIH 427.53,
GDXJ 129.03, SPY 770.19, all 2026-09-04.

## 2. Macro (fact — repo pack + US Treasury + BLS/BEA)

| Item | Level | Date |
|---|---|---|
| Fed funds target | 3.50–3.75% | current |
| CME FedWatch odds of a 25bp **HIKE** 2026-09-15/16 | ~66% (roughly doubled after Warsh's 2026-08-28 Jackson Hole speech) | 2026-08-31 |
| 3M / 2Y / 5Y / 10Y / 30Y Treasury | 3.91 / 4.37 / 4.54 / 4.78 / 5.24 % | 2026-09-04 |
| 2Y minus funds midpoint | **+74.5bp** — front end prices hikes, not cuts | 2026-09-04 |
| Core CPI / headline CPI (July) | **2.5%** / 3.4% y/y — entire gap is energy (+14.7% y/y) | 2026-08-12 |
| Core PCE / headline PCE (July) | **3.3%** / 3.7% y/y | 2026-08-26 |
| Aug payrolls / unemployment / AHE | +162k vs ~53k consensus / 4.1% / +3.1% y/y | 2026-09-04 |
| HY OAS | 265bp; 52-week **low** 260bp on 2026-08-28 | 2026-09-03 |
| Breakeven curve | 5Y 2.37 > 10Y 2.35 > 30Y 2.28 — **inverted = supply shock, not de-anchoring** | 2026-09-04 |
| 30Y TIPS real yield | 3.06% — highest in the series (begins 2010) | 2026-08-17 |
| WTI / DXY / VIX / gold / copper | 91.48 / 98.915 / 15.12 / 4476.6 / 6.682 | 2026-09-07 |

Oil driver: US strikes on Iranian targets **2026-09-01** after a sea-mine attempt and a missile
strike on a US base in Jordan; Hormuz throughput fell to 4.9 mb/d in Q2 2026 from 21.6 mb/d in
Q4 2025. WTI backwardation **steepened** into the strikes — USO (front month) +12.53% vs USL
(12-month ladder) +5.21%, 2026-08-25 → 2026-09-04. The curve prices a near-dated disruption.

## 3. Commodity position in own range (fact — computed locally from futures, 2026-09-07)

| Commodity | Last | 3y %ile | 5y %ile | From own 5y high | Q3-26-to-date avg vs Q2 |
|---|---|---|---|---|---|
| Copper | 6.682 | **99.5** | 99.7 | −0.4% (at the high) | — |
| WTI | 91.48 | 92.5 | 85.2 | −26.0% | **−11.7%** |
| Gold | 4476.6 | 85.7 | 91.4 | −15.8% (futures close basis) | **−5.7%** |
| Silver | 66.75 | 82.9 | 89.8 | −42.0% | **−15.2%** |
| Henry Hub | 2.975 | 50.4 | 42.3 | — | — |
| **Uranium spot** | **89.49 (2026-09-03)** | ~16% below the Feb-2024 peak of $107 | | | **RISING** — $84.25 end-Mar → $86.45 at the Jul-29 equity low → $89.68 Aug avg |
| **Uranium term** | **$97.00/lb (TradeTech, 2026-06-30) = 18-year high**; $96.50 Aug industry avg | | | | rose from $89–90 in Q1 |

**The single most important line in this table:** every commodity underlying a candidate had a
LOWER average realised price in Q3-to-date than in Q2 — except uranium, whose spot and term
prices both rose.

## 4. Correlations (fact — daily returns to 2026-09-04)

1-year: GDXJ–SILJ **0.97**, GDXJ–SIL 0.98, SILJ–SIL 0.99 → precious-metals funds are ONE bet.
GDXJ–COPX 0.80. URNJ–URNM 0.98. **URNM–GDXJ 0.63 · URNM–FCG −0.11 · GDXJ–FCG −0.11.**
3-month: URNM–GDXJ 0.73 · URNM–FCG −0.32 · GDXJ–FCG −0.23.

## 5. Constituent roll-ups (fact — `fundamentals.csv`, top-10 holdings only; coverage stated)

| ETF | cov | fwd P/E wt/med | EV/EBITDA wt/med | rev g wt/med | earn g wt/med | net mgn med | ROE wt | profitable wt |
|---|---|---|---|---|---|---|---|---|
| GDXJ | 42.4% | 11.49 / **9.63** | 15.09 / 13.33 | +65.9 / +43.2% | +117.9 / +80.7% | 26.7% | 22.0% | 100% of covered |
| FCG | 41.8% | 11.59 / **10.75** | **6.46 / 6.04** | +38.3 / +44.0% | +169.6 / +75.5% | 20.5% | 30.4% | 100% of covered |
| COPX | 49.5% | 19.09 / 17.58 | 12.80 / 11.05 | +32.7 / +32.4% | +234 / +71.6% | 17.3% | 18.2% | 89.6% of covered |
| SILJ | 59.6% | 17.06 / 18.10 | 16.19 / 13.52 | +77.4 / +71.0% | +98.1 / +92.9% | 15.7% | 9.4% | 89.3% of covered |
| OIH | 70.6% | 18.28 / 18.94 | 12.24 / 11.07 | **+0.8 / −2.3%** | **−8.3 / +1.7%** | 8.1% | 14.5% | 93.8% of covered |
| URNM | 77.9% | 42.3 / 31.3 | 84.2 / 76.2 | +54.9 / +5.7% | −32.7 / +45.4% | 0.0% | **−8.8%** | **27.9% of top-10 wt** |
| URNJ | 74.0% | 27.2 / 23.1 | 72.4 / 65.5 | +128.9 / +37.7% | +182.8 | −25.0% | −22.2% | **20.6% of top-10 wt** |
| ARKG | 59.3% | 156.5 / 37.0 | 78.7 / 29.7 | +120 / +26.6% | +8.0% | −3.6% | −17.6% | **11.7%**; fwd/trail P/E **4.5** (earnings expected to FALL) |
| MOO | 59.0% | 16.51 / 13.84 | 13.27 / 11.84 | +7.5 / +2.6% | +65.7 / +33.0% | 7.0% | 13.6% | 50.1% |
| REMX | 62.4% | 45.9 / 19.2 | 127 / 19.8 | +162 / **+103%** | +1598 / +387% | 21.7% | 18.2% | 55.6% |

## 6. Adversarial round — what survived, what did not

Three skeptic agents were each instructed to REFUTE one pick and to default to "refuted" when
ambiguous. **All three returned `refuted = true`.** The material findings:

**GDXJ.** Alamos Gold (5.75% of the fund) on **2026-07-29** raised FY26 AISC guidance from
$1,500–1,600 to **$1,775–1,875/oz (+17.7%)** and cut FY26 production from 570–650koz to
**510–560koz (−12.3%)**. Evolution Mining (6.30%, the #2 holding) on **2026-08-18** guided FY27
AISC to $1,795–1,995/oz with 4–5% cost escalation and $1.4–1.6bn of capital. WGC (2026-08-24):
industry AISC +5% q/q and +16% y/y to $1,785/oz — the **28th consecutive** y/y increase — with
royalties now 12% of AISC (up from 6% in Q1-21), which rise automatically with the gold price.
Rolling the record $3,076/oz Q1 margin forward on realised gold gives **~$2,288–2,471/oz for
Q3-to-date, −19.7% to −25.6% from the number the bull case quotes.** And the move is not a gold
move: **1m GDXJ +17.9% vs GLD +4.4% (4.1x); 3m GDXJ +28.3% vs GLD +2.7% (10.5x)** — verified
locally on the repo's own 21/63-bar convention. GDXJ sits 17.4% above its 50-day SMA.

**URNM.** Cameco (18.9% of the fund) guides 2026 average realised uranium price to
**C$91–96/lb ≈ US$66–69/lb** at USDCAD 1.386 — roughly **30% below** the US$96.50 term price the
thesis capitalises — and has >28 Mlb/yr committed for five years, so a contract signed at today's
term price largely cannot reach revenue before ~2029. Cameco Q2 2026 uranium-segment adjusted
EBITDA C$252m vs C$352m (−28% y/y) **in the exact quarter the term price hit its 18-year high**.
Kazatomprom 1H26: realised +16% to $67.88/lb but C1 cost **+37%** to $24.48 and AISC +25% to
$38.45; net profit −9%; revenue guidance CUT, cost guidance RAISED (2026-08-21). Three of the
four cited "supply cuts" changed no volume — Cameco reaffirmed 19.5–21.5 Mlb, Kazatomprom
confirmed volumes; only Boss Energy is a real cut (~0.13 Mlb) and it is asset failure, not
discipline. EIA: 87% of 2025 US deliveries moved at a weighted-average **US$55.91/lb** vs $75.83
spot; US commercial inventories ~**170 Mlb, highest since 2003**, ≥3 years of cover. Contracting
volume in 2026 was only ~37 Mlb against a ~150 Mlb replacement rate — a 14th consecutive
below-replacement year.
*Survived the attack:* the term price genuinely held and rose while equities fell 43.9%
(Cameco's own industry-average series: $95.50 Jun, $95.50 Jul, $96.50 Aug); and US utility
maximum contracted coverage falls from ~98% of requirements in 2026 to **60% by 2030 and 9% by
2033** (Sprott/HANetf, August 2026) — a quantified, dated demand hole. Palisades fuel loading
began 2026-08-31 with power obligated by March 2027; Crane/TMI pulled forward to 2027.

**FCG.** First Trust's own holdings page (as of 2026-09-04) shows the top 10 — COP 4.76,
WES 4.73, HESM 4.36, EOG 4.29, OXY 4.07, PR 4.05, DVN 3.93, FANG 3.89, OVV 3.73, APA 3.67 —
contains **zero gas-weighted producers**; the largest gas pure-play (Expand Energy 3.61%) ranks
11th, and WES+HESM (9.09%) are fee-based midstream. **UNG is −13.9% YTD while FCG is +34.3%** —
the return is oil, not gas (verified locally). EIA's August STEO cut Henry Hub ~50c and forecasts
2027 ($3.31) **below** 2026 ($3.44) in the same document that has LNG exports rising to
18.6 Bcf/d, because dry production grows +4.85 Bcf/d against +1.2 Bcf/d of LNG demand. Antero's
Q2 call (2026-08-07) puts its growth-capex hurdle at "generally $3+ Henry Hub" — the Oct-26
prompt settled $2.96. **FCG has never beaten XLE: 10y +53.5% vs +174.3%; 5y +151.4% vs +218.0%;
YTD +34.3% vs +43.3%** at higher volatility.
*Survived:* LNG feedgas 17.3 Bcf/d in August 2026, +8.4% y/y and +16.4% YTD (AGA, 2026-09-03);
the cash generation (median EV/EBITDA 6.04, median net margin 20.5%) is real; the technical
structure is intact; Energy carries the largest positive Q3 dollar-EPS revision of any sector at
**+13.0%** (FactSet, 2026-09-04); and the diversification is untouched (−0.11 to both other legs).

## 7. Two numbers I corrected against the repo pack

1. **URNM YTD.** `facts.csv` reports −5.6%; measured from the 2025-12-31 close of 54.89 it is
   **+4.0%**. Both are right under different conventions: URNM gapped +10.1% on 2026-01-02
   (54.89 → 60.45) in the January uranium spike, and the pack measures from the first 2026 bar.
   The honest statement is "+4.0% YTD and a large laggard", **not** "negative YTD".
2. **FMP `economics-calendar`** now returns ACCESS DENIED (plan-gated); `treasury-rates` still
   works. `docs/AI_PLAYBOOK.md` §4 lists the whole `economics` tool as working — that has drifted.

## 8. What could not be verified

- **Fund flows.** No primary source is reachable: Massive `etf-global/fund-flows` 403,
  `yfinance.get_shares_full()` returns None, etf.com/etfdb.com/sprott.com return 403 on direct
  fetch. The only figures obtained are blended-provider search snippets with no stated as-of date
  (GDX ~$419m August retail intake; OIH −$347.9m over 3 months; SIL/SILJ ~−$1.59bn combined over
  6 months). Directional only.
- **Vendor ETF multiples.** Every multiple here is my own top-10 constituent roll-up with
  coverage stated; it is not the issuer's published fund P/E.
- **Four screened-out sub-sectors** (genomics/ARKG, agribusiness/MOO, defense, rare earth/REMX)
  were rejected on repo-pack data plus the regime panel's FactSet revision facts. Their dedicated
  web dossiers were killed by session limits and were not re-run.
- Q3 uranium spot average, and any Q3 2026 central-bank gold tonnage, do not exist yet.
