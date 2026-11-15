# CIO Sub-sector ETF Brief: 2026-11-12

> **ไม่ใช่คำแนะนำการลงทุน** รายงานนี้เป็นการศึกษาหลักการวิเคราะห์พอร์ตภายใต้สมมติฐานผู้ลงทุนรับความเสี่ยงสูง
> รายงานไม่ได้กำหนดขนาด position และไม่ได้บอกว่าควรทำอะไรกับพอร์ตที่ถืออยู่

**หลักฐานที่ใช้:**
- evidence pack `analysis/runs/2026-11-12/` (generated 2026-11-12T12:09 UTC, git `b1e60ca`)
  - `git_dirty: true`: โค้ดใหม่ที่ยังไม่ commit (`prior.py`, `signal_test.py`, `chandelier_stop`) **ถูกใช้สร้าง pack นี้** ไฟล์ `prior.csv` และคอลัมน์ `chandelier_stop` มาจากโค้ดชุดนั้น
- ราคาเป็น **ราคาปิด 2026-11-11 (พุธ)** จาก yfinance
  - ตรวจกับข่าวได้ 2 จุด: NVDA $173.73 ([Forbes](https://www.forbes.com/sites/siladityaray/2026/11/12/nvidia-shares-plunge-as-board-reportedly-prepares-to-oust-ceo-jensen-huang/)) และ S&P 500 +1.31% ([Yahoo](https://finance.yahoo.com/markets/stocks/articles/major-us-stock-indexes-fared-211834867.html)) ตรงกับ yfinance
  - **รอบนี้ไม่มี Massive ให้ตรวจ** กองทุกตัวจึงเป็น yfinance แหล่งเดียว
  - *ตรวจภายหลัง (2026-11-13):* ราคาปิด 11-11 ของ IBB $218.14, SKYY $154.30, SMH $506.96, URAA $14.13 ตรงกับ Massive aggregates; PHO และกองอื่นยังไม่ได้ตรวจ
- **ราคายังไม่รวมข่าว Nvidia หลังตลาดปิด 11-11** (ดู §1)

**นิยาม:** *ข้อเท็จจริง* = ตัวเลขที่วัดได้และมีวันที่กำกับ / **[ความเห็น]** = การจัดอันดับ, regime, upside, ความน่าจะเป็น, คำว่าถูกหรือแพง

---

## 0. Ledger: มองย้อนก่อน (ราคาถึง 2026-11-11)

| วัด | ผล |
|---|---|
| Pick ทั้งหมด / ครบ horizon แล้ว | 18 / 0 |
| อันดับเฉลี่ยของ pick ในกลุ่มกองที่แข่งกัน (`universe_pctile`) | 0.31 (0.5 = กองกลาง) |
| Pick ที่ชนะค่ากลางของกลุ่ม | 3 จาก 18 |
| โดน stop / invalidation | 9 จาก 18; หลังโดนแล้วกองลงต่อ 6 จาก 9 เฉลี่ย −3.0% |
| ถึง upside ขั้นต่ำก่อนโดน stop | 0 จาก 9 ที่ตัดสินได้ |
| Pick ที่ prior อยู่ third บน ณ วันเข้า | 12 จาก 18 เฉลี่ยแพ้ค่ากลางของกลุ่ม 3.6 จุด |

**Pick ของ 11-08 (3 วันทำการ):** SKYY +5.4% (pctile 0.73), IBB +2.1% (0.26), PHO +2.8% (0.39) เทียบ SPY +3.3%

**[ความเห็น]**
- Stop ทำงาน: ออกตามระดับช่วยมากกว่าทำร้าย
- ปัญหาอยู่ที่การเลือกตัว ไม่ใช่ตลาด: pick อยู่ครึ่งล่างของกลุ่มตัวเอง
- Momentum ไม่ใช่ทางออก: pick ส่วนใหญ่ momentum สูงอยู่แล้วตอนเข้า และแพ้ในช่วง reversal
- ยังไม่มีความน่าจะเป็นที่บันทึกไว้ให้วัด calibration รายงานนี้เป็นฉบับแรกที่ใส่

---

## 1. ภาพรวมตลาด

**ข้อเท็จจริง** (as-of ต่อแถว; แถวที่ลงวันที่ 11-12 เป็นค่าระหว่างวัน ไม่ใช่ราคาปิด):

| ตัวชี้วัด | ค่า | เปลี่ยนแปลง | as-of | แหล่ง |
|---|---|---|---|---|
| US 10Y | 4.998% | +10bp/1w, −22bp/1m | 2026-11-11 | pack |
| US 5Y | 4.827% | +14bp/1w | 2026-11-11 | pack |
| Fed funds (effective) | 3.88% | | 2026-11-09 | pack (FRED) |
| Real 10Y (10Y − breakeven) | 2.80% | | 2026-11-10/11 | pack |
| VIX | 18.30 | −9.88/1w | 2026-11-12 | pack |
| HY OAS | 334bp | −6bp/1w, +11bp/1m | 2026-11-09 | pack (FRED) |
| DXY | 102.89 | +1.34/1w | 2026-11-12 | pack |
| WTI | $85.92 | −$4.60/1w, −$9.17/1m | 2026-11-12 | pack |
| ทองคำ | $3,949.1 | −$164/1w | 2026-11-12 | pack |
| CPI ต.ค. | +0.4% m/m (คาด +0.3%), core +0.3% | | 2026-11-10 | [CNBC](https://www.cnbc.com/2026/11/10/us-bonds-treasurys-yields.html) |
| โอกาส Fed ขึ้นดอกเบี้ย 9 ธ.ค. | 25bp ราว 85–90%, 50bp ราว 10–15% | | 2026-11-10 | CME FedWatch ผ่าน [Investing.com](https://www.investing.com/news/economy-news/fed-rate-hike-odds-in-december-at-88-after-hot-cpi-cme-fedwatch-5017585) |

**ข่าวในสัปดาห์:**
- **11-09:** หุ้นชิปดีดแรงหลังร่วง 12% ของ 11-05 (รายงานว่า SOX +6.9%; แหล่งรอง: [Yahoo](https://finance.yahoo.com/markets/article/micron-nvidia-amd-lead-chip-stocks-rebound-140538628.html))
- **11-10:** CPI ร้อนกว่าคาด 10Y ขึ้นแตะเหนือ 5% ระหว่างวัน ดัชนีหลักปิดลบ
- **11-10 หลังปิด:** CoreWeave Q3 รายได้ $3.66B (+168%), ยก guide ทั้งปีเป็น $13.0–13.3B, backlog $132.5B (แหล่งรอง ยังไม่ได้ตรวจกับ filing: [Yahoo](https://finance.yahoo.com/markets/stocks/articles/coreweave-inc-crwv-q3-2026-050717887.html))
- **11-11:** S&P 500 +1.31%, Nasdaq +1.60%; ตลาดพันธบัตรปิด (Veterans Day)
- **11-11 หลังปิด:** Nvidia −8.6% เหลือราว $158.78 หลัง WSJ รายงานว่าบอร์ดเตรียมปลด Jensen Huang; บริษัทเปิดการสอบสวนตั้งแต่ 11-08 ข้อกล่าวหายังไม่ได้รับการยืนยัน ([Forbes](https://www.forbes.com/sites/siladityaray/2026/11/12/nvidia-shares-plunge-as-board-reportedly-prepares-to-oust-ceo-jensen-huang/), [CBS](https://www.cbsnews.com/news/nvidia-stock-dives-report-board-prepares-oust-jensen-huang/))
- **Catalyst ที่มีวันที่:** งบ Nvidia 2026-11-17 ([Investing.com](https://www.investing.com/news/company-news/nvidia-schedules-q3-fiscal-2027-earnings-call-for-nov-17-93CH-4980909)); วันตัดสิน FDA ของ Summit 2026-11-14 เป็น catalyst ของกลุ่ม biotech ยังไม่ได้ตรวจว่าอยู่ใน IBB ([Benzinga](https://www.benzinga.com/etfs/sector-etfs/26/11/63049759/hims-eli-lilly-glp-1-deal-meets-summits-fda-gamble-which-biotech-etfs-stand-to-gain)); FOMC 2026-12-09
- **น้ำมัน:** ลงต่อจากความหวังข้อตกลงสหรัฐ–อิหร่าน ([Khaleej Times](https://www.khaleejtimes.com/business/oil-falls-almost-5-as-trump-signals-restraint-on-iran))

**[ความเห็น] Regime: Fed กลับมาขึ้นดอกเบี้ย ขณะที่ความกลัวในตลาดหุ้นคลาย**
- **ดอกเบี้ย:** 10Y ที่ 5.0% และ real yield 2.8% กดสินทรัพย์ duration ยาว
- **ความเสี่ยง:** VIX ลงจาก 28 เหลือ 18 ในหนึ่งสัปดาห์ credit ไม่กว้างขึ้น
- **AI:** ความต้องการยืนยัน (CoreWeave) แต่มีความเสี่ยงเฉพาะตัวที่ Nvidia ก่อนงบ 11-17
- **ได้เปรียบ:** ธุรกิจที่กำไรแล้วและไม่ไวต่อ yield / **เสียเปรียบ:** biotech ขาดทุน, กองที่ไวต่อ yield (IBB, PHO วัดได้จริง ดู §3)

---

## 2. Gate table (ข้อเท็จจริง ณ ปิด 2026-11-11)

**Gate:** (1) ธุรกิจโต: consensus รายได้ปีหน้าแบบ look-through > 0 (2) ไม่ veto: ปิดเหนือ SMA200 และไม่มี death cross ภายใน 10 วัน
**`prior`** = third ของกองบน fact ราคาที่เคยเรียงผลตอบแทนล่วงหน้าได้ (`prior.md`) ไม่ใช่ gate

กองที่ปิดเหนือ SMA200: 26 จาก 74 (35%)

**ผ่านทั้งสอง gate และโตเกิน 7%:**

| กลุ่ม (ρ ในกลุ่ม) | ETF | consensus (median) | look-through เห็นกอง | breadth ขึ้น | เหนือ SMA200 | prior |
|---|---|---|---|---|---|---|
| software / cloud (0.73–0.95) | SKYY | +23.8% (+24.4%) | 34% | 100% | +12.1% | top |
| | IGV | +20.6% (+16.6%) | 60% | 59% | +8.6% | top |
| | FDN | +17.4% (+18.7%) | 61% | 85% | +1.6% | top |
| | CIBR | +16.5% (+15.5%) | 56% | 53% | +14.5% | top |
| | BUG | +13.1% (+15.5%) | 63% | 78% | +27.7% | top |
| | WCLD | +10.7% (+16.1%) | 20% | 91% | +23.0% | top |
| biotech (0.93) | ARKG | +18.6% (+20.8%) | 59% | 38% | +22.0% | top |
| | XBI | +9.2% (+10.6%) | 18% | 71% | +9.6% | top |
| | IBB | +8.3% (+8.9%) | 51% | 66% | +17.0% | top |
| water | PHO | +8.4% (+7.0%) | 59% | 67% | +11.0% | top |
| airlines | JETS | +7.2% (+7.0%) | 64% | 0% | +6.4% | top |

- **ARKG:** กำไรแล้วแค่ 8.6% ของกอง รายได้ย้อนหลัง −60% look-through → พึ่ง terminal value
- **JETS:** ประมาณการ EPS ถูกปรับลงทั้งหมด (median −24% ใน 90 วัน) → ธุรกิจกำลังแย่ลง
- **ผ่านแต่โตต่ำกว่า 7% หรือมองเห็นน้อย:** KRE, IHI, IAI, KBWB, PEJ, MOO, ITB, XRT, IHF, MLPX

**ไม่ผ่าน:**

| ETF | ธุรกิจ | ทำไมไม่ผ่าน | ต้องเห็นอะไร | prior |
|---|---|---|---|---|
| SMH | consensus +45.8% (median +33.4%), breadth 92% (**ดีที่สุดในกลุ่ม**) | ต่ำกว่า SMA200 −3.1% | ปิดเหนือ $523.11 | middle |
| SOXX / SOXQ / XSD / IGPT / QTUM | +15% ถึง +38% | ต่ำกว่า SMA200 −2.3% ถึง −2.8% | ปิดเหนือ SMA200 | middle |
| AIS | +41.2% | ต่ำกว่า SMA200 −8.2% | ปิดเหนือ $62.45 | middle |
| URA / URNM (URAA อิง URA) | URA +10.0%, breadth ขึ้น 30% / ลง 70% | ต่ำกว่า SMA200 −27% | URA ปิดเหนือ $46.20 **และ** breadth > 50% | bottom |
| PAVE / IFRA | +7.6% / +9.9% | ต่ำกว่า SMA200 −1.5% / −1.7%, death cross 16–26 วัน | ปิดเหนือ SMA200 | top |
| DTCR / ROBO / OIH | | death cross 4–10 วัน | — | middle |
| KIE | consensus −0.5% | ธุรกิจไม่โต | — | top |

**[ความเห็น]** เดิมพันอิสระที่ผ่านทั้งสอง gate และโตจริงมี **3 กลุ่ม**: software/cloud, biotech, water เท่ากับสัปดาห์ก่อน

---

## 3. ผลการจัดอันดับ [ความเห็น]

| Rank | ETF Ticker | ETF Name | Upside Potential | Suitable Holding Period | Key Catalyst |
| ---- | ---------- | -------- | ---------------- | ----------------------- | ------------ |
| 1 | SKYY | First Trust Cloud Computing ETF | +12% ถึง +20% (**เข้าเมื่อปิดเหนือ $155.76 เท่านั้น**) | 6–12 เดือน | งบ Nvidia 2026-11-17, FOMC 2026-12-09 |
| 2 | IBB | iShares Biotechnology ETF | +5% ถึง +10% | 6–12 เดือน | Summit FDA 2026-11-14, FOMC 2026-12-09 |
| 3 | PHO | Invesco Water Resources ETF | +4% ถึง +8% | 6–12 เดือน | FOMC 2026-12-09 |

อันดับไม่เปลี่ยนจาก 11-08 เพราะหลักฐานธุรกิจและ gate ไม่เปลี่ยน สิ่งที่เปลี่ยนคือ macro: yield ขึ้นสวนทาง IBB และ PHO

**ความน่าจะเป็น** (เริ่มจาก base rate แล้วปรับ):

| | ชนะ SPY ที่ 6 เดือน | ถึง upside ขั้นต่ำก่อนโดน stop |
|---|---|---|
| Base rate | กอง third บนของ prior ชนะ SPY 51% ของกรณี (กอง-เดือน, 2007–2026); ทุกกอง 46% | ประวัติของกองเอง 71–74% ของวัน (2012–2026 ตลาดขาขึ้น) |
| SKYY | **0.50** | **0.50** |
| IBB | **0.48** | **0.58** |
| PHO | **0.42** | **0.55** |

- ไม่มีตัวไหนเกิน 0.6: หลักฐานไม่พอจะบอกว่าตัวใดน่าจะชนะ SPY มากกว่าแพ้
- ปรับ upside-before-stop ลงจาก base rate เพราะ ledger ได้ 0 จาก 9 และ Fed กำลังขึ้นดอกเบี้ย

**Base rate ของสถานการณ์** (`make base-rates`, ผลตอบแทน 6 เดือนถัดไป เทียบ baseline median +5.4%, บวก 63%):

| Pick | เงื่อนไข | median | p25 / p75 | บวก | เดือนที่มีเหตุการณ์ |
|---|---|---|---|---|---|
| SKYY | เหนือ SMA200 > 5%, ห่าง high > 10%, 1 เดือน < −8% | +11.6% | −5.3% / +26.6% | 66% | 79 |
| IBB | เหนือ SMA200 > 12%, ห่าง high < 3%, 3 เดือน > +5% | +7.5% | −2.8% / +19.5% | 69% | 107 |
| PHO | เหนือ SMA200 > 8%, ห่าง high < 2%, 1 เดือน > +8% | +8.0% | −3.6% / +20.2% | 70% | 102 |

Base rate ดีกว่า baseline เล็กน้อยทั้งสามตัว แต่ช่วง p25–p75 กว้าง เป็นมุมมองจากภายนอก ไม่ใช่การพยากรณ์

**Cluster และ ENB:** สามตัวอยู่คนละ cluster ที่ ρ ≥ 0.80; ENB = 3.00

| ρ 252 วัน | SKYY | IBB | PHO | URAA | AIS | TTXU |
|---|---|---|---|---|---|---|
| SKYY | 1 | 0.25 | 0.24 | 0.35 | 0.38 | 0.51 |
| IBB | 0.25 | 1 | 0.41 | 0.37 | 0.30 | 0.27 |
| PHO | 0.24 | 0.41 | 1 | 0.24 | 0.14 | 0.12 |

**ความเสี่ยงร่วม:** IBB และ PHO ไวต่อ 10Y (t −2.32 / −4.57) และน้ำมัน (t −3.46 / −4.10) ตัวแปรนี้ขยับสวนทางแล้วในสัปดาห์นี้ SKYY ไม่ไวต่อ macro ทั้งสามตัว (|t| < 2)

### Rank 1: First Trust Cloud Computing ETF (SKYY)

**Sub-sector:** cloud infrastructure และ software เป็นกองกว้าง น้ำหนักกระจาย (ตัวใหญ่สุด 5.0%, สามตัวแรก 12.3%) เทียบกับ IGV, FDN, CIBR แล้ว

**Cluster & ENB:** cluster ของตัวเอง; ρ กับ IGV 0.91, CIBR 0.87, FDN 0.84 คือเดิมพันเดียวกัน

**Current Price:** $154.30 (ปิด 2026-11-11, yfinance)

**Evidence prior:** top third (pctile 0.84)

**Probabilities [ความเห็น]:** ชนะ SPY ที่ 6 เดือน 0.50 (base 0.51); ถึง +12% ก่อนหลุด $135.23 0.50 (base 0.71)

**Business Demand & Fundamental Drivers:**
- consensus รายได้ปีหน้า +23.8% look-through (median +24.4%) สูงสุดในกองที่ผ่าน gate
- รายได้ปัจจุบัน +19.7% (median +27.0%); breadth ขึ้น 100%
- กำไรแล้ว 91.5% ของส่วนที่มองเห็น; ROE 26%
- **look-through เห็นแค่ 34% ของกอง** ตัวเลขทั้งหมดนี้บรรยายหนึ่งในสาม
- ตัวขับ: Everpure, IBM, Microsoft, Nutanix, Arista, Amazon

**Thesis:** CoreWeave ยืนยันว่าความต้องการ AI compute ยังเร่ง (backlog $132.5B, 11-10) ผู้ได้ประโยชน์ทางอ้อมคือผู้ให้บริการ cloud และ storage งบ Nvidia 11-17 เป็นตัวทดสอบถัดไป

**Valuation Context:** fwd P/E 23.7 (median 23.4), fwd/trail 0.84; ถูกกว่า CIBR (34.0) ใกล้เคียง IGV (23.5) สร้างจาก 34% ของกอง

**Technical Edge:**
- เหนือ SMA200 ($137.64) +12.1%; golden cross ตั้งแต่ 2026-06-12
- **แต่แนวโน้มระยะสั้นเสีย:** ต่ำกว่า pivot ที่หลุด $155.76 อยู่ 0.9%, ต่ำกว่า `chandelier_stop` $160.42, RSI 43, 1 เดือน −10.0%, RRG weakening
- OBV 21 วัน +0.33 (มีแรงซื้อช่วงดีด)
- **เข้าเมื่อปิดเหนือ $155.76** ถ้าไม่ผ่านคือ watch ต่อ
- stop **$135.23** (low 11-06 $145.21 − 2×ATR) คงเดิม

**Risk Factors:**
- Nvidia: งบ 11-17 และข่าวบอร์ด กระทบ sentiment ทั้งกลุ่ม AI
- FOMC 12-09: ขึ้น 50bp จะกด multiple
- ค่าธรรมเนียม 0.60%; มูลค่าซื้อขาย $48M/วัน
- **Invalidation:** ปิดต่ำกว่า $135.23

**Pre-mortem [ความเห็น]** (หกเดือนต่อมา pick นี้แพ้ เพราะ):
1. งบหรือ guide ของ Nvidia 11-17 ทำให้ตลาดลด AI capex → สัญญาณเตือน: ปิดต่ำกว่า $145.21 แล้ว stop $135.23
2. Fed ขึ้น 50bp วันที่ 12-09 → สัญญาณเตือน: SKYY ไม่กลับเหนือ $155.76 (ไม่เคยเข้า)
3. ส่วนที่มองไม่เห็น 66% ของกองทำงบพลาด → สัญญาณเตือน: `breadth_below 0.50` ใน pack ถัดไป

### Rank 2: iShares Biotechnology ETF (IBB)

**Sub-sector:** biotech ขนาดใหญ่ถ่วงน้ำหนักตามมูลค่า เป็น benchmark กว้าง เทียบกับ XBI (equal-weight, มองเห็น 18%) และ ARKG (กำไรแล้ว 8.6%) แล้ว

**Cluster & ENB:** cluster ของตัวเอง; ρ กับ XBI 0.93

**Current Price:** $218.14 (ปิด 2026-11-11, yfinance)

**Evidence prior:** top third (pctile 0.99 สูงสุดร่วมในกลุ่ม)

**Probabilities [ความเห็น]:** ชนะ SPY ที่ 6 เดือน 0.48 (base 0.51); ถึง +5% ก่อนหลุด $196.04 0.58 (base 0.74)

**Business Demand & Fundamental Drivers:**
- consensus รายได้ปีหน้า +8.3% look-through (median +8.9%); รายได้ปัจจุบัน +15.6%
- breadth ขึ้น 66% / ลง 34%
- กำไรแล้ว 59.7% ของส่วนที่มองเห็น (look-through เห็น 51% ของกอง)
- ตัวขับ: Gilead, Amgen, Vertex, Regeneron, Moderna รวม 36.8%

**Thesis:** ธุรกิจโตปานกลางแต่กำไรจริง ราคาถูกเมื่อเทียบกำไรล่วงหน้า และ ρ ต่ำกับธีม AI catalyst: Summit FDA 11-14

**Valuation Context:** fwd P/E 19.2 (median 18.7), fwd/trail 0.66 (ตลาดคาดกำไรโต) ครอบคลุม 60% ของส่วนที่มองเห็น

**Technical Edge:**
- เหนือ SMA200 ($186.39) +17.0%; golden cross ตั้งแต่ 2025-08-25; ห่าง high −1.4%
- RSI 57; OBV 21 วัน +0.20; RRG lagging เทียบ XLV
- **ราคาอยู่เหนือโซนเข้า $206–212 อยู่ 2.9%** (pivot $208.68 / $206.00, SMA50 $208.98, chandelier $206.76)
- stop **$196.04** คงเดิม

**Risk Factors:**
- **Yield:** t −2.32 ต่อ 10Y; 10Y ที่ 4.998% ห่างเส้น invalidation 5.10% แค่ 10bp
- นโยบายราคายาหลังเลือกตั้ง
- **Invalidation:** ปิดต่ำกว่า $196.04 หรือ 10Y ปิดเหนือ 5.10%

**Pre-mortem [ความเห็น]:**
1. 10Y ปิดเหนือ 5.10% หลัง FOMC 12-09 → สัญญาณเตือน: เส้น invalidation macro
2. ข่าวนโยบายราคายา หรือ Summit FDA 11-14 ออกลบ → สัญญาณเตือน: ปิดต่ำกว่า pivot $206.00 แล้ว stop $196.04
3. ห้าตัวใหญ่ (36.8%) guide ลง → สัญญาณเตือน: `breadth_below 0.50`
- **ความเสี่ยงที่ไม่มีสัญญาณเตือน:** ข่าวการเมืองเรื่องราคายา

### Rank 3: Invesco Water Resources ETF (PHO)

**Sub-sector:** อุปกรณ์และบริการด้านน้ำ เป็น niche แคบ (สามตัวแรก 23.9%) ยังไม่ได้เทียบกับ FIW และ CGW (อยู่นอก watchlist)

**Cluster & ENB:** cluster ของตัวเอง; กองใกล้สุด XHB ρ 0.78

**Current Price:** $77.12 (ปิด 2026-11-11, yfinance)

**Evidence prior:** top third (pctile 0.75) แต่ `ret_12_1_over_vol` อยู่ pctile 0.25: momentum 12 เดือนติดลบ อันดับมาจากการยืนเหนือ SMA200 และใกล้ high

**Probabilities [ความเห็น]:** ชนะ SPY ที่ 6 เดือน 0.42 (base 0.51); ถึง +4% ก่อนหลุด $71.67 0.55 (base 0.74)

**Business Demand & Fundamental Drivers:**
- consensus รายได้ปีหน้า +8.4% look-through (median +7.0%); รายได้ปัจจุบัน +10.7%
- กำไร look-through −0.8% (median −2.4%): **รายได้โต กำไรไม่โต**
- กำไรแล้ว 92.9% ของส่วนที่มองเห็น (look-through เห็น 59% ของกอง); breadth ขึ้น 67%
- ตัวขับ: Ecolab, Ferguson, Roper, Waters, IDEXX

**Thesis:** ความต้องการโครงสร้างพื้นฐานน้ำโตช้าแต่สม่ำเสมอ ρ ต่ำกับทุกอย่างที่ถืออยู่ เป็นตัวกระจายความเสี่ยงมากกว่าตัวโต

**Valuation Context:** fwd P/E 22.8 (median 23.5), fwd/trail 0.76 ไม่ถูกสำหรับการโต 8%

**Technical Edge:**
- เหนือ SMA200 ($69.49) +11.0%; golden cross ตั้งแต่ 2026-08-25; ห่าง high −0.5%
- CMF20 +0.37 และ OBV 21 วัน +0.29 (แรงซื้อชัด); RRG leading; **RSI 70 ตึง**
- โซนเข้า $74.2–75.5 (pivot $74.15, chandelier $74.51)
- stop **$71.67** (pivot $74.15 − 2×ATR $1.24) ยกขึ้นจาก $69.16

**Risk Factors:**
- **Yield:** t −4.57 ไวที่สุดในสามตัว
- มูลค่าซื้อขาย $5.7M/วัน ราคาอาจ gap ผ่าน stop; ค่าธรรมเนียม 0.59%
- **Invalidation:** ปิดต่ำกว่า $71.67 หรือ 10Y ปิดเหนือ 5.10%

**Pre-mortem [ความเห็น]:**
1. 10Y ขึ้นต่อหลัง FOMC 12-09 → สัญญาณเตือน: 10Y > 5.10%, stop $71.67
2. กำไรยังไม่ตามรายได้ ตลาดไม่จ่าย P/E 23 → สัญญาณเตือน: `breadth_below 0.50`
3. สภาพคล่องต่ำทำให้ออกไม่ได้ที่ระดับ stop → **ไม่มีสัญญาณเตือน**

---

## 4. กองที่คุณถือและแผนที่เลือกไว้ (ข้อเท็จจริง)

`config/holdings.yaml` ลงวันที่ 2026-10-02 (เก่า 40 วัน ไม่มี `cash_usd`) ตัวเลขน้ำหนักด้านล่างอิงไฟล์นั้น

| กอง | ปิด 11-11 | เทียบ SMA200 | prior | `chandelier_stop` |
|---|---|---|---|---|
| URAA (อิง URA) | $14.13 | −53.3% (URA −27.2%) | bottom (ผ่าน URA) | $13.50 |
| TTXU | $29.91 | +8.7% | ไม่จัดอันดับ (2x) | $31.83 |
| AIS | $57.35 | −8.2% | middle | $60.85 |

- **URAA:** variance drag 25.9% ต่อปีที่ความผันผวนปัจจุบัน
- **`make watch`:** ยังไม่มีเงื่อนไขใดเกิด SKYY ห่างจุดเข้า −0.9%, SMH ห่าง SMA200 −3.1%, IBB เหนือโซน +2.9%
- **`make review` (กฎใน `target.yaml`):**
  - IBB และ SKYY ที่น้ำหนักเป้าเต็ม: เสีย 7.87 จุดของบัญชีถ้า `exit_if` โดนทั้งคู่
  - **TTXU และ AIS (12.7%) ไม่มี `exit_if`**; เป้า SMH 30% ก็ยังไม่มี
- **ชุด 3 pick น้ำหนักเท่ากัน** (replay 252 วัน): vol 17.7%, max drawdown −12.0%, แย่สุด 21 วัน −7.7%

---

## 5. Limitations

- **ราคา:** yfinance แหล่งเดียว ตรวจได้แค่ NVDA และ S&P 500 กับข่าว
- **ข่าวหลังปิด 11-11:** Nvidia −8.6% ยังไม่อยู่ในราคา SMH (NVDA 20.2%), AIS, TTXU จะเปิดต่างจากตัวเลขในรายงาน
- **ค่าระหว่างวัน:** VIX, DXY, WTI, ทองคำใน pack ลงวันที่ 11-12 ไม่ใช่ราคาปิด
- **10Y:** pack ลงวันที่ 11-11 ทั้งที่ตลาดพันธบัตรปิด ให้ถือเป็นค่า ณ 11-10
- **Coverage:** SKYY มองเห็น 34%, XBI 18%, WCLD 20%
- **Fund flows:** หาไม่ได้
- **CoreWeave และ FedWatch:** แหล่งรอง ตัวเลข FedWatch ต่างกันตามแหล่ง
- **Prior:** signal 3 ตัวเลือกหลังเห็นผลทดสอบ (in-sample); ช่วงสิบสัปดาห์ที่ผ่านมา prior ไม่ช่วย
- **ความน่าจะเป็น:** เป็นความเห็น base rate first-passage มาจากช่วงตลาดขาขึ้นและหน้าต่างซ้อนกัน
- **PHO:** ไม่ได้เทียบกับ FIW / CGW

## 6. Strongest asymmetric opportunity [ความเห็น]

**IBB เมื่อราคาอยู่ในโซน $206–212 ไม่ใช่ที่ $218**
- จากกลางโซน $209: ลงถึง stop −6.2% เทียบ upside ถึง $229–240 (+9.6% ถึง +14.8%)
- จาก $218.14 วันนี้: −10.1% เทียบ +5% ถึง +10% ไม่ asymmetric
- สิ่งที่คุ้มกันขาลง: ธุรกิจกำไรแล้ว, P/E ล่วงหน้า 19, ρ ต่ำกับ AI
- สิ่งที่ทำลายได้: 10Y เหนือ 5.10%

**SMH ยังเป็นตัวที่ธุรกิจดีที่สุดแต่ถูก veto** ห่าง SMA200 แค่ 3.1% ก่อนข่าว Nvidia ต้องรอดูราคาปิดหลังข่าวและงบ 11-17
