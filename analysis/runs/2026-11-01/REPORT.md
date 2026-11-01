# CIO Sub-sector ETF Brief: 2026-11-01

> **ไม่ใช่คำแนะนำการลงทุน** รายงานนี้เป็นงานวิจัยทั่วไป ผู้เขียน (Claude) ไม่ใช่ที่ปรึกษาการลงทุนที่ได้รับใบอนุญาต
> รายงานไม่ได้กำหนดขนาด position และไม่ได้บอกว่าควรทำอะไรกับพอร์ตที่ถืออยู่ ตัวเลข correlation กับ holdings เป็นข้อเท็จจริงเท่านั้น การตัดสินใจและความเสี่ยงเป็นของผู้อ่าน

**หลักฐานที่ใช้:**
- evidence pack `analysis/runs/2026-11-01/` (generated 2026-11-01T02:29 UTC, git `ab7555b`, `git_dirty: false`, `facts_method` v3, `rollup_method` v2-harmonic)
- adhoc pack `analysis/runs/adhoc/2026-11-01_DRAM-PSI-CLOU+3_dc7fe4e6/` (DRAM, PSI, CLOU, BBH, XLK, QQQ ซึ่งอยู่นอก watchlist)
- `make outcomes` (ledger ของ pick เก่า) และ `make holdings` (พอร์ตจริงชุดปัจจุบัน)

**ข้อจำกัดเรื่องราคา:**
- ราคา ETF ทั้งหมดเป็น **ราคาปิด 2026-10-30 (ศุกร์)** วันนี้เป็นวันอาทิตย์
- ยังไม่ได้ cross-check กับแหล่งที่สอง session นี้ไม่มี MCP ของ Massive และ FMP ราคาจึงมาจาก yfinance แหล่งเดียว

**นิยาม:** *ข้อเท็จจริง* = ตัวเลขที่วัดได้และมีวันที่กำกับ / **[ความเห็น]** = การเรียก regime, การจัดอันดับ, upside, คำว่าถูกหรือแพง

---

## 0. Pick ที่ผ่านมาทำได้อย่างไร (ledger, ปิด 2026-10-30)

ข้อเท็จจริงจาก `data/outcomes.md`:

| รายงาน | Pick | ผลจริง | vs SPY | stop/invalidation ที่เขียนไว้ |
|---|---|---|---|---|
| 08-29 | GDXJ / COPX / ARKG | −26.3% / −23.8% / +7.9% | −24.7 / −22.3 / +9.4pp | GDXJ หลุด 10-01, COPX หลุด 09-15 |
| 09-07 | URNM / GDXJ / FCG | −25.8% / −26.4% / +4.7% | −24.1 / −24.8 / +6.3pp | URNM หลุด 09-18 (weekly), GDXJ หลุด 09-28 |
| 10-05 | SMH / FDN / IGV | −17.1% / −8.7% / −3.8% | −15.3 / −6.9 / −2.0pp | SMH stop 535 หลุด 10-22, FDN stop 275 หลุด 10-30 |
| 10-19 | SMH / IGV / FDN | −3.2% / −0.0% / −6.2% | −2.2 / +0.9 / −5.2pp | ยังไม่มีตัวไหนหลุด |

- **6 ใน 12 pick** หลุดระดับ stop/invalidation ที่รายงานเขียนไว้เอง
- **ยังไม่มีตัวไหนถือครบระยะที่ระบุ** (`horizon_elapsed` เป็น False ทุกแถว)
- กลุ่มที่รายงาน 10-19 พิจารณาแล้วไม่เลือกทำได้ดีกว่า (BUG +11.3%, WCLD +5.9%, CIBR +2.2%) แต่วัดได้แค่ 10 วันทำการ

**[ความเห็น] สิ่งที่ ledger บอก:**
- GDXJ (ทั้งสองครั้ง) ขาดทุนตามทองคำที่ลง −$303 ใน 1 เดือนจนถึงจุดต่ำสุดในรอบปี
- สาเหตุที่ COPX (−23.8%) และ URNM (−25.8%) ขาดทุนยังไม่ชัด
  - ทองแดงแทบไม่เปลี่ยน (HG=F $6.458/lb, −$0.023 ใน 1 เดือน หรือราว −0.4%, pack 11-01) จึงอธิบาย COPX ไม่ได้
  - URNM อยู่ต่ำกว่า SMA200 (−5.9%) อยู่แล้วตอนที่เลือก
- กฎ trend ง่ายๆ ที่ทดสอบไว้ไม่ได้แยกตัวแพ้ออกจากตัวชนะ (§2.1 ใน `docs/RESEARCH_2026-10-31.md`)
- stop ที่วางแคบถูกแตะในช่วง risk-off
- IGV และ FDN จากรายงาน 10-19 ไม่ติดสามอันดับรอบนี้ แต่ใน ledger ยังเป็น pick ที่เปิดอยู่ภายใต้ stop เดิม ($93.96 และ $254.33)
- ข้อมูลไม่กี่สัปดาห์ไม่พอจะเปลี่ยนวิธีวิเคราะห์ รอบนี้จึงคงวิธีเดิม แต่ระบุจุด veto และ stop ให้ชัดใน `picks.json`
- **รายงานนี้เลือก SMH เป็นอันดับ 1 เป็นครั้งที่สามติดกัน** (10-05 โดน stop ไปแล้ว ส่วน 10-19 ยังเปิดอยู่ที่ −3.2%) เหตุผลและความเปราะบางอยู่ใน Rank 1

---

## 1. ภาพรวมตลาด

**ข้อเท็จจริง (แต่ละตัวเลขมีวันที่ของตัวเอง):**

| ตัวชี้วัด | ค่า | เปลี่ยนแปลง | as-of | แหล่ง |
|---|---|---|---|---|
| Fed funds (DFF) | 3.88% (เป้า 3.75–4.00%) | +25bp/3m | 2026-10-29 | pack (FRED) |
| FOMC 2026-10-28 | คงดอกเบี้ย มติ 10–2 (Cook และ Hammack ต้องการขึ้น 25bp) | | 2026-10-28 | [vistapglobal.com](https://vistapglobal.com/weekly-market-summary-october-30-2026-ai-stocks-retreat-as-strong-gdp-and-sticky-inflation-complicate-the-outlook-amzn-azn-googl-ko-intc-regn-sndk-wmt/), [Admiral Markets](https://admiralmarkets.com/analytics/traders-blog/fomc-october-2026-fed-holds-rates) |
| GDP Q3 (advance) | +3.4% annualized (Q2 +2.2%) | | ประกาศปลาย ต.ค. | vistapglobal.com (**ยังไม่ได้ตรวจกับ BEA**) |
| PCE ก.ย. | headline 3.6% y/y, core 3.1% y/y | | ประกาศปลาย ต.ค. | vistapglobal.com (**ยังไม่ได้ตรวจกับ BEA**) |
| US 10Y | 4.929% | −5.9bp/1w, −30.8bp/1m, +24bp/3m | 2026-10-30 | pack |
| 5Y / 30Y / 13w | 4.721% / 5.309% / 3.973% | 10Y−13w = +95.6bp | 2026-10-30 | pack |
| Real 10Y | 2.59% | | 2026-10-30 | pack |
| Breakeven 5Y vs 10Y | 2.46% vs 2.34% (inverted −12bp) | | 2026-10-30 | pack (FRED) |
| DXY | 101.88 | −0.22/1m | 2026-10-30 | pack |
| VIX | 19.42 | +3.03/1m | 2026-10-30 | pack |
| HY OAS | 326bp | −12bp/1w, +16bp/1m | 2026-10-29 | pack (FRED) |
| St. Louis Fed Stress | −0.58 (ยังต่ำ) | | 2026-10-23 | pack (FRED) |
| WTI | $104.12 | +$11.25/1m | 2026-10-30 | pack; ข่าวการโจมตีเรือที่ Hormuz ([Kitco](https://www.kitco.com/news/article/2026-10-30/gold-drops-below-4000-silver-tumbles-hormuz-attack-lifts-oil-prices-kitco)) |
| ทองคำ | $3,898.9 | −$303.4/1m (ต่ำสุดในรอบ 1 ปีตามรายงานข่าว) | 2026-10-30 | pack, Kitco |
| S&P 500 | 7,580.07 (−1.82% ในวันที่ 10-30, ต่ำกว่าสถิติ 7,818.93 ของ 10-06 อยู่ 3.05%) | ลง 3 สัปดาห์ติด | 2026-10-30 | [Portfolio Terminal](https://portfolio-terminal.com/markets/stock-market-close), vistapglobal.com |

**สัปดาห์ที่จบ 2026-10-30:**
- **Intel** guide Q4 EPS $0.25 (คาด $0.43) และรายได้ $15–16B (คาด $17.1B) หุ้นลง ~28.6% ในวันที่ 10-30 วันเดียวกัน SOX −7.4% ([Seeking Alpha ผ่าน TradingView](https://tradingview.com/news/seekingalpha:40ab0f5e1094b:0-alphabet-s-record-plunge-intel-s-30-collapse-tech-s-brutal-week-of-reckoning), [BigGo](https://finance.biggo.com/news/87a81256-cced-44d9-9f09-be8c2a07a982); ตัวเลขรายวันมาจากแหล่งเดียว)
- **Alphabet** Q3 รายได้ $127.6B (+25%), Google Cloud โตกว่าเท่าตัว, capex $51.4B (+114%) และ free cash flow ติดลบ หุ้นลง 12.64% ในวันที่ 10-29 ([vistapglobal.com](https://vistapglobal.com/weekly-market-summary-october-30-2026-ai-stocks-retreat-as-strong-gdp-and-sticky-inflation-complicate-the-outlook-amzn-azn-googl-ko-intc-regn-sndk-wmt/), [BigGo](https://finance.biggo.com/news/32a3f9be-3427-4979-89ee-eaac8d6d7784))
- **Microsoft** FQ1 Azure +48% (cc), capex $45.2B, guide capex ไตรมาส ธ.ค. เกิน $50B และ Azure 49–50% ([DataStudios](https://www.datastudios.org/post/microsoft-q1-fy27-results-azure-48-percent-33-2-billion-capex-45-2-billion), [Stocktitan](https://www.stocktitan.net/articles/microsoft-q1-fiscal-2027-earnings-azure-growth-ai-spending))
- **Amazon** Q3 EPS $1.89 (คาด $1.96), คง capex ทั้งปี $220B, FCF 12 เดือน ~−$42.4B (vistapglobal.com)
- **Meta** แคบช่วง capex 2026 เป็น $135–145B (ยกขอบล่าง) และ FCF ไตรมาส −$2.1B ([LetsDataScience](https://letsdatascience.com/news/meta-narrows-2026-capital-spending-range-to-135-billion-145-46f12e07), [FourWeekMBA](https://fourweekmba.com/ai-metas-q3-explained-capex-outran-its-cash-by-2-1-billion/); วันประกาศในแหล่งข่าวไม่ตรงกัน)
- **Fed:** Musalem และ Barkin พูดว่าอาจต้องขึ้นดอกเบี้ยอีก (10-30) แหล่งรองระบุว่าตลาดให้น้ำหนักการขึ้นดอกเบี้ยเดือน ธ.ค. (**ยังไม่ได้ตรวจกับ CME FedWatch**)

**[ความเห็น] Regime คือ "late-cycle overheating ที่มี energy supply shock ซ้อน"**
- **เศรษฐกิจโตแรง:** GDP 3.4% และ final sales to private domestic purchasers +4.9%
- **เงินเฟ้อเร่งกลับ:** PCE 3.6% y/y และ breakeven ระยะสั้นสูงกว่าระยะยาว ซึ่งเป็นภาพของ oil shock
- **Fed:** คงดอกเบี้ยแต่มีเสียงขึ้น 2 เสียง
- **yield ระยะยาว:** ลดลงในเดือนนี้ (−31bp) จากแรงหนีความเสี่ยง
- **credit:** ยังสงบ

**[ความเห็น] ผลต่อกลุ่มต่างๆ** (อ่าน beta v3 ใน pack และดู t-stat ก่อนเสมอ):
- **ได้เปรียบ:**
  - ธุรกิจที่ earnings โตจนมองเห็นได้และไม่พึ่งดอกเบี้ยต่ำ
  - ฝั่ง "ผู้รับ" capex AI: semis และ cloud infrastructure ที่ order book ยังไม่ถูกตัด
- **เสียเปรียบ:**
  - เหมืองทองคำ: ทองลง 30% จากสถิติเดือน ม.ค. (Kitco) ขณะที่ real yield 2.6% และ revision breadth ของ GDXJ เหลือ 4.7%
  - กลุ่มที่ใช้น้ำมันเป็นต้นทุน
  - กลุ่มที่ไวต่อดอกเบี้ย ถ้า CPI วันที่ 11-10 ร้อน
- **ฝั่ง "ผู้จ่าย" capex** (Alphabet, Amazon, Meta) ถูกลงโทษเรื่อง FCF ติดลบ
- **ราคาไม่ตรงกับธุรกิจ:** ตลาดลงโทษผู้รับและผู้จ่ายพร้อมกันในสัปดาห์นี้ แต่ตัวเลข capex ที่ประกาศจริงไม่ได้ลดลง

**[ความเห็น] ทำไมเงินอาจกำลังไหลเข้าเงียบๆ:** ยังไม่มีหลักฐานตรง เพราะหาข้อมูล fund flow ของเดือนตุลาคมไม่ได้ (§7) สิ่งที่วัดได้คือ:
- **semis:** ราคาลง 15% ใน 1 เดือน แต่ consensus EPS ปีหน้าของ NVDA ขึ้น 24% ใน 90 วัน
- **SKYY:** OBV 10 วัน +0.41 และ CMF20 +0.25 ในเดือนที่ Nasdaq ลง
- **IBB:** CMF20 +0.11 และราคาปิดที่จุดสูงสุด 252 วัน

---

## 2. ผลการจัดอันดับ [ความเห็น]

| Rank | ETF Ticker | ETF Name | Upside Potential | Suitable Holding Period | Key Catalyst |
| ---- | ---------- | -------- | ---------------- | ----------------------- | ------------ |
| 1 | SMH | VanEck Semiconductor ETF | +10% ถึง +28% ใน 6–12 เดือน (ใช้ได้เฉพาะเมื่อปิดเหนือ SMA200) | 6–12 เดือน | AMD Q3 2026-11-03, NVDA Q3 FY27 2026-11-17 (ตามประกาศบริษัท ควรตรวจซ้ำ) |
| 2 | SKYY | First Trust Cloud Computing ETF | +10% ถึง +22% ใน 6–12 เดือน | 3–12 เดือน | Arista Q3 2026-11-03, CoreWeave Q3 2026-11-10 |
| 3 | IBB | iShares Biotechnology ETF | +6% ถึง +14% ใน 6–12 เดือน | 6–12 เดือน | Vertex Q3 2026-11-02, CPI 2026-11-10 (ความไวต่อ yield) |

**วิธีคิด upside [ความเห็น]:**
- ขอบล่าง: ระยะถึงแนวต้านแรกจาก swing pivot หรือ SMA50
- ขอบบน: ระยะถึงจุดสูงสุดของกรอบ 120 วัน
- IBB อยู่ที่จุดสูงสุดและไม่มีแนวต้านจาก pivot จึงอิง consensus รายได้ปีหน้า (+8.5% lookthru ถึง +10.6% median) เป็นหลัก
- ตรวจกับ consensus รายได้ปีหน้าแล้ว ตัวเลขนี้ไม่ใช่ราคาเป้าหมายของ analyst

**กฎ stop เดียวกันทั้งสามตัว:** stop = pivot ล่างที่ใช้ − 2 × ATR14

**Correlation ของ daily returns** (252 วันถึง 2026-10-30, `correlation_1y.csv`):

| คู่ | ρ |
|---|---|
| SMH–SKYY | 0.36 |
| SMH–IBB | 0.25 |
| SKYY–IBB | 0.21 |
| (เทียบ) SMH–SOXQ / SOXX | 0.99 / 0.99 |
| (เทียบ) SMH–AIS / IGPT | 0.95 / 0.94 |
| (เทียบ) SKYY–IGV / WCLD / CIBR | 0.91 / 0.88 / 0.86 |
| (เทียบ) IBB–XBI | 0.92 |

ไม่มีคู่ไหนในสามตัวที่เลือกเกิน 0.4 **[ความเห็น]** จึงนับเป็นสามเดิมพันจริง

**Correlation กับพอร์ตที่ถืออยู่** (ข้อเท็จจริง ไม่ใช่คำแนะนำ; holdings ตาม `config/holdings.yaml` 2026-10-02):

| | URAA | AIS | TTXU |
|---|---|---|---|
| SMH | 0.65 | **0.95** | 0.80 |
| SKYY | 0.34 | 0.34 | 0.47 |
| IBB | 0.34 | 0.25 | 0.22 |

- `make holdings`: URAA สร้าง 94.5% ของความเสี่ยงพอร์ตปัจจุบัน
- AIS ที่ถืออยู่มี ρ 0.95 กับ SMH ถ้าถือทั้งคู่ก็คือเดิมพันเดียวกัน

**ความเสี่ยง macro ร่วมกัน (ข้อเท็จจริง):**
- SMH และ IBB มี beta ต่อ WTI ติดลบอย่างมีนัยสำคัญ (t −3.63 และ −3.49)
- IBB ไวต่อ 10Y (beta −0.065, t −2.73)
- SKYY ไม่มี beta ตัวไหนที่ |t| เกิน 2
- **[ความเห็น]** ถ้าน้ำมันอยู่เหนือ $100 ต่อไปพร้อมกับ CPI 11-10 ที่ร้อนและ Fed ขึ้นดอกเบี้ยวันที่ 12-09 SMH กับ IBB จะโดนพร้อมกัน

**ที่มาของตัวเลือก:**
- SMH, SKYY, IBB อยู่ใน watchlist 74 กองทุน
- ตัวที่อยู่นอก watchlist และดึงผ่าน pipeline ด้วยมาตรฐานเดียวกันคือ DRAM, PSI, CLOU, BBH, XLK, QQQ ไม่มีตัวไหนติดอันดับ เหตุผลอยู่ใน §6

---

## Rank 1: VanEck Semiconductor ETF (SMH)

**Sub-sector:** semiconductors ที่เน้นผู้นำ AI compute, foundry และ equipment แบบ cap-weighted ถือเป็น **industry benchmark ที่กว้าง**
- holdings หลัก: NVDA 19.3%, TSM 9.3%, AMD 5.5%, AVGO 5.3%, MU 4.9%, AMAT 4.7%, INTC 4.7%, KLAC 4.6%, TXN 4.6%, ASML 4.5%

ตัวที่เทียบแล้วไม่เลือก:
- **SOXQ:** ค่าธรรมเนียมถูกกว่า (0.19%) แต่ราคาต่ำกว่า SMA200 −0.7%, revision breadth 76.8% (SMH 85.3%) และถือ MU 8.1% กับ INTC 4.9%
- **SOXX:** ต่ำกว่า SMA200 −0.9%, breadth 73.3%, RRG "lagging" และเพิ่ม AMD กับ INTC เข้าดัชนีเมื่อ 10-27 ([Yahoo](https://finance.yahoo.com/markets/stocks/articles/ishares-phlx-sox-semiconductor-soxx-110420918.html))
- **XSD:** equal-weight, consensus +54% แต่ profitable share ของส่วนที่ครอบคลุมราว 70% และ fwd P/E median 26.8
- **PSI** (นอก watchlist): breadth 87% แต่ต่ำกว่า SMA200 −9.2% และ 1 เดือน −23.9%
- **AIS / IGPT:** ρ 0.95 / 0.94 คือเดิมพันเดียวกันแต่เอียงไป memory
- **DRAM** (นอก watchlist): ดู §6

**Current Price:** $522.49 (ปิด 2026-10-30, yfinance, **ยังไม่ได้ cross-check**)
- ค่าธรรมเนียม 0.35%/ปี, AUM ~$74.9B (yfinance), มูลค่าซื้อขายเฉลี่ย 20 วัน ~$5.2B/วัน

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, pack 2026-11-01, ครอบคลุม 67.4% ของน้ำหนัก)
- **รายได้ (lookthru):** +66.5% y/y (cov 79.5%, median +50.5%)
- **กำไร (lookthru):** +134.7%
- **Consensus รายได้ปีหน้า:** +39.2% lookthru (median +32.1%); ปีปัจจุบัน +58.9%
- **EPS revision breadth 90 วัน:** ขึ้น 85.3% / ลง 14.7% ของน้ำหนักที่มี coverage, median revision +9.8%; ใน 30 วัน ขึ้น 82 ครั้ง / ลง 29 ครั้ง
- **Profitable share:** 93.1%; ROE lookthru 32.8%; median net margin 35.2%
- **EPS ปีหน้ารายตัว (เทียบ 90 วันก่อน):**
  - NVDA 12.82 → 15.92 (+24%)
  - MU 162.9 → 207.8 (+28%)
  - AMD 13.87 → 15.91 (+15%)
  - TSM 21.28 → 23.39 (+10%)
  - ASML 51.1 → 55.9 (+9%)
  - INTC ตัวเดียวที่ถูกตัด: 2.10 (pack 10-31) → 1.99 (pack 11-01) หลัง guide
- breadth ที่ลดจาก 92.2% (pack 10-31) เป็น 85.3% มาจาก INTC ตัวเดียว: น้ำหนัก 4.7% ÷ ส่วนที่ครอบคลุม 67.4% ≈ 7pp

**Thesis [ความเห็น]:**
- ราคาลงจากสองเรื่อง:
  1. Intel ซึ่งเป็นปัญหาเฉพาะบริษัท (PC และ guide) และมีน้ำหนักใน SMH แค่ 4.7%
  2. ความกังวลเรื่อง FCF ของผู้จ่าย capex (Alphabet −12.6%)
- **ตัวเลข capex ที่ประกาศจริงชี้ไปทางตรงข้าม** ทั้งหมดคือรายได้ของผู้ถือใน SMH:
  - MSFT guide ไตรมาส ธ.ค. เกิน $50B
  - Alphabet Q3 +114%
  - Amazon คง $220B
  - Meta ยกขอบล่าง
- นี่คือการ de-rate ขณะที่ estimate ยังขึ้น
- **Catalyst ที่มีวันที่:**
  - AMD Q3 2026-11-03 หลังตลาดปิด ([AMD IR](https://ir.amd.com/news-events/press-releases/detail/1300/amd-to-report-fiscal-third-quarter-2026-financial-results))
  - NVDA Q3 FY27 2026-11-17 เวลา 17:00 ET ([ประกาศของ NVIDIA](https://nvidianews.nvidia.com/_gallery/download_pdf/6ae2629e3d6332e4d401652e/) ไม่มีวันที่ออกเอกสาร **ควรตรวจกับ investor.nvidia.com**)

**Valuation Context [ความเห็น: ถูกเมื่อเทียบกับการโต]:**
- **ข้อเท็จจริง:**
  - fwd P/E 14.6 (harmonic wt) / 21.7 (median)
  - trailing 28.9 / 38.5
  - fwd/trail 0.49 คือตลาดคาดกำไรโตราวเท่าตัว
  - EV/EBITDA 23.2 / 28.2
- **เทียบ peer:** XLK fwd P/E 16.4 / 20.6 โต 29%, QQQ 14.9 / 20.1 โต 24.7%
- **ข้อควรระวัง:** MU (fwd P/E 4.3) ดึงค่า harmonic ลง ค่า median 21.7 สะท้อนกองทุนดีกว่า ตัวเลขทั้งหมดเป็น roll-up ของ top holdings

**Technical Edge:** (ข้อเท็จจริง, 2026-10-30)
- **โครงสร้าง trend:** golden cross ตั้งแต่ 2025-06-30 (อายุ 337 วัน)
- **⚠ ราคาอยู่แทบบนเส้น SMA200** ($519.50, +0.6%) และต่ำกว่า SMA50 ($572.62) −8.8%
- **Momentum:**
  - RSI14 37.0, 1 เดือน −15.4%, ห่างจากจุดสูงสุด 252 วัน −21.9%
  - 12-1 momentum +68.1% (`ret_12_1_over_vol` 1.69) และ `fip_id_12_1` −0.20 คือ trend 12 เดือนมาแบบต่อเนื่อง
- **⚠ Volume:** OBV 21 วัน −0.39 คือมีแรงขายจริง (OBV 10 วัน +0.02 เริ่มทรง), CMF20 −0.08
- **RS:** 3 เดือนเทียบ XLK −5.1%, RRG "improving"
- **แนวรับ** (pivot): 520.53 / 503.63 (= ขอบล่างกรอบ 120 วัน)
- **แนวต้าน:** 559.19 / 573.21 / 580.57; ATR14 = 19.25

**[ความเห็น] วิธีใช้ระดับราคา:**
- **pick นี้ใช้ได้เฉพาะเมื่อ SMH ปิดเหนือ SMA200** (~$519.5 และเส้นยังขยับขึ้น)
  - ถ้าปิดต่ำกว่านั้น จะเข้าเงื่อนไข veto ของ prompt (ราคาต่ำกว่า 200 วัน + RS ติดลบ + OBV ขาย)
  - สถานะจะเปลี่ยนเป็น "watch แล้วรอให้กลับขึ้นเหนือ SMA200" ไม่ใช่ "ซื้อตอนลง"
  - วันลงปกติวันเดียว (1 ATR ≈ 3.7%) ก็พลิกได้ นี่คือความเปราะบางของอันดับนี้
- **stop สำหรับ position ที่ถืออยู่แล้ว:** 503.63 − 2×19.25 = **$465.13** (−11.0%)

**Risk Factors:**
- งาน AMD 11-03 หรือ NVDA 11-17 guide ต่ำกว่าคาด
- ผู้จ่าย capex ถูกบีบด้วย FCF จนลด capex ปี 2027
- น้ำมันพุ่งต่อ (beta WTI −0.18, t −3.63)
- ข้อจำกัดการส่งออกชิป
- ความเสี่ยงไต้หวัน (TSM 9.3%)
- NVDA 19.3% เป็นตัวเดียวที่ใหญ่มาก
- ค่า fwd P/E ต่ำของ MU และ SK Hynix อาจสะท้อนกำไร peak-cycle ของ memory

**Invalidation:**
1. ปิดต่ำกว่า SMA200 (~$519.5) สำหรับการเข้าใหม่ และปิดต่ำกว่า **$465.13** สำหรับ position ที่ถืออยู่
2. NVDA 11-17 guide ไตรมาสถัดไปต่ำกว่า consensus
3. revision breadth (`est_eps_up90_1y_share`) ใน pack ถัดไปต่ำกว่า 70%

---

## Rank 2: First Trust Cloud Computing ETF (SKYY)

**Sub-sector:** cloud computing ที่ผสม infrastructure (storage, networking, neocloud) กับ hyperscaler ถือเป็น **niche ระหว่าง software กับ hardware**
- holdings หลัก: Everpure Inc (P) 4.9%, DigitalOcean 4.2%, Arista 3.6%, Nutanix 3.6%, Alphabet 3.5%, Microsoft 3.5%, Amazon 3.3%, IBM 3.3%, Oracle 3.2%, CoreWeave 3.0%
- ตรวจแล้ว symbol `P` ตรงกับชื่อใน holdings ("Everpure Inc Class A", Computer Hardware, market cap ~$42B ตาม yfinance)

ตัวที่เทียบแล้วไม่เลือก:
- **IGV:** application software
  - consensus +22.2% และ breadth 62.8% (SKYY 34.4% / 80.2%)
  - `ret_12_1` −6.0% คือ trend 12 เดือนยังติดลบ และ OBV 63 วัน −0.12
  - ρ กับ SKYY 0.91 คือเดิมพันเดียวกัน
- **WCLD:** fwd P/E 38.9 / 48.3 และครอบคลุมแค่ 19%
- **CLOU** (นอก watchlist): consensus +16.7%, fwd P/E 34 / 36 และ OBV 21 วัน −0.28
- **CIBR / BUG:** ρ กับ SKYY 0.86 / 0.80
  - BUG fwd P/E 59 / 64 และ ROE lookthru −2%
  - ลำดับ 10 วันที่ BUG นำอยู่ยังเป็น noise

**Current Price:** $159.77 (ปิด 2026-10-30, yfinance, **ยังไม่ได้ cross-check**)
- ค่าธรรมเนียม 0.60%/ปี, AUM ~$3.3B, มูลค่าซื้อขายเฉลี่ย 20 วัน ~$42M/วัน

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, **ครอบคลุมแค่ 36.1%** ของน้ำหนัก)
- **รายได้ (lookthru):** +25.9% y/y (median +26.6%)
- **Consensus รายได้ปีหน้า:** +34.4% lookthru (median +28.0%); ปีปัจจุบัน +37.7%
- **EPS revision breadth:** ขึ้น 80.2% / ลง 19.8%, median revision +1.7%; ใน 30 วัน ขึ้น 81 / ลง 22
  - Everpure ตัวเดียว (EPS ปีหน้า 3.01 → 4.17, +39%) คิดเป็นราว 13.5pp ของ breadth ถ้าตัดออกยังเหลือราว 77%
- **Profitable share:** 91.8%; ROE lookthru 26.4% (ค่า `roe_wt` 37.3 ใช้ไม่ได้ เพราะ ROE ที่ NTNX รายงานผิดปกติ); median net margin 24.8%
- **ตัวขับเคลื่อน** (consensus รายได้ปีหน้า):
  - Oracle +45.7%
  - CoreWeave +106% (ขาดทุน, net margin −25%)
  - DigitalOcean +54.7%
  - Everpure +37.6%
  - Arista +29.0%
  - Alphabet +27.0%

**Thesis [ความเห็น]:**
- cloud infrastructure คือส่วนของ AI capex ที่กลายเป็นรายได้แล้ว
  - Azure +48%, Google Cloud โตกว่าเท่าตัว
  - Microsoft guide Azure ไตรมาสถัดไป 49–50%
- SKYY ได้ทั้งฝั่ง storage, networking และ neocloud ที่ขาย capacity
- **ความเสี่ยงสองด้านที่ต้องบอก:** SKYY ถือผู้จ่าย capex (GOOGL, MSFT, AMZN รวม ~10%) และผู้ใช้หนี้หนัก (ORCL, CRWV) ด้วย ซึ่งเป็นกลุ่มที่ตลาดลงโทษเรื่อง FCF
  - ถึงอย่างนั้น SKYY ลงแค่ −4.3% ในเดือนที่ SMH ลง −15.4%
- **Catalyst ที่มีวันที่:**
  - Arista Q3 2026-11-03 หลังตลาดปิด ([Arista](https://www.arista.com/company/news/press-release/24817-pr-20261006))
  - CoreWeave Q3 2026-11-10 เวลา 17:00 ET ([CoreWeave IR](https://investors.coreweave.com/news/news-details/2026/CoreWeave-Announces-Date-of-Third-Quarter-2026-Financial-Results-and-Conference-Call/default.aspx))
  - DigitalOcean ~11-05 (แหล่งรอง **ยังไม่ยืนยัน**)

**Valuation Context [ความเห็น: เต็มมูลค่าแต่ไม่แพงเมื่อเทียบกับการโต]:**
- **ข้อเท็จจริง:** fwd P/E 23.0 / 22.6, trailing 25.1 / 22.0, fwd/trail 0.92, EV/EBITDA 24.8 / 19.7, P/S 6.3 / 6.8
- ตลาดไม่ได้คาดกำไรโตแรงเท่า semis ถ้ารายได้โต 34% จริง กำไรมีโอกาสโตเกินที่ fwd/trail บอก
- **ข้อควรระวัง:** ครอบคลุม 36% และในรายงาน 10-19 ค่า consensus ของ SKYY เคยกระโดดเพราะ holdings เปลี่ยน ไม่ใช่เพราะ analyst ปรับ

**Technical Edge:** (ข้อเท็จจริง, 2026-10-30)
- **โครงสร้าง trend:** golden cross ตั้งแต่ 2026-06-12 (อายุ 97 วัน)
  - ราคาเหนือ SMA200 ($136.51) +17.0% แต่ต่ำกว่า SMA50 ($164.80) −3.1%
- **Momentum:** RSI14 41.9, 1 เดือน −4.3%, `ret_12_1` +18.6% (ratio 0.60), `fip_id_12_1` −0.02
- **Volume สนับสนุน:** OBV 10 / 21 / 63 วัน +0.41 / +0.22 / +0.12, CMF20 +0.25, CMF60 +0.11
- **RS:** RRG "leading", RS เทียบ XLK +7.0% (3 เดือน) และ +15.5% (6 เดือน)
- **Macro:** beta ทุกตัวมี |t| < 2 และ R² 0.026 คือไม่ไวต่อ yield, ดอลลาร์ หรือน้ำมัน
- **แนวรับ** (pivot cluster): 159.68 / 157.35 / 156.45 / 156.31 แล้วถัดไปคือ 130.12
- **แนวต้าน:** 167.64 / 169.05 / 169.41 / 175.81; ATR14 = 4.73

**[ความเห็น] โซนเข้า $156.3–160** (pivot cluster) **stop = 156.31 − 2×4.73 = $146.85** (−8.1%)
- ถ้าหลุด $146.85 ใต้ลงไปไม่มี pivot จนถึง 130

**Risk Factors:**
- ตัวเลขครอบคลุมแค่ 36%
- ผู้จ่าย capex ลดการลงทุน
- CoreWeave และ Oracle มีความเสี่ยงหนี้
- ค่าธรรมเนียม 0.60%
- ธีม "AI ทำลาย software" (กระทบ IGV มากกว่า SKYY)

**Invalidation:**
1. ปิดต่ำกว่า **$146.85**
2. CoreWeave 11-10 ลด backlog หรือ guide
3. revision breadth ใน pack ถัดไปต่ำกว่า 65%

---

## Rank 3: iShares Biotechnology ETF (IBB)

**Sub-sector:** biotech ของสหรัฐแบบ cap-weighted ถือเป็น **industry benchmark ที่กว้าง**
- holdings หลัก: Gilead 8.1%, Amgen 7.8%, Vertex 7.6%, Regeneron 5.3%, Moderna 4.9%, Natera 3.9%, argenx 3.7%, Illumina 2.9%, Revolution Medicines 2.8%, Biogen 2.3%

**ทำไมเป็นอันดับ 3 [ความเห็น]:** IBB ไม่ใช่ตัวที่ demand แรงที่สุด แต่เป็น **ตัวกระจายความเสี่ยง** ที่ธุรกิจยังโต ส่วนใหญ่มีกำไร และราคาสมเหตุสมผล
- ρ กับ SMH 0.25 และกับ SKYY 0.21
- ตัวที่ demand แรงกว่าตกรอบเพราะ correlation:
  - AIS / IGPT ρ กับ SMH ≥ 0.94
  - IGV / CIBR / BUG ρ กับ SKYY ≥ 0.80
- ตัวที่ตกรอบเพราะเทคนิค: GDXJ, GRID, DTCR (death cross ใหม่ 2–5 วัน)
- ตัวที่ตกรอบเพราะ consensus: OIH (breadth 44.5%), FCG (consensus รายได้ปีหน้า −2.4%)

ตัวที่เทียบแล้วไม่เลือก:
- **XBI:** ρ 0.92, profitable share ของส่วนที่ครอบคลุมราว 45% และครอบคลุมแค่ 17% คือพึ่ง terminal value
- **BBH** (นอก watchlist): ถือแบบเดียวกัน (consensus +8.1%) แต่มูลค่าซื้อขายแค่ ~$3.3M/วัน
- **ARKG:** profitable share ราว 14%

**Current Price:** $217.61 (ปิด 2026-10-30, yfinance, **ยังไม่ได้ cross-check**)
- ค่าธรรมเนียม 0.44%/ปี, AUM ~$11.2B, มูลค่าซื้อขายเฉลี่ย 20 วัน ~$381M/วัน

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, ครอบคลุม 49.3% ของน้ำหนัก)
- **รายได้ (lookthru):** +15.5% (median +10.6%)
- **กำไร (lookthru):** +36.3% (cov 55%)
- **Consensus รายได้ปีหน้า:** +8.5% lookthru (median +10.6%); ปีปัจจุบัน +13.1%
- **EPS revision breadth:** ขึ้น 62.3% / ลง 37.7%, median revision +1.8%; ใน 30 วัน ขึ้น 31 / ลง 13
- **Profitable share:** 60.1%
  - weighted net margin −1.0% (Gilead −12.5% และ Moderna ขาดทุน) ส่วน **median 11.6%**
  - ROE lookthru 11.4%
- **ตัวขับเคลื่อน:** Regeneron Q3 EPS $20.07 (คาด $16.42) รายได้ $5.12B (คาด $4.56B) (vistapglobal.com); argenx รายได้ +52%

**Thesis [ความเห็น]:**
- กลุ่มที่โตไม่หวือหวาแต่ไม่ขึ้นกับ AI capex
- earnings ของ large-cap biotech ยังขึ้น (fwd/trail 0.68)
- เป็นที่พักของเงินที่หนีความเสี่ยงจาก tech
- **Catalyst ที่มีวันที่:**
  - Vertex Q3 2026-11-02 หลังตลาดปิด ([Vertex](https://news.vrtx.com/node/35296/pdf) ตามผลค้น **ควรตรวจกับ IR**)
  - Amgen ต้น พ.ย. (**ยังไม่ยืนยันวัน**)
  - CPI 2026-11-10 เพราะ IBB ไวต่อ yield

**Valuation Context [ความเห็น: ราคาเหมาะสม]:**
- **ข้อเท็จจริง:** fwd P/E 19.8 / 19.0, trailing 30.4 / 31.7, fwd/trail 0.68, EV/EBITDA 19.5 / 17.1
- holdings 3 ตัวที่มี forward EPS ติดลบ (11.6% ของน้ำหนัก) ถูกตัดออกจาก multiple

**Technical Edge:** (ข้อเท็จจริง, 2026-10-30)
- **โครงสร้าง trend:** golden cross ตั้งแต่ 2025-08-25 (อายุ 298 วัน)
  - ราคาเหนือ SMA200 ($184.70) +17.8% และเหนือ SMA50 ($208.42) +4.4%
  - **ปิดที่จุดสูงสุด 252 วัน**
- **Momentum:** RSI14 62.8, 1 / 3 / 12 เดือน +5.7% / +17.1% / +38.9%, `ret_12_1` +31.5% (ratio 1.40), `fip_id_12_1` −0.07
- **Volume:** OBV 10 / 63 วัน +0.28 / +0.14, CMF20 +0.11
- **RS:** RRG "improving" เทียบ XLV, RS 3 เดือน +2.3%
- **⚠ ห้ามเลือกเพราะวิ่งมาแรง:** IBB +38.9% ใน 12 เดือน เหตุผลของอันดับนี้คือ correlation และธุรกิจ (ข้างบน)
- **แนวรับ** (pivot): 206.00 / 200.52 / 199.04 / 196.87 / 195.66 ไม่มีแนวต้านจาก pivot เพราะอยู่ที่จุดสูงสุด; ATR14 = 4.98

**[ความเห็น] โซนเข้า $206–212** (pivot 206 และ SMA50 208.4) แทนการซื้อที่จุดสูงสุด **stop = 206.00 − 2×4.98 = $196.04**

**Risk Factors:**
- **Yield:** beta TNX −0.065 (t −2.73) ถ้า CPI 11-10 ร้อนจน Fed ขึ้นดอกเบี้ย 12-09
- นโยบายราคายาและ FDA (เลือกตั้งกลางเทอม 2026-11-03)
- น้ำมัน (beta WTI t −3.49)
- Gilead และ Moderna ดึง margin
- Mizuho เตือนว่า rally ของ biotech อาจไม่ยาว ([Mizuho](https://www.mizuhogroup.com/americas-insights/can-the-comeback-continue-2026-biotech-outlook))

**Invalidation:**
1. ปิดต่ำกว่า **$196.04**
2. 10Y ปิดเหนือ 5.10% (ระดับปิด 10-16 ใน pack 10-19 คือ 5.098% ส่วนจุดสูงของรอบที่รายงาน 10-19 อ้างคือ 5.34%)
3. revision breadth ใน pack ถัดไปต่ำกว่า 50%

---

## 6. ตัวที่พิจารณาแล้วไม่เลือก (สรุป)

| ETF | เหตุผล (ข้อเท็จจริง → [ความเห็น]) |
|---|---|
| DRAM (นอก watchlist) | ยังไม่มี SMA200, vol 86%/ปี, ห่างจากจุดสูงสุด −40.5%, Samsung/SK Hynix 35% ที่ fwd P/E ~3 และเงินสด 15.5% → peak-cycle memory ไม่ใช่ demand ที่เพิ่ม |
| XLK / QQQ (นอก watchlist) | consensus +29% / +24.7% แต่กว้างกว่า และ ρ กัน 0.96 → ถือทั้ง semis และผู้จ่าย capex ในก้อนเดียว |
| GDXJ / SIL / SILJ | รายได้ lookthru +104% / +73% / +63% แต่ breadth 4.7% / 5.2% / 24.5%, death cross 3 / 4 / 80 วัน → estimate กำลังถูกตัดตามทองคำ |
| URA / URNM / URNJ / NLR | ต่ำกว่า SMA200 −27% ถึง −36%, death cross 81–97 วัน, breadth 29–50% → veto |
| OIH / FCG / MLPX | ราคาใกล้จุดสูงสุดเพราะน้ำมัน แต่ consensus รายได้ปีหน้า +7.8% / −2.4% / +1.5% → ราคานำธุรกิจ |
| GRID / DTCR / ITA / XAR | death cross ใหม่ (2–31 วัน) |
| FDN | ใกล้เส้น SMA200 (−0.6%), RSI 27, stop ของ pick 10-05 หลุด 10-30 |
| QTUM | consensus +27.5% แต่ครอบคลุม 18% |

---

## 7. Limitations

- **ราคา:** yfinance แหล่งเดียว ยังไม่ได้ cross-check กับ Massive หรือ FMP (ไม่มีใน session นี้)
- **Fund flows เดือนตุลาคม:** หาไม่เจอ ผลค้นมีแค่เดือน พ.ค.–ก.ค. ([etf.com](https://www.etf.com/sections/daily-etf-flows/daily-etf-flows-smh-pulls-18b))
- **Multiple ของกองทุน:** เป็น roll-up ของ top holdings (SMH 67%, SKYY 36%, IBB 49%) ไม่ใช่ตัวเลขจาก vendor
- **Macro prints:** GDP, PCE, งบ Alphabet และ Amazon มาจากแหล่งรอง ยังไม่ได้ตรวจกับ BEA หรือ IR ของบริษัท
  - วันประกาศงบ Meta ในแหล่งข่าวไม่ตรงกัน
  - "ตลาดให้น้ำหนักการขึ้นดอกเบี้ยเดือน ธ.ค." ยังไม่ได้ตรวจกับ CME FedWatch
- **Catalyst:** วันที่ของ NVDA มาจาก PDF ที่ไม่มีวันที่ออก ส่วนวันของ Amgen และ DigitalOcean ยังไม่ยืนยัน
- **Consensus ของ yfinance:** อาจยังไม่สะท้อน guide ของ Intel ครบ (INTC ถูกตัดแล้วบางส่วน)
- **Look-through:** ไม่รวม holdings ที่สกุลเงินไม่ตรง (SMH 13.8%: TSM, ASML)
- **`fip_id_12_1` และ `ret_12_1`:** เป็นหลักฐานจากงานวิจัยหุ้นรายตัว ยังไม่ได้ทดสอบกับ watchlist นี้

---

## 8. Strongest asymmetric opportunity [ความเห็น]

**SMH เป็นโอกาส asymmetric ที่แรงที่สุดในเชิงธุรกิจ โดยมีเงื่อนไขชัดเจน**

- **upside:**
  - fwd P/E median 21.7 ที่ fwd/trail 0.49
  - EPS ของผู้นำถูกปรับขึ้นต่อเนื่อง (NVDA +24% ใน 90 วัน)
  - capex ของลูกค้าที่ประกาศจริงไม่ได้ลด
  - ถ้า NVDA 11-17 ยืนยัน ระยะถึงขอบบนกรอบ 120 วัน ($671.8) คือ +28.6%
- **downside:**
  - การเข้าใหม่มีจุดยกเลิกที่ชัดมาก คือปิดต่ำกว่า SMA200 ($519.5, −0.6%)
  - position ที่ถืออยู่มี stop ที่ $465.13 (−11%)
- **เงื่อนไข:** ถ้า SMA200 หลุดก่อน catalyst asymmetry นี้หายไปทันที

**ถ้าคุณให้น้ำหนักการยืนยันทางเทคนิคมากกว่า SKYY คือตัวที่ asymmetric กว่า** ทั้ง trend, volume และ RS เห็นด้วยกันหมด มี stop −8.1% และ upside +10% ถึง +22% แต่ธุรกิจโตช้ากว่าและตัวเลขครอบคลุมแค่ 36%

ทุก pick บันทึกไว้ใน `picks.json` (โฟลเดอร์เดียวกัน) และจะวัดผลได้ด้วย `make outcomes`

---

## 9. Model basket ของสามตัวนี้ [ความเห็น]

> ส่วนนี้เป็นความเห็นเชิงวิจัยว่าจะให้น้ำหนักสามตัวที่เลือกเทียบกันอย่างไร **ไม่ใช่คำแนะนำสำหรับบัญชีของคุณ**
> ไม่ได้คำนึงถึง holdings ที่มีอยู่ (URAA, AIS, TTXU) ขนาดเงิน หรือเงื่อนไขส่วนตัว ผู้เขียนไม่ใช่ที่ปรึกษาการลงทุนที่ได้รับใบอนุญาต

**ข้อเท็จจริง: ความเสี่ยงของวิธีถ่วงน้ำหนักมาตรฐาน**
- ใช้ daily returns 252 วัน (2025-10-30 ถึง 2026-10-30, yfinance) คำนวณด้วย `holdings.portfolio_risk`
- สมมติ rebalance ทุกวัน

| วิธี | SMH / SKYY / IBB | ส่วนแบ่งความเสี่ยง | vol/ปี | max DD 1 ปี | 21 วันแย่สุด |
|---|---|---|---|---|---|
| เท่ากัน | 33 / 33 / 33% | 49 / 33 / 19% | 23.2% | −12.1% | −7.4% |
| inverse-vol | 25 / 32 / 44% | 35 / 34 / 32% | 21.4% | −11.7% | −7.2% |
| equal risk | 24 / 31 / 45% | 33 / 33 / 33% | 21.3% | −11.6% | −7.2% |
| **ความเห็นผู้เขียน** | **30 / 35 / 35%** | 43 / 36 / 21% | 22.7% | −12.1% | −7.3% |
| ถ้า SMH หลุด veto (SMH เป็นเงินสด) | 0 / 50 / 50% ของส่วนที่ลงทุน | — / 63 / 37% | 21.2% | −14.1% | −9.2% |

**[ความเห็น] ทำไมเป็น 30 / 35 / 35:**
- **ไม่ใช้ equal risk ตรงๆ** เพราะจะให้ IBB 45% ซึ่งเป็นตัวที่ธุรกิจโตช้าที่สุดในสามตัว (consensus +8.5%) การถ่วงตามความเสี่ยงล้วนๆ จะสวนกับลำดับความมั่นใจ
- **SMH 30% ก็ถือความเสี่ยง 43% แล้ว** เพราะ vol สูงสุด (41%) จะให้มากกว่านี้ไม่ได้ เพราะเป็นตัวที่เปราะที่สุดทางเทคนิค (ห่าง SMA200 แค่ 0.6%)
- **SKYY 35%** เป็นตัวที่ทั้ง trend, volume และ RS ยืนยัน และไม่ไวต่อ macro
- **IBB 35%** เป็นตัวกระจายความเสี่ยง (ρ 0.21–0.25 กับอีกสองตัว)
- **ส่วนของ SMH มีเงื่อนไข:** ถ้า SMH ปิดต่ำกว่า SMA200 (~$519.5) model จะถือส่วนนั้นเป็นเงินสดจนกว่าจะกลับขึ้นเหนือเส้น ไม่ใช่ย้ายไปเพิ่มตัวอื่น

**ข้อควรระวัง:**
- ตัวเลขเป็นการย้อนดู 1 ปี ไม่ใช่การพยากรณ์
- correlation มักสูงขึ้นในช่วงวิกฤต max DD −12% จึงเป็นภาพของปีที่ไม่มี crash ของกลุ่มนี้ ไม่ใช่ขอบล่างของความเสี่ยง
- ถ้าจะเทียบกับพอร์ตจริง ต้องใส่ holdings ที่มีอยู่ลงในการคำนวณด้วย เพราะ SMH กับ AIS มี ρ 0.95
