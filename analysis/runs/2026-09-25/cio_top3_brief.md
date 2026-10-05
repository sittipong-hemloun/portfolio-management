# CIO brief — 3 sub-sector ETFs (run 2026-09-25)

> **ข้อจำกัดความรับผิดชอบ:** ผู้เขียนไม่ใช่ผู้แนะนำการลงทุนที่มีใบอนุญาต เอกสารนี้เป็น
> งานวิจัยทั่วไปจากข้อมูลตลาด ไม่ได้พิจารณาสถานะการเงิน เป้าหมาย หรือความเสี่ยงที่รับได้
> ของผู้อ่าน จึงไม่ใช่คำแนะนำการลงทุนเฉพาะบุคคล ก่อนตัดสินใจควรตรวจสอบข้อมูลเองหรือ
> ปรึกษาผู้แนะนำที่มีใบอนุญาต

**Evidence:** `analysis/runs/2026-09-25/` (สร้าง 2026-09-25 06:27 UTC, git 75e420c,
ใช้ราคาปิดล่าสุด — ราคา ETF เป็นราคาปิด **2026-09-24** จาก yfinance) + web search
(ลิงก์อยู่ท้ายเอกสาร) ส่วนตัวเลขที่เป็น "ข้อเท็จจริง" คือค่าที่วัดได้พร้อมวันที่
ส่วนที่เป็น "ความเห็น" จะเขียนกำกับไว้

---

## ภาพรวมตลาด

**ข้อเท็จจริง (per-row as_of):**
- Fed ขึ้นดอกเบี้ย 25bp เป็น 3.75–4.00% เมื่อ 2026-09-16 (มติ 12-0 เป็นการขึ้นครั้งแรก
  นับจากปี 2023) โดย dot plot มี 16 จาก 18 คนที่คาดว่าจะขึ้นอีก (CNBC, Schwab) ค่า DFF
  อยู่ที่ 3.88% (09-23)
- UST 5Y อยู่ที่ 5.03% (+62bp ใน 1 เดือน) 10Y อยู่ที่ 5.16% (+46bp) และ 30Y อยู่ที่
  5.46% (+23bp) ณ 09-24 ปลายสั้นขึ้นเร็วกว่าปลายยาว จึงเป็น **bear-flattening** แบบ
  hawkish
- 10Y breakeven ทรงตัวที่ 2.33% ดังนั้น **real 10Y จึงขึ้นไปที่ 2.83%**
- DXY อยู่ที่ 101.15 (+2.2 ใน 1 เดือน, 09-25)
- น้ำมัน WTI อยู่ที่ $92.5 (+$23 ใน 3 เดือน แต่ −$7.8 ใน 1 สัปดาห์, 09-25) ตัวขับคือ
  สงครามสหรัฐ–อิหร่านที่ทำให้ช่องแคบ Hormuz ถูกปิด ปัจจุบันมีการเจรจาเปิดเส้นทางส่งออกอีกครั้ง
- ทองคำ futures อยู่ที่ $4,315 (−$339 ใน 1 เดือน) ต่ำกว่าจุดสูงสุดเดือนมกราคมราว 19–23%
  ขึ้นกับแหล่งข้อมูล
- ทองแดงอยู่ที่ $6.77/lb **สูงสุดในรอบ 10 ปี (100th percentile)**
- ภาวะความเสี่ยงยังไม่ตึง: VIX 15.7, HY OAS 273bp, STLFSI −0.91

**ความเห็น — regime:** เป็น **supply-shock stagflation ที่ Fed ตอบโต้แบบ hawkish** และอยู่ใน
ช่วงปลายวัฏจักร (late-cycle) ที่ตลาดสินเชื่อยังไม่เครียด
- **กลุ่มที่ได้เปรียบ:** ธุรกิจที่รายได้โตจากความต้องการเชิงโครงสร้างและไม่ไวต่อดอกเบี้ย เช่น
  AI compute capex และ commodity ที่ขาด supply จริง
- **กลุ่มที่เสียเปรียบ:** ทองคำ (real yield และดอลลาร์ขึ้นสวนทาง) ที่อยู่อาศัย (ITB/XHB เพิ่ง
  death cross เมื่อ 14 และ 8 วันก่อน) และ long-duration growth ที่ขาดทุน

**ทำไม smart money อาจทยอยสะสม (ความเห็น):**
- IGV เป็นกลุ่มที่ถูกขายหนักใน 12 เดือน (rs_12m −34%) แต่เพิ่งเกิด golden cross เมื่อ
  2026-08-18 และ OBV 63d เป็นบวก (+0.20) ซึ่งเป็นสัญญาณสะสมที่วัดได้จาก volume
- COPX: หุ้นเหมืองปรับลง 1 เดือนขณะที่ราคาทองแดงทำ record ทำให้ราคาหุ้นกับราคาโลหะแยกทางกัน
- **Positioning ของ SMH ตรวจสอบไม่ได้:** snippet ให้ตัวเลขขัดกัน
  - 1 เดือน: −$2.48B และ +$527M
  - 5 วัน: +$1.64B
  - 1 ปี: +$12.46B
  - เงินไหลเข้า $12.46B ใน 1 ปีหลังราคาขึ้น +87% ถือเป็น **สัญญาณเตือนว่า crowded** จึงไม่ใช้
    flow เป็นเหตุผลสนับสนุน SMH

| Rank | ETF Ticker | ETF Name | Upside Potential | Suitable Holding Period | Key Catalyst |
| ---- | ---------- | -------- | ---------------- | ----------------------- | ------------ |
| 1 | SMH | VanEck Semiconductor ETF | +15–30% (ความเห็น) — เป้าแรกคือ high เดิม 671.83 (+12%) | 6–12 เดือน | ผลประกอบการ MU FQ4 วันที่ **2026-09-30** (guide $50.0B / EPS $31) และ NVDA วันที่ **2026-11-17** (ยังไม่ยืนยัน) |
| 2 | COPX | Global X Copper Miners ETF | +15–25% (ความเห็น) — high เดิม 99.99 (+16%) | 3–9 เดือน | โหวตนัดหยุดงานที่ Centinela (Antofagasta) **2026-09-26~28** ตามด้วย mediation 5 วัน และ ICSG คาดปี 2026 deficit 150kt (Escondida หยุด 09-23 แต่ **เริ่มกลับมาเปิดแล้วตั้งแต่ 09-24**) |
| 3 | IGV | iShares Expanded Tech-Software ETF | +10–20% (ความเห็น) — high 252 วันราว 117 (+9%) | 6–12 เดือน | ฤดูประกาศงบ Q3 ช่วงปลายเดือนตุลาคม (MSFT/NOW/ORCL, ยังไม่ได้ยืนยันวัน) และ FOMC **2026-10-28** |

**Correlation ของ daily returns (1 ปี, 250 obs, ถึง 2026-09-24):**
- SMH–COPX 0.64 (6 เดือน 0.66)
- SMH–IGV 0.20 (6 เดือน 0.06)
- COPX–IGV 0.21 (6 เดือน 0.16)

ไม่มีคู่ไหนเกิน 0.9 จึงถือว่าเป็น 3 bet จริง ส่วน SMH–COPX ที่ 0.64 คือ beta ร่วมของ
AI/electrification ซึ่งตั้งใจยอมรับไว้

---

## Rank 1: VanEck Semiconductor ETF (SMH)

**Sub-sector:** semiconductor แบบ cap-weighted ครอบคลุมทั้งกลุ่ม design, foundry และ
equipment เป็น broad industry benchmark ไม่ใช่ niche
- **กองที่เทียบแล้วไม่เลือก:** กองเหล่านี้ correlation กับ SMH 0.87–0.99 จึงเป็น bet เดียวกัน
  - **SOXX:** NVDA 9.4%, MU 8.9% และ INTC ซึ่งขาดทุนอยู่ 5.1% ตัวเลขข้างล่างนี้เป็น
    *harmonic mean ของ top-10 ที่คำนวณเองใน scratchpad* ไม่ใช่ค่าจาก pipeline ถ้าตัด memory
    ออก fwd P/E จะขึ้นจาก 17.5 เป็น 23.9 ขณะที่ SMH ขึ้นจาก 17.1 เป็นแค่ 19.6
  - **SOXQ:** ค่าธรรมเนียมถูกที่สุด 0.19% แต่ dollar volume แค่ $118M ต่อวัน เทียบกับ SMH
    ที่ $3.7B
  - **XSD:** equal-weight มี profitable_weight เพียง 0.20 จาก coverage 29%
  - **IGPT, AIS:** ถือ memory ราว 18–19% ของ top-10 ถ้าตัด memory ออก fwd/trail ของ IGPT
    ขึ้นจาก 0.42 เป็น 0.76 ส่วน AIS ไม่มีประวัติ MA cross และ coverage แค่ 43%
  - **DRAM** (Roundhill Memory, นอก watchlist, เปิดตัว 2026-04-02) เป็นกองที่บริสุทธิ์กว่า
    ถ้าจะเล่นธีม memory แต่ fwd P/E 5.4 เทียบกับ trailing 66.7 (fwd/trail 0.08) P/E เลขตัว
    เดียวตอนกำไรทำ record คือ **รูปแบบของยอดวัฏจักร (cyclical peak)** นอกจากนี้ถือ 3 บริษัท
    รวม 73% และราคาอยู่ต่ำกว่า high ของวันที่ 06-22 อยู่ 24.8%
  - **สรุปการเลือก:** SMH เป็นตัวแทน "AI compute" ที่ไม่ผูกกับวัฏจักร memory ได้ดีที่สุด

**Current Price:** $600.52 (ราคาปิด 2026-09-24, yfinance) — *ยังไม่ได้ cross-check กับ
Massive เพราะ session นี้ไม่มี tool ดังกล่าว*

**Business Demand & Fundamental Drivers (ข้อเท็จจริง, constituent roll-up ครอบคลุม 71.7% ของกอง):**
- revenue growth wt +84% / **median +38%**
- earnings growth wt +205% / **median +103%**
- net margin wt 45% / median 31%
- ROE wt 65%
- **holding ที่ครอบคลุมทำกำไรทั้ง 100%**
- ตัวขับหลัก:

  | บริษัท | น้ำหนัก | revenue growth | fwd P/E |
  |---|---|---|---|
  | NVDA | 22.6% | +106% | 14.3 |
  | TSM | 9.7% | +36% | 20.6 |
  | AVGO | 6.1% | +86% | 18.1 |
  | MU | 5.5% | +346% | 6.8 |

- **เมื่อตัด memory ออก fwd/trail ยังอยู่ที่ 0.51** (ถ้ารวมทั้งหมดเป็น 0.47 ทั้งสองค่านี้คำนวณเอง
  จาก top-10 ส่วนค่าจาก pipeline คือ 0.44) แปลว่าการเติบโตกระจายตัว ไม่ได้มาจาก memory cycle
  อย่างเดียว

**Thesis (ความเห็น):**
- ความต้องการ AI accelerator, HBM และ foundry ยังเร่งตัว MU guide FQ4 ไว้ที่ $50.0B ± $1.0B
  เทียบกับ FQ3 ที่ $41.5B
- ราคาพักตัว (3 เดือน −5.7%, ต่ำกว่า high 10.6%) ขณะที่ forward earnings ยังขยาย นี่คือสภาพ
  ของ "consolidation ในขาขึ้น" ไม่ใช่ปลายรอบ แต่ flow 1 ปี +$12.46B บอกว่า positioning ไม่เบา
- Catalyst: **MU 2026-09-30** และ **NVDA 2026-11-17** (บางแหล่งระบุ 11-25 จึงยังไม่ยืนยัน)
- macro R² ของ SMH ต่อ TNX/DXY/WTI อยู่ที่ 0.07 จึงแทบไม่ขึ้นกับ regime ดอกเบี้ย

**Valuation Context:**
- fwd P/E wt 20.5 / med 24.4 เทียบกับ trailing med 43.4 (fwd/trail 0.44)
- P/S med 15.0 ซึ่ง **แพงในเชิง P/S** แต่ **สมเหตุสมผลเมื่อเทียบกับกำไรที่โต >100%** (ความเห็น)
- เป็นการ roll-up จาก constituents เองซึ่งครอบคลุม 72% ไม่ใช่ multiple ของ vendor

**Technical Edge (ข้อเท็จจริง):**
- golden cross เกิด 2025-06-30 (**อายุ 311 วันทำการ**) ราคาอยู่เหนือ SMA200 (492.0) +22.0%
  และเหนือ SMA50 (565.1)
- RSI14 61.0, CMF20 +0.19
- **OBV 63d −0.09 ถือเป็น non-confirmation เล็กน้อย**
- RRG อยู่ในโซน improving
- ATR14 16.6 (2.8%)
- Swing pivots:

  | ด้าน | ระดับราคา |
  |---|---|
  | แนวรับ | 566.8 / 554.7 / 540.8 / 537.7 |
  | แนวต้าน | 642.8 / 659.7 / 671.8 |

- **Entry zone (ความเห็น):** 555–570 (SMA50 และ pivot 566.8)
  - MU ประกาศงบ 09-30 ซึ่งห่างไปแค่ 3 session ถือเป็น binary event
  - ควรแบ่งไม้ก่อนและหลังงบ หรือรอดูปฏิกิริยาหลังงบใกล้โซน 555–570
- **Technical ไม่ขัดกับ fundamental**

**Risk Factors:**
- Concentration: NVDA 22.6% และ top-3 ราว 38%
- Taiwan และ export controls
- Hyperscaler ลด capex
- Memory cycle พลิก ซึ่งกระทบ MU แต่ SMH ถือ memory น้อย
- **Invalidation:**
  - ปิดรายสัปดาห์ต่ำกว่า **537** (ใต้ pivot cluster และประมาณ 1.7×ATR ใต้ SMA50)
  - thesis พังชัดถ้าหลุด **SMA200 ประมาณ 492**
  - macro/fundamental: MU guide FQ1 ต่ำกว่า FQ4 จริง หรือ NVDA guide ลดลงในวันที่ 11-17

---

## Rank 2: Global X Copper Miners ETF (COPX)

**Sub-sector:** กลุ่มเหมืองทองแดงทั่วโลก เป็นกองธีมเดียว (single-metal) ถือว่าเป็น niche
- holding เป็นเหมืองทองแดงจริง (HBM, TECK, FM, SCCO, FCX, ANTO, KGHM) แต่มีบริษัท
  diversified อย่าง BHP และ Glencore อยู่ราว 10%
- **กองที่เทียบแล้วไม่เลือก:**
  - **XME:** diversified equal-weight มี death cross เมื่อ 33 วันก่อนและ CMF −0.34
  - **REMX:** death cross ราคาต่ำกว่า high 39%
  - **COPP/ICOP:** รอบนี้ **ไม่ได้ดึงข้อมูลมาเทียบ** (ดูหัวข้อข้อจำกัด)

**Current Price:** $86.25 (ราคาปิด 2026-09-24, yfinance, ยังไม่ได้ cross-check กับ Massive)

**Business Demand & Fundamental Drivers (ข้อเท็จจริง, coverage 49.5%):**
- revenue growth wt +33% / **median +32%**
- earnings growth **median +72%**
- net margin med 17%
- **holding ที่ครอบคลุมทำกำไร 90%** (profitable_weight 0.44 จาก 0.495)
- TECK revenue +78% / EPS +324%, SCCO net margin 36%
- Supply:
  - ICSG คาดตลาด refined copper จะพลิกจาก surplus 178kt ในปี 2025 เป็น **deficit 150kt ในปี
    2026** (JPM คาด 330kt)
  - BHP หยุด Escondida (เหมืองใหญ่ที่สุดในโลก) หลังเกิดอุบัติเหตุถึงแก่ชีวิตเมื่อ 2026-09-23
    แต่ **เริ่มกลับมาเปิดทีละส่วนแล้วตั้งแต่ 09-24** (US News/Reuters) shock รอบนี้จึงอาจสั้น
  - สหภาพแรงงาน 2 แห่งของ Centinela (Antofagasta, ราว 730 คน) จะโหวตระหว่าง 09-26~28 ถ้า
    ปฏิเสธข้อเสนอ จะต้องผ่าน mediation 5 วัน (ขยายได้) ก่อนจะนัดหยุดงานได้ (Reuters via
    TradingView, Kitco)
- Demand เชิงโครงสร้างมาจาก grid, electrification และ data center

**Thesis (ความเห็น):**
- deficit เชิงโครงสร้างยังอยู่ ขณะที่หุ้นเหมือง **ปรับลง −8.8% ใน 1 เดือนทั้งที่ทองแดงขึ้น +2.7%**
- หุ้นจึงยังไม่ได้ price in ราคาโลหะ ส่วน copper/gold ratio +10.7% ใน 1 เดือน เป็นสัญญาณ
  ความต้องการเชิง growth
- Flow จาก snippet เดียว วันที่ไม่ชัด: 1 เดือน −$526M แต่ YTD +$1.7B จึงถือเป็นทิศทางเท่านั้น
- Catalyst: Centinela vote 09-26~28 ตามด้วย mediation และงบ Q3 ของ FCX/TECK ปลายเดือนตุลาคม
  (ยังไม่ได้ยืนยันวัน)
- **Escondida กลับมาเปิดเร็ว ทำให้ catalyst ระยะสั้นอ่อนลง** ช่องว่างระหว่าง Rank 2 กับ Rank 3
  จึงแคบ (ความเห็น)

**Valuation Context:**
- fwd P/E wt 18.4 / med 16.9 เทียบกับ trailing med 18.5 (fwd/trail 0.87) และ P/S med 4.0
- **ข้อควรระวังหลัก:** multiple นี้คำนวณบนราคาทองแดงที่ **100th percentile ของ 10 ปี**
  (record 2026-09-09 ที่ $6.80) จึงถูกก็ต่อเมื่อราคายืนได้ ถ้าเทียบรอบวัฏจักรถือว่า
  **fair-to-full** ไม่ใช่ถูก (ความเห็น)

**Technical Edge (ข้อเท็จจริง):**
- golden cross เกิด 2025-07-01 (**อายุ 309 วัน**) ราคาอยู่เหนือ SMA200 (82.0) +5.2% และ
  อยู่ที่ระดับ SMA50 (85.9)
- ต่ำกว่า high 10.6%, RSI 45.5
- **CMF20 −0.20 และ RRG weakening เป็นสัญญาณขาย/แจกจ่ายระยะสั้น** แต่ OBV 63d ยัง +0.03
- ATR14 2.68 (3.1%)
- Swing pivots:

  | ด้าน | ระดับราคา |
  |---|---|
  | แนวรับ | 84.9 / 83.1 / 78.1 / 77.2 |
  | แนวต้าน | 88.7 / 90.3 / 91.4 / 92.5 / 93.6 |

- **Entry zone (ความเห็น):** 83–86 และควรรอ CMF กลับเป็นบวก
- **Technical เตือนแต่ยังไม่พัง**

**Risk Factors:**
- beta ต่อ DXY −3.65 (R² 0.23) ขณะที่ดอลลาร์กำลังขึ้น ซึ่ง **เป็นลมต้าน**
- ราคาทองแดงบางส่วนมาจาก tariff squeeze (Bloomberg 09-08) จึงอาจหายไปเร็ว
- จีนชะลอตัว
- Escondida กำลังกลับมาเปิดแล้ว
- Centinela อาจตกลงกันได้ใน mediation
- **Invalidation:**
  - ปิดต่ำกว่า **78.0** (pivot cluster และใต้ SMA200)
  - ทองแดง HG ปิดต่ำกว่า **$6.10/lb** ซึ่งเป็นระดับเมื่อ 3 เดือนก่อน
  - DXY ขึ้นเกิน 103

---

## Rank 3: iShares Expanded Tech-Software Sector ETF (IGV)

**Sub-sector:** application และ systems software ของสหรัฐ เป็น broad industry benchmark
ของกลุ่ม software
- **กองที่เทียบแล้วไม่เลือก:**
  - **WCLD:** pure SaaS, profitable_weight 0.15 จาก coverage 17%
  - **SKYY:** cloud infra, fwd P/E wt 45
  - **CIBR/BUG:** กลุ่ม security มี trend แรงที่สุดแต่ **median fwd P/E 47–51x** และ
    correlation กับ IGV 0.87 จึงเป็น bet เดียวกันแต่แพงกว่า
  - **สรุปการเลือก:** IGV ถูกที่สุดในกลุ่มนี้เมื่อวัดที่ median

**Current Price:** $107.15 (ราคาปิด 2026-09-24, yfinance, ยังไม่ได้ cross-check กับ Massive)

**Business Demand & Fundamental Drivers (ข้อเท็จจริง, coverage 63.6%):**
- revenue growth wt +34% / **median +25%**
- earnings growth med +38%
- net margin med 24%
- **holding ที่ครอบคลุมทำกำไร 100%**
- ตัวขับหลัก:

  | บริษัท | น้ำหนัก | revenue growth | fwd P/E |
  |---|---|---|---|
  | PLTR | 10.3% | +93% | 83x |
  | MSFT | 9.2% | +18% | 21x |
  | ORCL | 5.3% | +30% | 12.7x |
  | CRM | 6.6% | +10.8% | 14.9x |
  | ADBE | 3.7% | +12.9% | 8.6x |

**Thesis (ความเห็น):**
- ตลาดเคยตีราคา software ว่าเป็น "ผู้แพ้จาก AI" จน IGV ลงราว 40% จาก high แต่ตัวเลข
  ธุรกิจไม่ได้พังตาม ทุก holding ยังทำกำไรและ median revenue โต 25%
- trend เพิ่งกลับตัว (golden cross 2026-08-18) พร้อม volume ยืนยัน (OBV 63d +0.20)
- เป็นตัวกระจายความเสี่ยงที่แท้จริงของพอร์ตนี้ (corr กับ SMH 0.06–0.20)
- Catalyst: งบ Q3 ปลายเดือนตุลาคม และ FOMC 2026-10-28

**Valuation Context:**
- **ต้องดู median:** fwd P/E med 24.3 เทียบกับ wt 55.7 ส่วนต่างนี้มาจาก PLTR 83x, CRWD 162x
  และ PANW 80x
- ค่า fwd/trail 0.05 **เป็น artifact** ที่เกิดจาก trailing P/E หลักพัน (CRWD 8,656, PANW 1,000)
  ไม่ได้บอกการเติบโต
- P/S med 10.4
- ความเห็น: เมื่อวัดที่ median ถือว่า fair แต่ top-heavy ใน PLTR

**Technical Edge (ข้อเท็จจริง):**
- golden cross 2026-08-18 (**อายุเพียง 26 วัน**) ราคาอยู่เหนือ SMA200 (93.7) +14.4% และเหนือ
  SMA50 (101.1)
- ต่ำกว่า high 252 วัน 8.5%, RSI 56.6, CMF20 +0.04, OBV 63d +0.20 (ยืนยัน)
- RRG weakening ซึ่งเป็นการพักหลัง 3 เดือน +26%
- ATR 2.61 (2.4%)
- Swing pivots:

  | ด้าน | ระดับราคา |
  |---|---|
  | แนวรับ | 103.5 / 101.2 / 100.6 / 99.7 |
  | แนวต้าน | 108.0 / 110.6 |

- **Entry zone (ความเห็น):** 100.5–104
- **Technical ไม่ขัดกับ fundamental** แต่ trend ยังเด็ก

**Risk Factors:**
- AI disruption ของ SaaS ที่คิดราคาต่อ seat ยังเป็นความเสี่ยงหลัก
- Concentration ใน PLTR ที่ 83x
- Real yield 2.83% กด long-duration แม้ beta ต่อ TNX จะแค่ −0.11 และ R² 0.02
- **Invalidation:**
  - ปิดต่ำกว่า **99.7** (pivot cluster)
  - trend พังถ้าหลุด **SMA200 ประมาณ 93.7**
  - fundamental: MSFT/NOW guide cloud หรือ RPO ชะลอตัวในงบปลายเดือนตุลาคม

---

## กองที่พิจารณาแล้วไม่เลือก (ทั้งหมดอยู่ใน watchlist ยกเว้น DRAM)

- **GDXJ / SIL (gold/silver miners):**
  - fundamental ดีที่สุดในกลุ่มที่ถูก: fwd P/E med 9.0 และ 10.3, revenue med +43% และ +52%,
    ทำกำไร 100%
  - แต่ **regime สวนทาง** เพราะ Fed ขึ้นดอกเบี้ยและ real yield กับ DXY ขึ้น ขณะที่ beta ต่อ
    DXY อยู่ที่ −4.7 (R² 0.25)
  - death cross เกิด 2026-06-29 และ 07-10 ราคาอยู่ที่ระดับ SMA200 ทองลง ~20% จาก peak
    ทำให้มีความเสี่ยงที่ forward EPS จะถูก revise ลง
  - corr กับ COPX 0.80
  - **Watch trigger:** Fed ส่งสัญญาณ pause, DXY กลับตัวลง หรือ SMA50 ตัดขึ้นเหนือ SMA200
- **FCG / XOP / PSCE (energy):**
  - กำไรมาจาก supply shock (Hormuz) ไม่ใช่ demand ที่โต และขณะนี้การเจรจาสหรัฐ–อิหร่าน
    เพื่อเปิดเส้นทางส่งออกกำลังเดินหน้า (WTI −$7.8 ใน 1 สัปดาห์)
  - **FCG ชื่อ "natural gas" แต่ top holdings เป็น COP/EOG/OXY/DVN กับ midstream**
    (ชื่อกองไม่ตรงกับสิ่งที่ถือจริง)
- **KBWB (banks):**
  - ถูก (fwd P/E 11.8) และ revenue med +21% (ค่า wt 96% บิดเพราะ COF)
  - แต่ BofA guide ค่าธรรมเนียม IB ใน Q3 −10% y/y (2026-09-14) แปลว่าธุรกิจชะลอในระยะสั้น
  - RSI 28.6
- **ARKG / XBI:** ราคาแรงแต่ profitable_weight แค่ 12% และ 1% จึงไม่ใช่ business demand
- **URA / URNM / URNJ / REMX / TAN / NLR:** death cross และราคาต่ำกว่า high 34–47% จึงติด
  technical veto
- **URNM (รายละเอียดเพิ่ม):**
  - fundamental (coverage 77.9%):
    - revenue median −7.2%
    - holding ที่ครอบคลุมทำกำไรแค่ 58.5% (คิดเป็น 37.6% ของกอง) และ net margin med 1.8%
    - P/S med 40, EV/EBITDA med 68
  - ราว 40% ของกองไม่มีกำไรจากการดำเนินงาน:
    - SPUT 13.6% เป็นแร่ยูเรเนียม ไม่ใช่ธุรกิจ
    - NXE/DML/DYL/UEC รวมราว 27% เป็นบริษัทที่ยังไม่ผลิต
  - Cameco 18.9% มี revenue −7%, EPS −92%, fwd P/E 48
  - Kazatomprom fwd P/E 0.03 น่าจะเป็น data error เรื่องสกุลเงิน
  - technical (ข้อเท็จจริง):
    - death cross 2026-06-29 และราคาต่ำกว่า SMA200 (60.63) −19%
    - ต่ำกว่า high 84.95 อยู่ −41.5% และสูงกว่า low 46.82 แค่ 4.9%
    - CMF20 −0.38, OBV 21d −0.30 และ dollar volume 20d/63d +32% แปลว่า volume เพิ่มตอนราคาลง
    - rs_3m −23%, RRG lagging
  - ราคาแร่ (SPUT proxy, 09-24): $18.71 ลง −8.4% ใน 1 เดือน และต่ำกว่า high 1 ปี −21.9%
  - corr กับ COPX 0.67 และกับ SMH 0.53
  - **สถานะ:** watch ไม่ใช่ buy
  - **Trigger ให้กลับมาพิจารณา:** ราคาปิดกลับเหนือ SMA50 (53.2) พร้อม CMF20 เป็นบวก ส่วน
    trend จะกลับจริงเมื่อราคายืนเหนือ SMA200 (ราว 60.6)

---

## ข้อจำกัด (สิ่งที่ตรวจสอบไม่ได้)

- **ไม่ได้ cross-check ราคากับ Massive/FMP:** session นี้ไม่มี tool ทั้งสองตัว ราคาทั้งหมดเป็น
  ราคาปิด yfinance วันที่ 2026-09-24 ซึ่งตรงกับ session ที่ปิดล่าสุด (09-25 เป็นวันศุกร์และ
  ยังไม่เปิดตลาดตอนดึงข้อมูล)
- **Fund flows** มาจาก web search snippet (etf.com, etfdb และแหล่งอื่นปนกัน วันที่ as-of ไม่ชัด)
  - SMH: 1 เดือนมีทั้ง −$2.48B และ +$527M, 5 วัน +$1.64B, 1 ปี +$12.46B
  - COPX: 1 เดือน −$526M, YTD +$1.7B
  - **จึงไม่ได้ใช้ flow เป็นเหตุผลในการจัดอันดับ**
- **Vendor ETF multiples:** ไม่มี ทุก multiple เป็น constituent roll-up ของ top holdings ซึ่ง
  ครอบคลุม 50–72% ของกอง
- **Analyst estimate revisions:** ไม่มี จึงยังไม่รู้ว่า forward EPS ของเหมืองทองถูก revise ลง
  ตามราคาทองแล้วหรือยัง
- **วันประกาศ CPI เดือนกันยายน:** ยังไม่ได้ยืนยัน
- **วันประกาศงบ NVDA:** แหล่งข้อมูลขัดกัน (11-17 หรือ 11-25)
- **COPP/ICOP/COPJ:** ไม่ได้ดึงข้อมูลมาเทียบกับ COPX
- **ทองคำ peak:** futures (yfinance) อยู่ที่ $5,318 ส่วน spot (snippet) อยู่ที่ $5,589 เพราะ
  ใช้คนละ series
- **คุณภาพข้อมูลข่าว:** web snippet บางชิ้นสรุปโดยเครื่องมือ search จึงควรเปิดต้นฉบับยืนยันก่อน
  ใช้ตัดสินใจ

## Strongest asymmetric opportunity (ความเห็น)

**SMH**
- **Downside ถูกป้องกันด้วยกำไร:**
  - holding ที่ครอบคลุมทำกำไรทั้ง 100%
  - fwd P/E wt ราว 20 ขณะที่กำไร median โต >100%
  - แม้ตัด memory ออก fwd/trail ก็ยังอยู่ที่ 0.51
  - macro R² 0.07 จึงไม่ขึ้นกับ regime ดอกเบี้ยที่กำลังตึง
  - ราคาพักจาก high มาแล้ว 10.6%
  - ความเสี่ยงที่ต้องยอมรับคือ positioning ซึ่งอาจ crowded (flow 1 ปี +$12.46B)
- **Upside มี catalyst ระบุวันชัดเจนสองรอบภายใน 2 เดือน:** MU 09-30 และ NVDA 11-17
- **เทียบกับอีกสองตัว:**
  - COPX มี upside แรงกว่าหาก supply shock ลาม แต่ downside ลึกกว่าเพราะซื้อที่ราคาโลหะสูงสุด
    ในรอบ 10 ปี
  - IGV ถูกกว่าในเชิง sentiment แต่ trend ยังเด็ก

## Sources

- Evidence pack: `analysis/runs/2026-09-25/` (facts, fundamentals, constituents, macro)
- [CNBC — Fed rate decision Sep 2026](https://www.cnbc.com/2026/09/16/fed-rate-decision-september-2026.html) · [Schwab — Fed hikes 12-0](https://www.schwab.com/learn/story/fomc-meeting) · [FedRateCalc — next FOMC Oct 27–28](https://fedratecalc.com/fomc-meeting-schedule/)
- [Nasdaq/GlobeNewswire — Micron FQ4 on Sep 30, 2026](https://www.globenewswire.com/news-release/2026/08/26/3351673/14450/en/micron-technology-to-report-fiscal-fourth-quarter-results-on-september-30-2026.html) · [Vantage — MU guide/consensus](https://www.vantagemarkets.com/market-news/micron-fiscal-q4-earnings-30-september-2026-september-23-2026/)
- [Wall Street Horizon — NVDA earnings calendar](https://www.wallstreethorizon.com/nvidia-earnings-calendar)
- [Roundhill — DRAM ETF](https://www.roundhillinvestments.com/etf/dram/) · [24/7 Wall St — DRAM 73% in three names](https://247wallst.com/investing/2026/05/15/the-dram-etf-holds-73-in-just-three-companies-and-thats-the-real-problem/)
- [etf.com — SMH flows](https://www.etf.com/sections/daily-etf-flows/etf-fund-flows-smh-adds-69b-semiconductor-fervor) · [etfdb — SMH](https://etfdb.com/etf/SMH/) · [etfdb — COPX](https://etfdb.com/etf/COPX/)
- [Bloomberg — copper record, tariff squeeze](https://www.bloomberg.com/news/articles/2026-09-08/copper-price-record-high-how-tariff-fears-are-driving-a-supply-squeeze) · [Mining.com — BHP halts Escondida](https://www.mining.com/fatal-accident-reported-at-bhps-escondida-mine/) · [US News/Reuters — Escondida gradually resumes (09-24)](https://money.usnews.com/investing/news/articles/2026-09-24/chiles-escondida-mine-gradually-resumes-operations-after-fatal-accident) · [Reuters via TradingView — Centinela strike vote](https://www.tradingview.com/news/reuters.com,2026:newsml_L6N45F141:0-unions-call-strike-vote-at-antofagasta-copper-mine-in-chile/) · [Kitco — Centinela vote](https://www.kitco.com/news/off-the-wire/2026-09-23/unions-call-strike-vote-antofagasta-copper-mine-chile) · [Mining Visuals — ICSG deficit](https://www.miningvisuals.com/post/copper-market-balance-a-look-at-2026-deficit-forecasts)
- [CNBC — BofA: Brent could top $150](https://www.cnbc.com/2026/09/22/bank-of-america-says-brent-crude-oil-could-top-150-a-barrel-if-iran-war-disruptions-persist-.html) · [Wikipedia — 2026 Iran war fuel crisis](https://en.wikipedia.org/wiki/2026_Iran_war_fuel_crisis)
- [Kitco — gold/silver slide on dollar, Fed](https://www.kitco.com/news/article/2026-09-23/gold-silver-slide-dollar-rallies-and-fed-hike-bets-firm-kitco-am-report) · [Mining.com — gold erases 2026 gains](https://www.mining.com/gold-price-erases-2026-gains-as-fed-hike-bets-climb-to-70-silver-slides/)
- [Motley Fool — BofA IB fee surprise Sep 14](https://www.fool.com/coverage/stock-market-today/2026/09/14/stock-market-today-sept-14-bank-of-america-slides-on-investment-banking-fee-surprise/)
- [CNBC — software stocks milestone](https://www.cnbc.com/2026/06/02/software-stocks-just-passed-a-big-milestone.html) · [Archyde — IGV rebound](https://www.archyde.com/software-stocks-igv-rebound-as-ai-disruption-fears-easing/)
