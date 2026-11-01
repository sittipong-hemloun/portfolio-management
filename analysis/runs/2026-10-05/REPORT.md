# CIO Sub-sector ETF Brief: 2026-10-05

> **ไม่ใช่คำแนะนำการลงทุน** รายงานนี้เป็นงานวิจัยทั่วไป ผู้เขียน (Claude) ไม่ใช่ที่ปรึกษาการลงทุนที่ได้รับใบอนุญาต
> รายงานไม่ได้ดูพอร์ตที่ถือจริง (`config/holdings.yaml`) และไม่ได้กำหนดขนาด position การตัดสินใจและความเสี่ยงเป็นของผู้อ่าน

**ที่มาของหลักฐาน:** evidence pack `analysis/runs/2026-10-05/` (generated 2026-10-05T11:11 UTC, git `1f89523`, `git_dirty: false`, `facts_method` v2, `rollup_method` v2-harmonic)
ราคาหุ้น/ETF ทั้งหมดเป็น **ราคาปิด 2026-10-02 (ศุกร์)** pack รันก่อนตลาดสหรัฐเปิดวันจันทร์ 10-05
**ยังไม่ได้ cross-check กับ Massive** เพราะ session นี้ไม่มี MCP ของ Massive ที่ทำได้คือดึง yfinance ซ้ำ ได้ค่าตรงกับ pack (SMH 630.60, FDN 291.75, IGV 108.43)

**นิยาม:** *ข้อเท็จจริง* = ตัวเลขที่วัดได้และมีวันที่กำกับ / *ความเห็น* = การเรียกชื่อ regime, การจัดอันดับ, upside, คำว่าถูก/แพง ในรายงานติดป้าย **[ความเห็น]** ไว้ทุกจุด

---

## 1. ภาพรวมตลาด

**ข้อเท็จจริง (แต่ละตัวเลขกำกับวันที่ของตัวเอง):**

| ตัวชี้วัด | ค่า | เปลี่ยนแปลง | as-of |
|---|---|---|---|
| Fed funds target | 3.75–4.00% (ขึ้น 25bp ครั้งแรกตั้งแต่ 2023, โหวต 12-0, dot plot ชี้ขึ้นอีก 1 ครั้งในปี 2026) | | 2026-09-16 |
| US 10Y (^TNX) | 5.277% | +48bp/1m, +80bp/3m | 2026-10-02 |
| US 5Y / 30Y / 13w | 5.055% / 5.63% / 3.993% | 10Y−13w = +128bp | 2026-10-02 |
| Real 10Y (10Y − T10YIE 2.36%) | 2.92% | breakeven แทบไม่ขยับ (+1bp/1m) | 2026-10-02 |
| DXY | 102.23 | +3.2 จุด/1m | 2026-10-05 |
| HY OAS | 324bp | +56bp/1m | 2026-10-01 |
| VIX | 16.17 | +1.6/1m | 2026-10-05 |
| St. Louis Fed Stress | −0.81 (ยังต่ำ) | | 2026-09-25 |
| Gold | $4,188.6 | −$351 (−7.7%)/1m | 2026-10-05 |
| Copper | $6.609/lb (สถิติสูงสุด $6.89 เมื่อ 2026-09-09) | | 2026-10-05 |
| WTI | $90.42 | +$20/3m | 2026-10-05 |
| Nonfarm payrolls ก.ย. | +29k (คาด +84k), ว่างงาน 4.2%, ค่าจ้าง +3.0% y/y ต่ำสุดตั้งแต่ 2021, ปรับ ก.ค./ส.ค. ลง 60k | | ประกาศ 2026-10-02 |

หมายเหตุ: แหล่งข่าวรายงานว่า yield 10 ปีขึ้นไปเหนือ 5.34% กลางสัปดาห์ ซึ่งสูงสุดตั้งแต่ปี 2002 แล้วลดลงหลังตัวเลขจ้างงาน ([CNBC 10-01](https://www.cnbc.com/2026/10/01/us-treasury-bond-yield.html)) ตัวเลขวันศุกร์ที่ CNBC รายงาน (~5.18%) ไม่ตรงกับ ^TNX ใน pack (5.277%) แต่ [Trading Economics](https://tradingeconomics.com/united-states/government-bond-yield) รายงาน 5.26% วันที่ 10-05 (ลด 3bp จากวันก่อน) แปลว่าวันที่ 10-02 อยู่ราว 5.29% **ซึ่งสนับสนุนตัวเลขของ pack** มากกว่าของ CNBC

**[ความเห็น] Regime คือ "late-cycle hawkish tightening ขณะที่ตลาดแรงงานเริ่มแตก"** Fed ขึ้นดอกเบี้ยเพราะเงินเฟ้อยังสูงและลงทุนแรง พันธบัตรระยะยาวถูกเทขาย (bear steepening) real yield ขึ้นไปเกือบ 3% ดอลลาร์แข็ง credit spread เริ่มกว้าง แต่ payrolls +29k บอกว่าเศรษฐกิจจริงเริ่มอ่อน

**[ความเห็น] ผลต่อแต่ละกลุ่ม** อ่านจาก beta ใน pack (`beta_tnx_1y`, `beta_dxy_1y`):
- **ได้เปรียบ:** ธุรกิจที่กำไรโตแรงจาก driver ของตัวเองและไวต่อ yield น้อย เช่น semis (beta TNX ของ SMH −0.04 แทบเป็นศูนย์) และ internet/software ที่มีกำไรจริง (beta TNX ราว −0.13 ถึง −0.14)
- **เสียเปรียบ:** กลุ่มที่ไวต่อดอกเบี้ย เช่น homebuilders (ITB −0.81, XHB −0.74) และ biotech เล็ก (XBI −0.40) กับกลุ่มที่ไวต่อดอลลาร์ เช่น gold/silver miners (beta DXY −4.7 ถึง −4.8) และ copper (COPX −3.86) ใน pack กลุ่มเหล่านี้ส่วนใหญ่อยู่ใต้ SMA200 แล้ว
- **ทำไมเงินอาจกำลังไหลเข้าเงียบๆ:** software เพิ่งผ่านช่วง "SaaSpocalypse" ต้นปี (IGV −24% ใน Q1) analyst ยังแบ่งฝ่าย แต่รายได้ยังโตเลขสองหลักและบางตัวถูกลงมาก (ADBE fwd P/E 8.6, INTU 10.4) ส่วน internet ขนาดใหญ่ได้ revision ขึ้นกว้างที่สุดนอกกลุ่ม semis

**[ความเห็น] วัฏจักร:** ปลาย expansion ช่วงนี้ผู้นำมักเป็นหุ้นที่ earnings momentum มองเห็นได้ ไม่ใช่ cyclical หรือ small cap

---

## 2. ผลการจัดอันดับ [ความเห็น]

| Rank | ETF Ticker | ETF Name | Upside Potential | Suitable Holding Period | Key Catalyst |
| ---- | ---------- | -------- | ---------------- | ----------------------- | ------------ |
| 1 | SMH | VanEck Semiconductor ETF | +10% ถึง +30% ใน 6–12 เดือน | 6–12 เดือน | TSMC Q3 (2026-10-15), NVDA Q3 FY27 (2026-11-17, guide $108B ±2%) |
| 2 | FDN | First Trust Dow Jones Internet Index Fund | +10% ถึง +20% ใน 6–12 เดือน | 6–12 เดือน | GOOGL/META/MSFT (2026-10-28), AMZN (2026-10-29) |
| 3 | IGV | iShares Expanded Tech-Software Sector ETF | +12% ถึง +25% ใน 6–12 เดือน | 3–12 เดือน | NOW และ MSFT (2026-10-28), PLTR (~2026-11-09) |

**วิธีคำนวณ upside [ความเห็น]:** ใช้ consensus revenue growth ปีหน้า (`est_rev_growth_1y`, ทั้ง lookthru และ median) เป็นตัวแทนการโตของ earnings คูณกับ forward P/E ตามสองสมมติฐาน (P/E คงที่ และ P/E หดลง) แล้วเทียบกับแนวต้านจาก swing pivot จริง upside นับจากราคาปิด 2026-10-02 ตัวเลขนี้ไม่ใช่ราคาเป้าหมายของ analyst

**กฎ stop ที่ใช้เหมือนกันทั้งสามตัว:** stop = ขอบล่างของโซนเข้า − 2 × ATR14

**ที่มาของตัวเลือก:** ทั้งสามตัวที่เลือก (SMH, FDN, IGV) และตัวสำรอง IBB มาจาก watchlist 74 กองทุนใน `config/watchlist.yaml` ตัวเดียวที่ค้นจากนอก watchlist แล้วตรวจจริงคือ **DRAM** (Roundhill Memory ETF) และตัดออก (เหตุผลอยู่ใน Rank 1) **ยังไม่ได้เทียบกับ benchmark ที่กว้างกว่า** ได้แก่ XLK สำหรับ SMH/IGV, และ XLC หรือ QQQ สำหรับ FDN ใน pack ใช้ XLK/XLC เป็นแค่ตัวอ้างอิงของ RS เท่านั้น ไม่ได้ดึง fundamentals ของ benchmark เหล่านี้มาเทียบ

**Correlation ของ 3 ตัวที่เลือก** (daily returns 252 วันถึง 2026-10-02, คำนวณจาก yfinance):

|  | SMH | FDN | IGV |
|---|---|---|---|
| SMH | 1.00 | 0.41 | 0.20 |
| FDN | 0.41 | 1.00 | 0.79 |
| IGV | 0.20 | 0.79 | 1.00 |

ไม่มีคู่ไหนเกิน 0.9 คู่ FDN–IGV ที่ 0.79 สูงที่สุด ถือหุ้นซ้ำกันบางส่วน (CRM, ORCL รวมกันราว 10% ของ FDN) แต่ driver ต่างกัน FDN คือโฆษณา/e-commerce/networking ส่วน IGV คือ enterprise seat และ consumption **ข้อควรระวัง:** ถ้า Nasdaq ทั้งตลาดเทขายแรง correlation ทั้งสามจะพุ่งขึ้นพร้อมกัน ทั้งสามตัวเป็น US growth equity ที่ beta DXY ติดลบ เป็นความเสี่ยงร่วมที่ต้องยอมรับ

**ทางเลือกสำหรับ rank 3 ถ้าต้องการ bet ที่ต่างออกไปจริงๆ:** IBB (correlation กับทั้งสามตัว 0.17–0.30) แลกกับการเติบโตที่ต่ำกว่า ดูหัวข้อ 6

---

## Rank 1: VanEck Semiconductor ETF (SMH)

**Sub-sector:** ห่วงโซ่ AI compute ได้แก่ GPU, custom silicon, foundry, memory, เครื่องจักรผลิตชิป เป็น **industry benchmark แบบ cap-weighted ไม่ใช่ niche** NVDA 22.6%, top-3 38.4%
ตัวที่เทียบแล้วไม่เลือก:
- **SOXX** (corr 0.99 จึงเป็น bet เดียวกัน) forward growth ต่ำกว่า (est rev 1y lookthru 0.367 vs 0.433) และถือ MU 8.9% กับ INTC 5.1% ที่ยังขาดทุน เหมาะกับคนที่อยากจำกัด NVDA ไว้ราว 9% ข้อดีของ SOXX คือ OBV 63d +0.10 ดีกว่า SMH
- **SOXQ** ค่าธรรมเนียมถูกสุด 0.19% แต่สภาพคล่องราว $111M/วัน เทียบกับ SMH $3.77B/วัน
- **XSD** (equal-weight) rev lookthru +12.4% เท่านั้น coverage 29%
- **AIS** (corr 0.95) rev +85.6% และ revision breadth 100% แต่ fee 0.75%, AUM $0.95B และหนักไปทาง memory
- **IGPT** (corr 0.94) fee 0.57%, $16M/วัน
- **DRAM** (Roundhill Memory, corr 0.87) เป็นตัวที่ pure ที่สุดสำหรับธีม memory แต่ไม่เลือกเพราะ:
  1. ดึงเงินเข้า $26B ภายใน 6 เดือนหลังเปิด 2026-04-02 ถือเป็น crowding warning
  2. ประวัติราคาไม่ถึง 200 วัน จึงทดสอบ veto ด้วย SMA200 ไม่ได้
  3. มีเงินสด/T-bill ราว 12% บ่งว่าใช้ swap และ yfinance แสดง holdings แค่ 4 ตัว
  4. หุ้นหลักซื้อขายที่ P/E แบบ peak-cycle (ดูด้านล่าง)
- **GRID / DTCR** corr 0.86 / 0.84 กับ SMH จึงเป็น AI capex bet เดียวกัน DTCR earnings lookthru −22% และ revision ลง 58%

**Current Price:** $630.60 (ปิด 2026-10-02, yfinance ตรงกับ pack, ยังไม่ cross-check Massive) AUM $67.8B, fee 0.35%

**Business Demand & Fundamental Drivers (ข้อเท็จจริงจาก `fundamentals.csv` ครอบคลุม 71.7% ของน้ำหนักกองทุน):**
- Revenue growth lookthru **+81.7%** (median +37.8%) Earnings growth lookthru **+134%** (median +103%)
- ROE lookthru **48%** กำไรครบ 100% ของส่วนที่ครอบคลุม (`profitable_weight` 0.717 / covered 0.717)
- Consensus revenue ปีหน้า **+43.3%** lookthru (+31% median)
- Revision breadth: น้ำหนัก **91.5%** มี EPS ปีหน้าสูงกว่า 90 วันก่อน (median +16%) ใน 30 วัน revision ขึ้น 129 ครั้ง ลง 30 ครั้ง
- บริษัทที่ขับเคลื่อน:
  - **NVDA**: rev +106% y/y, consensus ปีหน้า +67%, EPS estimate จาก 12.71 เป็น 15.80 ใน 90 วัน (ขึ้น 46/ลง 0 ใน 30 วัน), guide Q3 FY27 $108B ±2%
  - **TSM**: rev +36%, guide Q3 $44.6–45.8B, GM 65–67%
  - **AVGO**: rev +85.5%, ปีหน้า +64%
  - **AMD**: rev +50%, ปีหน้า +73.5%
  - **MU**: Q4 FY26 รายได้สถิติใหม่ $54.2B (+379% y/y, ประกาศ 2026-09-30) ผู้บริหารบอก supply ตึงถึง FY27–28

**Thesis [ความเห็น]:** ในบรรดา 74 กองทุน demand ของ AI compute เป็นตัวที่จริงที่สุด โตเร็วที่สุด และ revision กว้างที่สุด ที่สำคัญคือมันรอด regime ปัจจุบันได้ beta ต่อ yield 10 ปี −0.04 (แทบเป็นศูนย์) ขณะที่กลุ่มอื่นถูก yield กด
Catalyst ตามลำดับ:
1. CPI 2026-10-14
2. TSMC Q3 2026-10-15 (เป็นตัวยืนยัน capex ของทั้งห่วงโซ่)
3. FOMC 2026-10-28 (ตลาด price ว่าคงดอกเบี้ยหลัง payrolls อ่อน)
4. NVDA 2026-11-17

**Valuation Context [ความเห็น: ราคาสมเหตุสมผล ไม่ถูก]:**
- Forward P/E **median 26.6x**, harmonic weighted 16.8x ตัว weighted ถูก MU (5.2x) และ SK hynix (3.9x ใน AIS/IGPT) ดึงลง จึงยึด median เป็นหลัก
- fwd/trail P/E 0.476 (coverage 100%) แปลว่าตลาดคาดว่า earnings จะยังโตต่อ
- **คำเตือน:** P/E หลักเดียวของ memory ไม่ได้แปลว่าถูก MU consensus revenue ลดจาก +106% ปีนี้เหลือ +14% ปีหน้า นี่คือลักษณะของราคาที่ตลาดตีเป็น peak earnings ในส่วนที่ cyclical ที่สุดของ semis
- เป็นตัวเลข roll-up จาก top-10 holdings ที่ผู้เขียนคำนวณเอง ไม่ใช่ multiple จาก vendor

**Technical Edge (ข้อเท็จจริงจาก `facts.csv`):**
- Golden cross ตั้งแต่ 2025-06-30 (317 วันทำการ) ราคาอยู่เหนือ SMA200 (499.48) **+26.3%** ต่ำกว่า 52w high −5.7%
- RSI 68.6 ตึงระยะสั้น +8% เหนือ SMA20 (584.15)
- Volume: OBV 10d/21d **+0.43/+0.48** (เดือนล่าสุดมีแรงซื้อจริง) แต่ OBV 63d −0.025 และ CMF60 −0.04 แปลว่าการพักฐานช่วง Q3 มีแรงขายแฝง **ยังไม่ถึงขั้น veto** แต่ต้องจับตา
- RRG: leading
- **[ความเห็น] จุดเข้า:** รอย่อเข้าโซน **$567–590** (pivot 566.83 + SMA50 569.85 + SMA20 584) ไม่ไล่ราคาที่ RSI ~69
- **Stop:** ปิดต่ำกว่า **$535** (567 − 2 × ATR14 15.3 อยู่ใต้ pivot cluster 537.7–540.8 พอดี)
- แนวต้าน: 642.77 / 659.74 / 671.83

**Risk Factors:**
- หุ้นตัวเดียวถือ 22.6% (NVDA)
- Memory cycle พลิก (MU/SK hynix ราว 10–15% ของกองทุน)
- ความเสี่ยงไต้หวัน/ภูมิรัฐศาสตร์ (TSM 9.7%)
- Export control
- AI capex ของ hyperscaler ชะลอ
- ค่าเงินดอลลาร์ (beta DXY −1.07)
- **Invalidation (ข้อใดข้อหนึ่ง):**
  - ปิดต่ำกว่า SMA200 (~$500 และยังขยับขึ้น)
  - TSMC 2026-10-15 หั่น guide/capex
  - NVDA 2026-11-17 guide ไตรมาสถัดไปต่ำกว่า consensus
  - CPI 2026-10-14 ร้อนจน FOMC 2026-10-28 ขึ้นดอกเบี้ยอีกและ 10Y ทะลุ 5.5%

---

## Rank 2: First Trust Dow Jones Internet Index Fund (FDN)

**Sub-sector:** US internet platforms ได้แก่ e-commerce, โฆษณาดิจิทัล, cloud, networking สำหรับ AI (ANET, CSCO), travel (BKNG), streaming (NFLX) เป็น **industry fund ขนาดกลาง ไม่ใช่ niche** top-1 9.8% (AMZN), top-3 26.2%
ตัวที่เทียบแล้วไม่เลือก:
- **SOCL**: death cross 154 วัน, revision ลง 57%
- **SKYY**: fwd P/E 29x, ลงไปอยู่ RRG weakening
- **CIBR/BUG**: แพง ดู Rank 3
- **IGV**: เลือกเป็น Rank 3 แยกต่างหาก

**Current Price:** $291.75 (ปิด 2026-10-02, ยังไม่ cross-check Massive) AUM $5.4B, fee 0.49%, สภาพคล่อง $49.8M/วัน

**Business Demand & Fundamental Drivers (coverage 59.8%):**
- Revenue lookthru **+18.4%** (median +21.9%)
- Earnings lookthru +74% แต่ตัวเลขนี้ถูกดันด้วยรายการครั้งเดียว (GOOGL +294%, AMZN +242%) ให้อ่าน **median +54.5%**
- ROE lookthru **27.5%** และ ~93% ของส่วนที่ครอบคลุมมีกำไร
- Consensus revenue ปีหน้า **+16.1%** lookthru / +17.5% median
- **Revision breadth 78%** ขึ้น ดีที่สุดในกลุ่มนอก semis (30 วัน: ขึ้น 124/ลง 33)
- บริษัทที่ขับเคลื่อน:
  - **AMZN**: rev +19.6%, EPS est จาก 9.99 เป็น 10.51
  - **ANET**: rev +37.7%, ปีหน้า +28.6%, EPS est +17% ใน 90 วัน
  - **ORCL**: rev +29.6%, ปีหน้า +45.6%
  - **GOOGL**: rev +24%
  - **META**: rev +28% แต่ EPS est ลดเล็กน้อย 34.98 → 34.07 จากภาระ capex

**Thesis [ความเห็น]:** เป็นธุรกิจที่ได้ประโยชน์จาก AI ฝั่งรายได้ (โฆษณา, cloud, networking) ในราคาที่ถูกกว่า semis มาก correlation กับ SMH 0.41 จึงเป็น bet ที่ต่างกันจริง Catalyst ชัดเจนและกระจุกอยู่ในสัปดาห์เดียว: GOOGL, META, MSFT วันที่ 2026-10-28 และ AMZN วันที่ 2026-10-29 (บางวันยังไม่ยืนยันจากบริษัท) ตรงกับวันประกาศ FOMC

**Valuation Context [ความเห็น: ถูกกว่าเพื่อนในกลุ่ม growth]:** forward P/E **20.3x weighted / 20.4x median** (สองค่าใกล้กัน ไม่มีตัวไหนบิดเบือน), fwd/trail 0.80, EV/EBITDA 18.8x เทียบกับ IGV 24.8x, CIBR 42.8x, SMH median 26.6x เป็น roll-up จาก top-10 holdings

**Technical Edge:**
- Golden cross 2026-06-15 (76 วันทำการ) เหนือ SMA200 (266.05) **+9.7%** ห่าง 252d high แค่ −1.7% RSI 53.7 ยังไม่ตึง
- OBV 63d **+0.12**, OBV 10d +0.18 แต่ CMF20 −0.13 (ระยะสั้นมีแรงขายบ้าง) RRG: leading, RS 12m +0.095
- **[ความเห็น] จุดเข้า:** **$283.5–287** (pivot cluster 283.55–286.93 + SMA50 286.65)
- **Stop:** ปิดต่ำกว่า **$275** (283.5 − 2 × ATR14 4.41)
- แนวต้าน 293.66–297.59 แล้ว 299.00

**Risk Factors:**
- Payrolls +29k ส่งสัญญาณผู้บริโภคชะลอ กระทบ retail ของ AMZN, travel ของ BKNG และงบโฆษณา
- Capex ของ META/GOOGL กดกำไร
- Regulation/antitrust
- **Invalidation:**
  - ปิดต่ำกว่า SMA200 (~$266)
  - AMZN/GOOGL/META 2026-10-28/29 ลด revenue guide หรือส่งสัญญาณงบโฆษณาชะลอ
  - CMF20 ติดลบต่อเนื่องจน OBV 63d กลับเป็นลบ

---

## Rank 3: iShares Expanded Tech-Software Sector ETF (IGV)

**Sub-sector:** application และ systems software ได้แก่ PLTR, MSFT, ORCL, CRM, NOW, ADBE, INTU และ cyber (PANW, CRWD, FTNT ราว 20%) เป็น **industry benchmark ของ software ไม่ใช่ niche** top-1 10.3% (PLTR), top-3 29.2%
ตัวที่เทียบแล้วไม่เลือก:
- **CIBR** (corr 0.87 กับ IGV) fwd P/E 42.8x weighted / 48.1x median อยู่ที่ 52w high และเหนือ SMA200 +31% trailing P/E ของ PANW/CRWD ราว 1,008x/4,500x การเติบโตปีหน้า (+16.4%) ไม่ได้ดีกว่า IGV (+17.9%) แต่แพงเกือบสองเท่า ส่วน IGV ถือ PANW/CRWD/FTNT อยู่แล้ว
- **BUG**: ROE lookthru 2.5%, fwd P/E 46x
- **WCLD**: coverage 17%
- **SKYY**: corr ใกล้กัน, fwd P/E 29x

**Current Price:** $108.43 (ปิด 2026-10-02, ยังไม่ cross-check Massive) AUM $15.7B, fee 0.38%, สภาพคล่อง $892M/วัน

**Business Demand & Fundamental Drivers (coverage 63.6%):**
- Revenue lookthru **+18.7%** (median +24.8%) Earnings lookthru +35.6% (median +37.8%) ROE lookthru 25.8%
- **มีกำไร 100%** ของส่วนที่ครอบคลุม
- Consensus revenue ปีหน้า **+17.9%** lookthru / +16.6% median Revision breadth 61% ขึ้น (30 วัน: ขึ้น 156/ลง 77) **analyst ยังแบ่งฝ่าย** ซึ่งเป็นทั้งความเสี่ยงและที่มาของโอกาส
- บริษัทที่ขับเคลื่อน:
  - **PLTR**: rev +92.8%, ปีหน้า +49.7% แต่ fwd P/E 80x
  - **MSFT**: rev +17.7%, ปีหน้า +19.5%
  - **ORCL**: ปีหน้า +45.6%
  - **NOW**: rev +24%
  - **ADBE / INTU**: ถูกขายจนเหลือ fwd P/E 8.6x / 10.4x INTU มี EPS est ลด 30.9 → 27.1 เป็นจุดอ่อนจริง

**Thesis [ความเห็น]:** contrarian: IGV ร่วง 24% ใน Q1 2026 จากความกลัวว่า AI จะมาแทน SaaS ตั้งแต่นั้นรีบาวด์ +40% จากจุดต่ำเดือนเมษา แต่ 12 เดือนยัง −5.8% และ RS 12m −0.33 ขณะที่ข้อมูลพื้นฐานไม่ได้พัง (รายได้โต 18–25%, มีกำไรครบ) correlation กับ SMH แค่ 0.20 จึงเป็น bet ที่ต่างจาก Rank 1 ที่สุด Catalyst: NOW และ MSFT วันที่ 2026-10-28 (NOW ยังไม่ยืนยัน), PLTR ~2026-11-09 (ยังไม่ยืนยัน)

**Valuation Context [ความเห็น: ราคาสมเหตุสมผล ถูกกว่า cyber ชัดเจน]:** forward P/E **24.8x weighted / 24.4x median**, fwd/trail 0.59 (coverage 100%), EV/EBITDA 30x เป็น roll-up จาก top-10 holdings

**Technical Edge และการตรวจ veto:**
- Golden cross **2026-08-18 (32 วันทำการ เป็น trend ที่เพิ่งเริ่ม)** เหนือ SMA200 (93.60) +15.8% ห่าง 252d high −7.4% RSI 59
- **การตรวจ veto ด้าน relative strength:** RS 12m −0.33 ติดลบชัดเจน และ RRG อยู่ quadrant lagging (เทียบกับ XLK ที่ semis หนัก) แต่ **RS 3m พลิกเป็น +0.05** และ trend ราคาเพิ่ง golden cross จึงตีความว่า RS ที่ติดลบคือ setup ของการฟื้นตัว ไม่ใช่ trend ที่พัง **ไม่ veto** แต่ถ้า RS 3m กลับติดลบให้ตัดออก
- OBV 63d +0.04 (บวกเล็กน้อย), OBV 21d −0.16, CMF10 +0.21 volume ยืนยันแค่บางส่วน
- Flow (search snippet ปะปนหลายแหล่ง ยังไม่ยืนยัน): 1 เดือนถึงกลาง ก.ย. **−$532M** จากนั้นวันที่ 2026-09-22 **+$374.5M**
- **[ความเห็น] จุดเข้า:** **$100.6–103.6** (pivot cluster 100.59–103.57 + SMA50 102.98)
- **Stop:** ปิดต่ำกว่า **$95.7** (100.6 − 2 × ATR14 2.43 ยังอยู่เหนือ SMA200 93.6)
- แนวต้าน 110.57 แล้ว 117.76

**Risk Factors:**
- ความเสี่ยงที่ AI disruption จะเป็นเรื่องจริง (revision breadth แค่ 61%)
- PLTR ที่ 80x ถือ 10% ของกองทุน
- Software เป็น long-duration asset ที่ไวต่อ real yield 2.9%
- **Invalidation:**
  - ปิดต่ำกว่า SMA200 (~$93.6) จะทำให้ golden cross ล้มเหลว
  - NOW/MSFT 2026-10-28 ลด guide ของ subscription/cloud
  - 10Y ทะลุ 5.5% หลัง CPI 2026-10-14

---

## 3. ข้อจำกัด: สิ่งที่ตรวจสอบไม่ได้

1. **ราคายังไม่ cross-check กับ Massive** (ไม่มี MCP ใน session นี้) ทุกราคาเป็น close 2026-10-02 จาก yfinance ที่อาจช้า 1 session
2. **Fund flows**: ไม่มีแหล่งที่โค้ดดึงได้ ตัวเลข SMH/IGV มาจาก search snippet ซึ่งปะปนผู้ให้ข้อมูลและวันที่ ของ FDN หาไม่พบ
3. **Multiple ระดับ ETF จาก vendor**: ไม่มี ตัวเลข P/E ทั้งหมดเป็น roll-up ของ top-10 holdings ที่ผู้เขียนคำนวณเอง ครอบคลุม 60–72% ของกองทุน
4. **Earnings growth** ของ yfinance เป็นไตรมาสล่าสุดเทียบปีก่อน (ไม่ใช่ TTM) และรวม M&A/รายการครั้งเดียว (เห็นชัดที่ GOOGL, AMZN, MU)
5. **Estimates** มีแค่ consensus วันนี้เทียบ 90 วันก่อน ไม่มี price target หรือ rating
6. **วันประกาศงบ** ของ META, AMZN, NOW, PLTR บางแหล่งระบุว่ายังไม่ยืนยัน
7. **Yield 10 ปีวันศุกร์**: pack (5.277%) ไม่ตรงกับ CNBC (~5.18%)
8. **Correlation** คำนวณจาก 252 วันของ yfinance ด้วยสคริปต์ชั่วคราว ไม่ได้อยู่ใน pack ส่วน DRAM มีข้อมูลแค่ราว 125 วัน
9. **Valuation เทียบกับประวัติของ sub-sector เอง**: ทำไม่ได้ roll-up แบบ v2-harmonic เพิ่งเริ่มเมื่อ 2026-09-26 จึงมีประวัติแค่ไม่กี่สัปดาห์ (run ก่อนหน้านั้นเป็น v1-arithmetic ห้ามเทียบกัน) การบอกว่าถูกหรือแพงในรายงานนี้จึงเทียบกับกองทุนข้างเคียงเท่านั้น
10. **ไม่ได้เทียบกับ benchmark กว้าง** (XLK, XLC, QQQ) ด้วย fundamentals

---

## 4. โอกาสที่ asymmetric ที่สุด [ความเห็น]

คำนวณด้วยกฎเดียวกันทั้งสามตัว ได้แก่ stop = ขอบล่างโซนเข้า − 2 ATR และเป้า = ราคาปิด 10-02 × (1 + กลางช่วง upside) แสดงทั้งกรณีซื้อที่ราคาปัจจุบันและกรณีได้ราคาที่กลางโซนเข้า (ซึ่งยังไม่เกิด)

| | ราคาปิด 10-02 | กลางโซนเข้า | Stop | เป้า (กลางช่วง upside) | R/R จากราคาปัจจุบัน | R/R จากโซนเข้า |
|---|---|---|---|---|---|---|
| SMH | 630.60 | 578.5 | 535 (−15.2% / −7.5%) | 756.7 (+20%) | **1.3x** | 4.1x |
| FDN | 291.75 | 285.25 | 275 (−5.7% / −3.6%) | 335.5 (+15%) | **2.6x** | **4.9x** |
| IGV | 108.43 | 102.1 | 95.7 (−11.7% / −6.3%) | 128.5 (+18.5%) | **1.6x** | 4.1x |

**คำตอบคือ FDN** ซึ่ง asymmetric ที่สุดทั้งสองกรณี
- **อะไรป้องกัน downside:** valuation ต่ำสุดในสามตัว (forward P/E 20.3x weighted ≈ 20.4x median จึงไม่มีหุ้นตัวไหนบิดเบือน) ความผันผวนต่ำสุด (ann vol 1y 20.9%, max DD 1y −20.9% เทียบกับ SMH 39.9%/−24.6% และ IGV 31.9%/−36.2%) และ pivot cluster 283.5–287 อยู่ห่างราคาเพียง ~2% ทำให้ stop อยู่ใกล้และชัด
- **อะไรขับ upside:** revision breadth 78% ซึ่งกว้างที่สุดนอก semis และ catalyst กระจุกในสัปดาห์เดียว (GOOGL/META/MSFT 10-28, AMZN 10-29)
- **ข้อแลก:** upside ต่ำสุดในสามตัว (+10–20%) และราคาอยู่ใกล้ high แล้ว
- SMH มี demand แข็งที่สุด แต่หลังวิ่ง +15% ใน 1 เดือน (RSI 69) R/R จากราคาปัจจุบันเหลือแค่ 1.3x ควรรอย่อเท่านั้น
- IGV มี upside แบบ contrarian สูงสุด แต่ราคายังห่างโซนเข้า ~6%

---

## 5. ตัวที่ตัดออก (สรุป)

- **COPX** (copper miners): ตกเพราะข้อเท็จจริงสามข้อ beta DXY −3.86 ขณะดอลลาร์แข็งขึ้น +3.2/1m, ทองแดงต่ำกว่าสถิติ $6.89 (2026-09-09) แค่ราว 4% อยู่ราว percentile 99 ของช่วงหลายปี และ consensus revenue ปีหน้า **+1.7%** เท่านั้น
- **Gold/Silver miners (GDXJ, SIL, SILJ):** revision ลง 87–100% ของน้ำหนัก, ทอง −7.7%/1m, beta DXY −4.7 ทุกตัวอยู่ใต้ SMA200
- **Defense (ITA, XAR, PPA, SHLD):** fundamental พอใช้ได้ (revision ขึ้น ~79%) แต่ technical veto: ใต้ SMA200 −9% ถึง −13%, PPA death cross 5 วัน, XAR 11 วัน, RSI 26–30
- **Uranium (URA, URNM, URNJ, NLR):** ทุกตัวอยู่ใต้ SMA200 −17% ถึง −27% และมี death cross
- **XBI:** มีกำไรแค่ 1.4% ของน้ำหนัก coverage 15.6%
- **Homebuilders (ITB, XHB):** beta TNX −0.74 ถึง −0.81 ใน regime ที่ yield ขึ้น และ revision ลง 92% (ITB)

## 6. ตัวสำรอง: ถ้าต้องการ bet ที่ไม่ใช่ tech

**IBB** (large-cap biotech): correlation กับ SMH/FDN/IGV แค่ 0.27/0.30/0.17, forward P/E 17.8x (median 17.6x), fwd/trail 0.70, golden cross 278 วัน, เหนือ SMA200 +13.4%, RSI 47 (พักฐานแล้ว) ข้อเสียคือ consensus revenue ปีหน้าแค่ **+9.3%**, มีกำไรราว 65% ของส่วนที่ครอบคลุม และ beta TNX −0.34 (ถ้า yield ยังขึ้นจะเจ็บ แต่ถ้า yield กลับลงหลัง payrolls อ่อนจะได้ประโยชน์) จึงอยู่ต่ำกว่า IGV ตามเกณฑ์ growth ที่ prompt กำหนด

---

## Sources

- Evidence pack: `analysis/runs/2026-10-05/` (facts.csv, fundamentals.csv, constituents.csv, macro.csv, run_meta.json)
- Fed: [CNBC 2026-09-16](https://www.cnbc.com/2026/09/16/fed-rate-decision-september-2026.html), [Chase](https://www.chase.com/personal/investments/learning-and-insights/article/federal-reserve-raises-rates-officials-signal-one-more-hike-in-2026)
- Yields: [CNBC 2026-10-01](https://www.cnbc.com/2026/10/01/us-treasury-bond-yield.html), [Trading Economics](https://tradingeconomics.com/united-states/government-bond-yield)
- Jobs: [CNBC 2026-10-02](https://www.cnbc.com/2026/10/02/jobs-report-september-2026.html), [Yahoo Finance](https://finance.yahoo.com/economy/articles/september-2026-jobs-report-payrolls-123334753.html)
- Calendar: [Fed FOMC calendar](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm), [fedratecalc Oct 2026](https://fedratecalc.com/us-economic-calendar/october-2026/)
- Micron: [CNBC 2026-09-30](https://www.cnbc.com/2026/09/30/micron-mu-q4-earnings-report-2026.html), [Investing.com transcript](https://www.investing.com/news/transcripts/earnings-call-transcript-micron-tops-q4-2026-estimates-as-demand-stays-hot-93CH-4925992)
- TSMC: [TSMC IR Q3 2026](https://investor.tsmc.com/english/quarterly-results/2026/q3)
- NVDA: [Wall Street Horizon](https://www.wallstreethorizon.com/nvidia-earnings-calendar), [NVDA Q2 FY27 8-K](https://www.sec.gov/Archives/edgar/data/0001045810/000104581026000073/q2fy27pr.htm)
- Big tech dates: [Wall Street Horizon GOOGL](https://www.wallstreethorizon.com/alphabet-earnings-calendar), [days.to AMZN](https://days.to/when-is/amazon-earnings), [MarketBeat NOW](https://www.marketbeat.com/stocks/NYSE/NOW/earnings/), [MarketBeat PLTR](https://www.marketbeat.com/stocks/NASDAQ/PLTR/earnings/)
- Software: [24/7 Wall St.](https://247wallst.com/personal-finance/2026/07/06/ai-crushed-software-stocks-igv-is-betting-the-saaspocalypse-is-overblown/), [Yahoo Finance](https://finance.yahoo.com/markets/stocks/articles/3-software-etfs-buy-saaspocalypse-123300355.html)
- Flows (snippet): [etfchannel SMH](https://m.etfchannel.com/article/202606/smh-draws-1-3-billion-in-etf-inflows-as-semiconductor-stocks-advance-SMH06172026inflow.htm/), [etf.com IGV](https://www.etf.com/sections/weekly-etf-flows/etf-inflows-hit-37b-slv-igv-draw-buyers-ibit-sees-outflows)
- DRAM: [Morningstar](https://www.morningstar.com/funds/memory-etf-has-been-hit-with-investors-they-shouldnt-forget-fundamentals), [Motley Fool](https://www.fool.com/investing/2026/05/27/dram-etf-seeing-surge-inflows-too-late-buy/)
- Copper: [Investing News](https://investingnews.com/daily/resource-investing/base-metals-investing/copper-investing/highest-price-for-copper/)
