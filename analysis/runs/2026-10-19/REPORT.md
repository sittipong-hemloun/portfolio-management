# CIO Sub-sector ETF Brief: 2026-10-19

> **ไม่ใช่คำแนะนำการลงทุน** รายงานนี้เป็นงานวิจัยทั่วไป ผู้เขียน (Claude) ไม่ใช่ที่ปรึกษาการลงทุนที่ได้รับใบอนุญาต
> รายงานไม่ได้ดูพอร์ตที่ถือจริง (`config/holdings.yaml`) และไม่ได้กำหนดขนาด position การตัดสินใจและความเสี่ยงเป็นของผู้อ่าน

**ที่มาของหลักฐาน:** evidence pack `analysis/runs/2026-10-19/` (generated 2026-10-18T21:07 UTC, git `827051d`, `git_dirty: false`, `facts_method` v3, `rollup_method` v2-harmonic)
และ adhoc pack `analysis/runs/adhoc/2026-10-19_XLK-QQQ-XLE+2_b55deb7c/` (XLK, QQQ, XLE, XOP, DRAM ซึ่งอยู่นอก watchlist)
ราคา ETF ทั้งหมดเป็น **ราคาปิด 2026-10-16 (ศุกร์)** วันนี้เป็นวันจันทร์ และตลาดสหรัฐยังไม่เปิด
**ยังไม่ได้ cross-check ราคากับแหล่งที่สอง** session นี้ไม่มี MCP ของ Massive และ FMP ส่วน TradingView ต่อ CDP ไม่ได้ (ยังไม่ได้เปิดแอป) ราคาในรายงานจึงมาจาก yfinance แหล่งเดียว

**นิยาม:** *ข้อเท็จจริง* = ตัวเลขที่วัดได้และมีวันที่กำกับ / *ความเห็น* = การเรียกชื่อ regime, การจัดอันดับ, upside, คำว่าถูก/แพง ในรายงานติดป้าย **[ความเห็น]** ไว้ทุกจุด

---

## 1. ภาพรวมตลาด

**ข้อเท็จจริง (แต่ละตัวเลขมีวันที่ของตัวเอง):**

| ตัวชี้วัด | ค่า | เปลี่ยนแปลง | as-of | แหล่ง |
|---|---|---|---|---|
| Fed funds (DFF) | 3.88% (เป้า 3.75–4.00% หลังขึ้นดอกเบี้ย 25bp เมื่อ 2026-09-16) | +25bp/3m | 2026-10-15 | pack (FRED) |
| FOMC ครั้งถัดไป | 2026-10-27/28 (ประกาศผล 28 ต.ค. 14:00 ET) โอกาสขึ้นดอกเบี้ย 17% ในรอบนี้ และ 89% ภายในธันวาคม | | 2026-10-16 | CME FedWatch ผ่าน Yahoo/Investopedia |
| CPI ก.ย. | headline 3.7% y/y (คาด 3.6%), core 2.6% | ประกาศ 2026-10-14 | | Portfolio Terminal, Forex Fundamentals (**ยังไม่ได้ตรวจกับ BLS**) |
| PPI ก.ย. | +1.3% m/m | ประกาศ 2026-10-15 | | Portfolio Terminal (**ยังไม่ได้ตรวจ**) |
| US 10Y (^TNX) | 5.098% | −14.6bp/1w, +15bp/1m, +50bp/3m | 2026-10-16 | pack |
| US 5Y / 30Y / 13w | 4.899% / 5.436% / 4.07% | 10Y−13w = +103bp | 2026-10-16 | pack |
| Real 10Y (10Y − T10YIE 2.35%) | 2.75% | | 2026-10-16 | pack |
| DXY | 101.84 | −0.37/1w, +1.62/1m | 2026-10-16 | pack |
| VIX | 19.99 (สูงสุดตั้งแต่ 2026-07-29) | +5.15/1w | 2026-10-16 | pack, Portfolio Terminal |
| HY OAS | 323bp | +12bp/1w, +55bp/1m | 2026-10-15 | pack (FRED) |
| St. Louis Fed Stress | −0.72 (ยังต่ำ) | | 2026-10-09 | pack (FRED) |
| WTI | $99.02 (CL=F ใน pack) / $101.35–101.41 (สัญญา Nov ตามข่าว) | +$7.17/1w | 2026-10-16 | pack / Yahoo, Portfolio Terminal |
| Gold | $4,181.1 | −$218.6/1m | 2026-10-16 | pack |
| Copper | $6.574/lb | | 2026-10-16 | pack |

**สัปดาห์ที่จบ 2026-10-16** (Portfolio Terminal): SOX −11.41% (ลง 8 วันติด), Nasdaq −4.48%, S&P 500 −1.95%, Dow +0.67%
รายกลุ่ม: XLK −7.70%, XLP +5.02%, XLE +4.86%, XLV +3.45%
ตัวกระตุ้นที่ข่าวรายงาน:
- 2026-10-13: CEO ของ Broadcom เทียบการลงทุนใน AI กับการพนัน และมีข่าวว่า CXMT ของจีนพัฒนา DRAM สถาปัตยกรรมใหม่ได้ ([Crypto Briefing](https://cryptobriefing.com/dow-snaps-win-streak-chip-selloff/))
- Gartner ออกคาดการณ์เรื่องการด้อยค่าของโครงสร้างพื้นฐาน AI
- CoreWeave ร่วงเพราะกังวลเรื่องหนี้
- 2026-10-08 ถึง 10-16: มีรายงานเรือบรรทุกน้ำมันถูกโจมตีที่ช่องแคบ Hormuz ([ARA](https://en.ara.cat/international/attack-against-an-oil-tanker-in-qatar-after-iran-threatens-to-close-crude-oil-transit-through-hormuz_1_5873138.amp.html), [Yahoo 10-16](https://finance.yahoo.com/markets/stocks/articles/markets-news-oct-16-2026-103800633.html))

**ข้อเท็จจริงที่สำคัญที่สุดของรอบนี้:** semis ร่วงแรง แต่ตัวเลขธุรกิจล่าสุดกลับแข็งแรงที่สุดในรอบปี
- **TSMC Q3** (ประกาศ 2026-10-15): รายได้ $46.72B ซึ่ง +41.2% y/y และสูงกว่าขอบบนของ guidance ($45.8B) gross margin 66.4%
- **TSMC Q4 guide:** $52.3–54.3B คิดเป็น +58% y/y ที่ค่ากลาง และคาดทั้งปี 2026 โต ~44% ใน USD ([TSMC 6-K, SEC](https://www.sec.gov/Archives/edgar/data/0001046179/000104617926000726/a3q26e_withguidancexfinal.htm))
- **ใน pack:** estimate รายตัวของ top holdings ใน SMH ทรงตัวหรือขึ้นเล็กน้อยในสองสัปดาห์ (NVDA consensus รายได้ปีหน้า 67.0% → 68.2%, TSM 34.6% → 37.5%) แต่ราคา SMH ลง 14.4% (ตาราง §2)

**[ความเห็น] Regime คือ "late-cycle tightening แบบ stagflation-lite ที่มี energy supply shock ซ้อน"**
- Fed ขึ้นดอกเบี้ยไปแล้วและตลาดให้โอกาสขึ้นอีก 89% ภายในธันวาคม
- headline CPI 3.7% ถูกดันด้วยน้ำมันเป็นหลัก ขณะที่ core 2.6% ไม่ได้ร้อนมาก
- yield ระยะยาวยังสูงมาก (10Y 5.1%, real 2.75%) แต่ลดลงในสัปดาห์นี้เพราะเงินวิ่งเข้าที่ปลอดภัย
- credit spread กว้างขึ้นต่อเนื่อง แต่ระดับ stress ทั้งระบบยังต่ำ

**[ความเห็น] ผลต่อแต่ละกลุ่ม** อ่านจาก beta v3 ใน pack (ดู t-stat ก่อนเสมอ):

- **เสียเปรียบชัดเจน (|t| > 7):**
  - กลุ่มที่ไวต่อ yield: ITB (beta TNX −0.207, t −7.44) และ XHB (−0.186, t −7.07)
  - กลุ่มที่ใช้น้ำมันเป็นต้นทุน: JETS (beta WTI −0.288, t −7.74)
- **SMH ไวต่อน้ำมันจริง:** beta WTI −0.145 (t −2.98) แต่ไม่ไวต่อ yield: beta TNX −0.016 (t −0.36) คือ noise
- **IGV แทบไม่ไวต่อตัวแปร macro ทั้งสามตัว:** TNX t −1.27, WTI t −0.24, DXY t −1.60
- **พลังงานได้ประโยชน์ตรงๆ** (XLE beta WTI +0.216, t 7.81) แต่ consensus รายได้ปีหน้า **ติดลบ** (XLE −5.3%, XOP −9.3% แบบ lookthru) ตลาดจึงมองว่าเป็น shock ชั่วคราว ไม่ใช่ demand ที่ยั่งยืน

**[ความเห็น] ทำไมเงินอาจกำลังไหลเข้าเงียบๆ:** หลักฐานตรงยังไม่มี เพราะไม่มีข้อมูล fund flow (§7) สิ่งที่วัดได้คือความห่างระหว่างราคากับธุรกิจ
- semis: ราคาลง 14–16% ในสองสัปดาห์ แต่ revision breadth ยังสูงกว่า 85%
- software (IGV): ราคาลงแค่ 3.8% ในสองสัปดาห์ (SMH −14.4%) และ RRG อยู่ใน quadrant "leading"
- internet (FDN): OBV 63 วันยังเป็นบวก (+0.13) ขณะที่ราคาย่อ

**[ความเห็น] วัฏจักร:** ปลาย expansion ที่นโยบายตึงตัว ช่วงนี้ผู้นำมักเป็นธุรกิจที่ earnings momentum มองเห็นได้และมีงบดุลแข็ง ส่วน small cap และกลุ่มที่ไวต่อดอกเบี้ยมักเป็นผู้ตาม (Russell 2000 −3.05%/1w)

---

## 2. ผลการจัดอันดับ [ความเห็น]

| Rank | ETF Ticker | ETF Name | Upside Potential | Suitable Holding Period | Key Catalyst |
| ---- | ---------- | -------- | ---------------- | ----------------------- | ------------ |
| 1 | SMH | VanEck Semiconductor ETF | +10% ถึง +25% ใน 6–12 เดือน | 6–12 เดือน | hyperscaler capex ในงบ Q3 (MSFT/GOOGL/META ~2026-10-28, AMZN ~2026-10-29; ยังไม่ยืนยันวัน), NVDA Q3 FY27 (~2026-11-18; ยังไม่ยืนยัน) |
| 2 | IGV | iShares Expanded Tech-Software Sector ETF | +10% ถึง +20% ใน 6–12 เดือน | 3–12 เดือน | MSFT/NOW ปลาย ต.ค. (ยังไม่ยืนยันวัน), FOMC 2026-10-28 |
| 3 | FDN | First Trust Dow Jones Internet Index Fund | +6% ถึง +15% ใน 6–12 เดือน | 6–12 เดือน | META (~2026-10-28 ตามการประมาณ), GOOGL/AMZN ปลาย ต.ค. (ยังไม่ยืนยัน) |

**วิธีคิด upside [ความเห็น]:** ใช้ consensus รายได้ปีหน้า (`est_rev_growth_1y` ทั้ง lookthru และ median) เป็นตัวแทนการโตของกำไร แล้วตรวจกับแนวต้านจาก swing pivot และระยะถึงจุดสูงสุด 252 วัน นับจากราคาปิด 2026-10-16 ตัวเลขนี้ไม่ใช่ราคาเป้าหมายของ analyst

**กฎ stop เดียวกันทั้งสามตัว:** stop = ขอบล่างของโซนเข้า − 2 × ATR14

**ความเปลี่ยนแปลงจาก pack 2026-10-05 → 2026-10-19 (ข้อเท็จจริง; ราคาปิด 10-02 เทียบกับ 10-16, ทั้งสอง pack เป็น v2-harmonic):**

| ETF | ราคา | est_rev_growth_1y_lookthru | EPS revision breadth (up90) | fwd P/E (wt) |
|---|---|---|---|---|
| SMH | 630.60 → 539.79 (−14.4%) | 43.3% → 40.2% | 91.5% → 92.2% | 16.8 → 15.1 |
| IGV | 108.43 → 104.34 (−3.8%) | 17.9% → 22.5% | 60.6% → 62.8% | 24.8 → 27.9 |
| FDN | 291.75 → 283.90 (−2.7%) | 16.1% → 14.9% | 78.2% → 73.2% | 20.3 → 21.2 |

**⚠ คอลัมน์ est_rev_growth ระดับกองทุนเปลี่ยนเพราะองค์ประกอบ ไม่ใช่เพราะ analyst ปรับ:** ตรวจโดย join `constituents.csv` สอง pack ตาม symbol
- **SMH:** estimate รายตัวทรงตัวหรือขึ้น (NVDA 67.0% → 68.2%, TSM 34.6% → 37.5%, AMD 73.5% → 74.8%; EPS ปีหน้าของ TSM 21.9 → 23.4, ASML 51.7 → 55.9) ค่า lookthru ที่ลด 3pp มาจาก top holdings ที่เปลี่ยน (INTC, KLAC เข้า; ADI, LRCX ออก) และน้ำหนัก NVDA ที่ลดจาก 22.6% เป็น 19.3% ตามราคา
- **IGV:** estimate รายตัวแทบไม่ขยับ (ใช้น้ำหนักเดิม: 24.3% → 24.4%) ส่วนที่ขึ้น 4.6pp มาจากน้ำหนัก ORCL ที่เพิ่ม (5.3% → 6.9%) และ DDOG ที่เข้ามาแทน INTU
- **SKYY / XSD:** ที่กระโดดขึ้นก็เป็นเรื่ององค์ประกอบเหมือนกัน
- pack รันวันที่ 10-18 หลัง TSMC ประกาศงบ (10-15) consensus ของ yfinance บางส่วนอาจยังไม่สะท้อนตัวเลขนี้เต็มที่

**ที่มาของตัวเลือก:**
- SMH, IGV, FDN อยู่ใน watchlist 74 กองทุน
- ตัวที่อยู่นอก watchlist และดึงผ่าน pipeline ด้วยมาตรฐานหลักฐานเดียวกันคือ XLK, QQQ (benchmark กว้าง), XLE, XOP (พลังงาน) และ DRAM (memory) ทั้งห้าตัวไม่ติดอันดับ เหตุผลอยู่ในหัวข้อของแต่ละ rank

**Correlation ของ daily returns** (252 วันถึง 2026-10-16, yfinance):

| คู่ | ρ |
|---|---|
| SMH–IGV | **0.20** |
| SMH–FDN | 0.39 |
| IGV–FDN | 0.79 |
| (เทียบ) IGV–SKYY | 0.91 |
| (เทียบ) IGV–CIBR | 0.87 |
| (เทียบ) SMH–SOXX | 0.99 |
| (เทียบ) SMH–QQQ | 0.90 |
| (เทียบ) SMH–IGPT | 0.94 |
| (เทียบ) XLE กับทั้งสามตัว | −0.13 ถึง −0.24 |

ไม่มีคู่ไหนในสามตัวที่เลือกเกิน 0.9 แต่ IGV–FDN ที่ 0.79 ค่อนข้างสูง **[ความเห็น]** ยังถือเป็นสองเดิมพัน
- FDN ถือ **ผู้จ่าย** capex AI (META, AMZN, GOOGL)
- SMH ถือ **ผู้รับ** capex AI
- IGV ถือ **ผู้ขาย software** ให้ธุรกิจ

ถ้าตลาดลงโทษ capex AI ต่อ FDN อาจได้ FCF คืนมาบางส่วน ขณะที่ SMH เสีย

---

## Rank 1: VanEck Semiconductor ETF (SMH)

**Sub-sector:** semiconductors ที่เน้นผู้นำ AI compute และ foundry แบบ cap-weighted 25 ตัว (NVDA 19.3%, TSM 9.3%, AMD 5.5%, AVGO 5.3%, MU 4.9%) ถือเป็น **industry benchmark ที่กว้าง ไม่ใช่ niche**

ตัวที่เทียบแล้วไม่เลือก:
- **SOXX:** INTC 9.6% เป็นอันดับหนึ่ง ซึ่งขาดทุน (net margin −19.8%) และมี MU 7.9% profitable share ของส่วนที่ครอบคลุม 84% เทียบกับ SMH 93% และ ρ กับ SMH 0.99 คือเดิมพันเดียวกันแต่ถือของที่แย่กว่า
- **SOXQ:** คล้าย SOXX (profitable 92%) ไม่ได้เพิ่มอะไร
- **XSD:** equal-weight, profitable share 70%, fwd P/E median 31.2
- **DRAM:** narrower แต่ถือ Samsung 18.7% กับ SK Hynix 16.5% ซึ่ง fwd P/E ~3 (สัญญาณกำไร peak-cycle) โดนข่าว CXMT 2026-10-13 ตรงตัว ร่วง −18.8% ใน 1 สัปดาห์ และยังไม่มีประวัติพอคำนวณ SMA200
- **IGPT / AIS:** ชื่อเป็น "AI" แต่ของที่ถือหนักไปทาง memory (MU, SK Hynix, SNDK) และ IGPT มี ρ กับ SMH 0.94
- **QQQ / XLK:** กว้างกว่า, consensus โต 24% / 29%, QQQ มี ρ กับ SMH 0.90

**[ความเห็น]** SMH เป็นตัวแทนธีม AI compute ที่บริสุทธิ์ที่สุดโดยที่ไม่ต้องรับความเสี่ยง memory cycle เต็มๆ

**Current Price:** $539.79 (ปิด 2026-10-16, yfinance, **ยังไม่ได้ cross-check**) ค่าธรรมเนียม 0.35%/ปี, มูลค่าซื้อขายเฉลี่ย 20 วัน ~$4.5B/วัน

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, pack 2026-10-19, ครอบคลุม 67.4% ของน้ำหนักกองทุน)
- **รายได้ (lookthru):** +69.2% y/y (ครอบคลุม 79.5%, median +50.5%)
- **กำไร (lookthru):** +130% (median +128%)
- **Consensus รายได้ปีหน้า:** +40.2% lookthru (median +31.9%)
- **EPS revision breadth 90 วัน:** ขึ้น 92.2% / ลง 7.8% ของน้ำหนักที่มี coverage, median revision +12.2%; revision ใน 30 วัน: ขึ้น 82 ครั้ง / ลง 29 ครั้ง
- **Profitable share:** 93.1% ของส่วนที่ครอบคลุม
- **ROE lookthru:** 38.3%, median net margin 34.8%, gross margin (wt) 64.8%
- **ตัวขับเคลื่อน:** NVDA รายได้ +106%, consensus ปีหน้า +68%; TSM +51% และ guide Q4 +58% y/y; AVGO +86%; AMD +50%

**Thesis [ความเห็น]:**
- ราคาลง 14.4% ใน 2 สัปดาห์จาก "ความกลัว" สามเรื่อง: คำพูด CEO Broadcom, CXMT, และ Gartner/neocloud
- ตัวเลขที่ออกมาจริงในช่วงเดียวกัน (TSMC Q3 ชนะ guide และ Q4 guide +58%) ชี้ไปทางตรงข้าม estimate รายตัวของ NVDA, TSM, AMD, AVGO, ASML ทรงตัวหรือขึ้นเล็กน้อย ไม่ได้ถูกตัด (ค่าระดับกองทุนที่ลด 3pp เป็นเรื่ององค์ประกอบ ดู §2)
- นี่คือการ de-rate ไม่ใช่ธุรกิจเสื่อม
- **Catalyst ที่มีวันที่:**
  - งบ hyperscaler ปลายเดือนตุลาคม ซึ่งจะบอกตรงๆ ว่า capex ปี 2027 ยังขึ้นไหม (Meta ~2026-10-28 ตามการประมาณ, ที่เหลือยังไม่ยืนยันวัน)
  - NVDA ~2026-11-18 (ปฏิทินส่วนใหญ่ประมาณ, บริษัทยังไม่ยืนยัน)

**Valuation Context [ความเห็น: ไม่แพงเมื่อเทียบกับการโต]:**
- **ข้อเท็จจริง:** fwd P/E 15.1 (harmonic wt) / 23.4 (median), trailing median 40.4, fwd/trail 0.48 (ครอบคลุม 93%) คือตลาดคาดว่ากำไรโตเกือบเท่าตัว
- **เทียบ peer:** XLK fwd P/E 16.9 / 22.4 โตปีหน้า 29%, QQQ 15.6 / 22.3 โต 24%
- **ข้อควรระวัง:** ตัวเลขเป็น roll-up ของ top holdings (67% ของกองทุน) ไม่ใช่ multiple ของ vendor และ MU (fwd P/E 4.2) ดึงค่า harmonic ลง ค่า median 23.4 จึงสะท้อนกองทุนดีกว่า

**Technical Edge:** (ข้อเท็จจริง, 2026-10-16)
- **โครงสร้าง trend:** golden cross อายุ **327 วัน** ราคายังอยู่เหนือ SMA200 ($511.35) +5.6% แต่ต่ำกว่า SMA50 ($579.03)
- **Momentum:** RSI14 31.4 ห่างจากจุดสูงสุด 252 วัน −19.3% และ −10.5% ใน 1 สัปดาห์
- **⚠ Volume ขัดกับ thesis:** OBV 63 วัน −0.13 และ OBV 21 วัน −0.33 คือมีแรงขายจริง ไม่ใช่แค่ราคาลงเบาๆ
- **⚠ RS ขัดกับ thesis:** RRG อยู่ใน quadrant "lagging" และ RS 3 เดือนเทียบ XLK −7.6% สัญญาณเทคนิคตอนนี้จึงขัดกับฝั่งพื้นฐาน
- **ยังไม่ถึงเกณฑ์ veto:** ไม่มี death cross ใหม่ และราคายังไม่หลุด 200 วัน
- **แนวรับ** (swing pivot): 537.73 / 536.81 / 527.87 / 503.63 และ SMA200 511.35
- **แนวต้าน:** 573.21 / 580.57 / 592.01 / 600.37; ATR14 = 16.54

**[ความเห็น] โซนเข้า $503.6–540** ควรทยอยเข้าแทนการซื้อครั้งเดียว เพราะ OBV ยังไม่กลับตัว **stop = 503.63 − 2×16.54 = $470.55**

**Risk Factors:**
- Hyperscaler ตัด/ชะลอ capex ในงบปลาย ต.ค.
- CXMT/จีนกดราคา DRAM (กระทบ MU 4.9%)
- ข้อจำกัดการส่งออกชิปรอบใหม่
- น้ำมันพุ่งต่อ (beta WTI มีนัยสำคัญ)
- ความเสี่ยงไต้หวัน (TSM 9.3%)
- NVDA เป็นอันดับหนึ่ง 19.3%

**Invalidation:**
1. ราคาปิดต่ำกว่า **$470.55** (ซึ่งหลุด SMA200 ไปด้วย คือเข้าเงื่อนไข veto)
2. hyperscaler รายใหญ่ 2 ใน 4 ราย guide capex ปี 2027 ลดลง
3. EPS revision breadth (`est_eps_up90_1y_share`) ใน pack ถัดไปต่ำกว่า 70%

---

## Rank 2: iShares Expanded Tech-Software Sector ETF (IGV)

**Sub-sector:** application และ systems software ของสหรัฐแบบ cap-weighted ถือเป็น **industry benchmark ที่กว้าง** (PANW 9.7%, PLTR 9.0%, CRWD 8.9%, MSFT 8.5%, ORCL 6.9%)

ตัวที่เทียบแล้วไม่เลือก:
- **SKYY:** consensus +32.9% และ breadth 91.8% ดูดีกว่า แต่ค่า consensus นี้เพิ่มเป็นเท่าตัวจาก pack 10-05 (+16.3%) เพราะ holdings ใหม่เข้ามา (CRWV, DOCN, ORCL) ไม่ใช่เพราะ analyst ปรับ และครอบคลุมแค่ 36% ของกองทุน ถือ CoreWeave 3% ซึ่งเป็นตัวที่โดนข่าวหนี้ ค่าธรรมเนียม 0.60% และ ρ กับ IGV 0.91 คือเดิมพันเดียวกัน
- **WCLD:** fwd P/E median 48, median net margin 8.4%
- **CIBR / BUG:** fwd P/E 37 / 55 (wt) และ median net margin ของ BUG ติดลบ
- **XLK:** ไม่ใช่ software ล้วน

**Current Price:** $104.34 (ปิด 2026-10-16, yfinance, **ยังไม่ได้ cross-check**) ค่าธรรมเนียม 0.38%/ปี, มูลค่าซื้อขายเฉลี่ย 20 วัน ~$823M/วัน

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, ครอบคลุม 61.7% ของน้ำหนักกองทุน)
- **รายได้ (lookthru):** +22.0% (ครอบคลุม 100% ของส่วนที่ดึงได้, median +25.7%)
- **กำไร (lookthru):** +41.8% (median +49.2%)
- **Consensus รายได้ปีหน้า:** +22.5% lookthru (median +19.2%) ค่านี้สูงกว่า pack 10-05 (+17.9%) แต่ส่วนต่างมาจากองค์ประกอบ estimate รายตัวแทบไม่ขยับ (§2)
- **EPS revision breadth:** ขึ้น 62.8% / ลง 37.2%; revision ใน 30 วัน: ขึ้น 127 / ลง 54
- **Profitable share:** 100% ของส่วนที่ครอบคลุม, ROE lookthru 24.6%, gross margin 75%
- **ตัวขับเคลื่อน:**
  - PLTR: รายได้ +93%, consensus ปีหน้า +50%
  - ORCL: +30% / +46% และ fwd P/E 11.7
  - MSFT: +18% / +20%
  - PANW: +35%

**Thesis [ความเห็น]:**
- เป็นตัวที่ **ทนต่อ regime ตอนนี้มากที่สุด** ในกลุ่ม growth beta ต่อ yield, น้ำมัน และดอลลาร์เป็น noise ทั้งหมด
- ตลอด 2 สัปดาห์ (10-02 → 10-16) IGV ลง −3.8% ขณะที่ SMH −14.4% และ SOXX −16.2%
- ทั้งกำไรและรายได้โตเลขสองหลัก และทุกตัวในส่วนที่ครอบคลุมทำกำไรได้
- ρ กับ SMH แค่ 0.20 จึงเป็นการกระจายความเสี่ยงที่แท้จริงในธีม tech
- **Catalyst:** งบ MSFT และ NOW ปลายเดือนตุลาคม (ยังไม่ยืนยันวัน) และ FOMC 2026-10-28

**Valuation Context [ความเห็น: แพงกว่า SMH แต่ยังอยู่ในกรอบที่รองรับได้ด้วยการโต]:**
- **ข้อเท็จจริง:** fwd P/E 27.9 (wt) / 36.6 (median), trailing median 74.2, fwd/trail 0.565
- CRWD (fwd 141) กับ PANW (fwd 70) ดันค่า median ขึ้น ส่วน ADBE (fwd 8.9), ORCL (11.7) และ CRM (15.0) ถูกมาก ความต่างภายในกองทุนจึงสูง
- เป็น roll-up ที่ครอบคลุม 62% ของกองทุน

**Technical Edge:** (ข้อเท็จจริง, 2026-10-16)
- **โครงสร้าง trend:** golden cross อายุ **42 วัน** (trend ยังใหม่) เหนือ SMA200 ($93.72) +11.3% แต่ต่ำกว่า SMA50 ($105.90) เล็กน้อย
- **Momentum:** RSI 43.3 ห่างจากจุดสูงสุด −10.9%
- **RS:** RRG อยู่ใน quadrant "leading" และ RS 3 เดือนเทียบ XLK +7.3%
- **Volume:** OBV 63 วันแบน (−0.005), OBV 21 วัน −0.18, CMF20 −0.01 คือไม่ยืนยันแต่ก็ไม่ใช่การขายหนัก
- **แนวรับ:** 103.57 / 103.48 / 101.23 / 100.59 / 99.72
- **แนวต้าน:** 106.75 / 108.04 / 110.57; ATR14 = 2.88

**[ความเห็น] โซนเข้า $99.7–104.3, stop = 99.72 − 2×2.88 = $93.96** (ใกล้ SMA200 ที่ 93.72)

**Risk Factors:**
- เรื่อง "AI แทนที่ software" (SaaSpocalypse ต้นปี; max drawdown 1 ปี −36.2%)
- top 3 รวม 27.5% เป็น cybersecurity ที่ราคาแพง
- yield ขึ้นทะลุจุดสูงสุดเดิม

**Invalidation:**
1. ราคาปิดต่ำกว่า **$93.96** (หลุด SMA200)
2. 10Y ปิดเหนือ 5.34% (จุดสูงสุดของรอบที่สื่อรายงาน) พร้อมกับ Fed ขึ้นดอกเบี้ยวันที่ 2026-10-28
3. EPS revision breadth (`est_eps_up90_1y_share`) ใน pack ถัดไปต่ำกว่า 50% (ตอนนี้ 62.8%)

---

## Rank 3: First Trust Dow Jones Internet Index Fund (FDN)

**Sub-sector:** US internet, e-commerce และ digital media (META 11.1%, AMZN 9.9%, CSCO 8.6%, GOOGL+GOOG 10.4%, NFLX 5.8%) อยู่ระหว่าง niche กับ benchmark กว้าง ตัวที่เทียบคือ:
- **QQQ:** ρ กับ SMH สูงเกินไป
- **SOCL:** death cross, ราคาต่ำกว่า SMA200
- **XLC:** ไม่ได้ดึงเข้า pipeline รอบนี้ (ข้อจำกัด)

**Current Price:** $283.90 (ปิด 2026-10-16, yfinance, **ยังไม่ได้ cross-check**) ค่าธรรมเนียม 0.49%/ปี, มูลค่าซื้อขายเฉลี่ย 20 วัน ~$47M/วัน (สภาพคล่องต่ำกว่าอีกสองตัวมาก)

**Business Demand & Fundamental Drivers:** (ข้อเท็จจริง, ครอบคลุม 62.8%)
- **รายได้ (lookthru):** +18.8% (median +21.9%)
- **กำไร (lookthru):** +77.5% (median +119%; มี one-off บางตัว)
- **Consensus รายได้ปีหน้า:** +14.9% lookthru / +17.7% median
- **EPS revision breadth:** ขึ้น 73.2% (ลดลงจาก 78.2%); revision ใน 30 วัน: ขึ้น 76 / ลง 22
- **Profitable share:** 93.6%, ROE lookthru 28.9%
- **ตัวขับเคลื่อน:**
  - META: รายได้ +28%
  - GOOGL: +24%, consensus ปีหน้า +25%
  - AMZN: +20%
  - ANET: +38%

**Thesis [ความเห็น]:**
- กำไรของบริษัทกลุ่มนี้มาจากโฆษณา, cloud และ commerce ซึ่งเป็น driver ของตัวเอง
- ถ้าตลาดบังคับให้ลด capex AI กลุ่มนี้คือผู้ได้ FCF คืน จึงเป็นการถ่วงดุลกับ SMH (ρ 0.39)
- OBV 63 วัน +0.13 คือเป็นตัวเดียวในสามตัวที่ volume ยังยืนยัน
- **Catalyst:** META ~2026-10-28 (ประมาณ), GOOGL/AMZN ปลาย ต.ค. (ยังไม่ยืนยัน)

**Valuation Context [ความเห็น: ราคาสมเหตุสมผล]:**
- **ข้อเท็จจริง:** fwd P/E 21.2 / 21.3 (wt / median ใกล้กัน แปลว่าไม่มีตัวไหนบิด), trailing median 22.0, fwd/trail 0.87
- การโตที่คาดต่ำกว่า SMH/IGV จึงได้ upside ต่ำสุดในสามตัว

**Technical Edge:** (ข้อเท็จจริง, 2026-10-16)
- **โครงสร้าง trend:** golden cross อายุ **86 วัน** เหนือ SMA200 ($267.29) +6.2% แต่ต่ำกว่า SMA50 ($290.77)
- **Momentum:** RSI 41.2 ห่างจากจุดสูงสุด −5.8%
- **RS:** RRG เทียบ XLC อยู่ใน quadrant "lagging" แต่ RS 3 เดือน +5.0%
- **แนวรับ:** 283.55 แล้วมีช่องว่างลงไปถึง 264.97 / 259.88 / 256.12
- **แนวต้าน:** 290.91 / 293.84 / 295.57; ATR14 = 5.32; กรอบ 120 วัน 254.0–302.8

**[ความเห็น] โซนเข้า $265–284, stop = 264.97 − 2×5.32 = $254.33** (ใกล้ขอบล่างของกรอบ 120 วันที่ 254.0)

**Risk Factors:**
- revision breadth กำลังลดลง (78% → 73%)
- งบ META/GOOGL ประกาศ capex สูงจน FCF ลด
- กฎหมาย antitrust
- สภาพคล่องของกองทุนต่ำ
- beta WTI −0.058 (t −2.41)

**Invalidation:**
1. ราคาปิดต่ำกว่า **$254.33**
2. revision breadth ใน pack ถัดไปต่ำกว่า 60%

---

## 3. ตัวที่เทียบแล้วไม่ติดอันดับ (สรุป)

| กลุ่ม | ตัว | เหตุผล |
|---|---|---|
| พลังงาน | XLE, XOP (นอก watchlist), OIH, FCG | **ผิดกฎ demand:** ราคาที่จุดสูงสุด 252 วัน (XLE/XOP RSI 70/65) แต่ consensus รายได้ปีหน้า −5% ถึง −9% คือ supply shock จาก Hormuz ไม่ใช่ demand ที่โต FCG ชื่อ "natural gas" แต่ top holdings เป็น oil E&P (COP, EOG, OXY, FANG) และข้อมูล holdings หายหลายตัว **[ความเห็น]** มีประโยชน์เป็น hedge (ρ ติดลบกับทั้งสามตัว) แต่ไม่ใช่ growth pick |
| Grid / power | GRID | revision breadth 100% แต่ราคาต่ำกว่า SMA200 −4.3% และ RRG อยู่ใน quadrant "lagging" **ถูก veto ทางเทคนิค** ไว้ก่อน |
| Defense | ITA, PPA, XAR | death cross ใหม่ (9 / 15 / 21 วัน) และราคาต่ำกว่า SMA200 **ถูก veto** |
| Healthcare | IHF, IHI, IBB | ได้ประโยชน์จาก rotation สัปดาห์นี้ แต่ consensus ปีหน้าแค่ +2.5% / +6.8% / +7.6% จึงไม่ผ่าน mandate growth |
| Memory | DRAM (นอก watchlist), AIS, IGPT | fwd P/E ~3 = peak-cycle และโดนข่าว CXMT ตรงตัว |
| Miners / uranium / lithium | GDXJ, SIL, URA, URNM, LIT, REMX | ราคาต่ำกว่า SMA200 ทั้งหมด revision ของ gold/silver ลง 82–95% และ uranium กับ REMX อยู่ในขาลง |
| Hedge / leveraged | SH, VIXY, BTAL, UUP, DBMF, URAA, TTXU | ไม่ใช่ sub-sector exposure ส่วน URAA กับ TTXU เป็น 2x daily-reset จึงมี vehicle risk |

---

## 4. ตัวที่เป็น asymmetric opportunity แข็งแรงที่สุด [ความเห็น]

**SMH**
- **ฝั่งป้องกันขาลง:** ราคาถูก de-rate ไปแล้ว 14% (fwd P/E 16.8 → 15.1) ขณะที่ estimate รายตัวของ top holdings ทรงตัวหรือขึ้นเล็กน้อย และ revision breadth ยัง 92% ส่วน SMA200 อยู่ใต้ราคาเพียง 5.3%
- **ฝั่งขาขึ้น:** ตัวเลขจริงที่ยืนยันแล้ว (TSMC Q4 guide +58% y/y) บวก catalyst ปลายเดือนที่มีวันที่
- **ความเสี่ยง:** เป็นตัวที่เสี่ยงจาก event สูงสุด และ volume ยังไม่ยืนยัน
- **ตัวทางเลือก:** IGV เป็นตัวที่ทนทานกว่าถ้าต้องการลดการพึ่งพาข่าวปลาย ต.ค.

---

## 5. ข้อจำกัด

1. **ราคาไม่ได้ cross-check:** session นี้ไม่มี MCP ของ Massive และ FMP ส่วน TradingView ต่อ CDP ไม่ได้ ราคาจึงมาจาก yfinance แหล่งเดียว
2. **ไม่มีข้อมูล fund flow:** ค้นเว็บแล้วไม่พบตัวเลขรายสัปดาห์ของ 10-16 เจอแค่สรุปรายเดือนเดือนกันยายนของ [FactSet](https://insight.factset.com/u.s.-etf-monthly-summary-september-2026-results) ส่วนข้อความ "เงินไหลเข้าเงียบๆ" เป็นการอนุมานจาก OBV/RRG ไม่ใช่ flow
3. **ไม่มี multiple ของ vendor:** ตัวเลขทั้งหมดเป็น constituent roll-up ที่สร้างเอง ครอบคลุม 47–67% ของน้ำหนักกองทุน
4. **วันประกาศงบยังไม่ยืนยัน:** MSFT, GOOGL, AMZN, AAPL ยังไม่ยืนยัน META ~10-28 เป็นการประมาณ และ NVDA ~11-18 เป็นการคาดการณ์จากรูปแบบเดิม
5. **CPI/PPI** มาจากแหล่งรอง ยังไม่ได้ตรวจกับ BLS
6. **WTI ไม่ตรงกัน:** pack อ่าน $99.02 แต่ข่าวรายงาน $101.35–101.41 น่าจะเป็นเพราะสัญญาต่างเดือน
7. **ข้อมูล constituent หาย:** ระหว่างดึงมี Yahoo 401 (Invalid Crumb) holdings 48 จาก 621 ไม่มีค่าการเติบโต และ 6 กองทุน (ARKX, IDRV, MSOS, PSCE, UFO, XME) ไม่มี holdings
8. **ไม่ได้ดึง XLC** จึงยังไม่ได้เทียบ FDN กับ benchmark ของตัวเองในด้าน fundamentals
9. **ข้อจำกัดของตัวเลข growth และ consensus:** growth เป็นไตรมาสล่าสุดเทียบปีก่อน (รวม M&A) และ `est_*` มีเฉพาะค่า ณ วันนี้ ไม่มีประวัติ
10. **ไม่ได้ดูพอร์ตจริง:** รายงานนี้ไม่ได้ดูพอร์ตจริงและไม่ได้กำหนดขนาด position

## แหล่งข้อมูล

- Evidence pack ของ repo: `analysis/runs/2026-10-19/`, `analysis/runs/adhoc/2026-10-19_XLK-QQQ-XLE+2_b55deb7c/`, เทียบกับ `analysis/runs/2026-10-05/`
- [TSMC 3Q26 6-K (SEC)](https://www.sec.gov/Archives/edgar/data/0001046179/000104617926000726/a3q26e_withguidancexfinal.htm)
- [Yahoo Finance: Markets News 2026-10-16](https://finance.yahoo.com/markets/stocks/articles/markets-news-oct-16-2026-103800633.html)
- [Portfolio Terminal: Week in Review 2026-10-16](https://portfolio-terminal.com/blog/stock-market-week-in-review-october-16-2026)
- [Crypto Briefing: chip selloff 2026-10-13](https://cryptobriefing.com/dow-snaps-win-streak-chip-selloff/)
- [Forex Fundamentals: US CPI 2026-10-14](https://forexfundamentals.com/economic-calendar/us-cpi/2026-10-14)
- [fedratecalc: FOMC October 2026](https://fedratecalc.com/fomc-meeting-schedule/october-2026/)
- [ARA: tanker attack / Hormuz](https://en.ara.cat/international/attack-against-an-oil-tanker-in-qatar-after-iran-threatens-to-close-crude-oil-transit-through-hormuz_1_5873138.amp.html)
- [ChartRow: NVDA earnings](https://chartrow.com/quote/nvda/earnings), [days.to: Meta earnings](https://days.to/meta-earnings)
- [FactSet: US ETF monthly summary Sept 2026](https://insight.factset.com/u.s.-etf-monthly-summary-september-2026-results)
