# Beat-QQQ Research Lab (`experiments/`)

ศูนย์กลางการทดลองของโปรเจกต์สำหรับโยน **ไอเดียใหม่** เข้ามาทดสอบเทียบกับ **`QQQ`** ภายใต้มาตรวัดเดียวกันทุกครั้ง โดยไม่หลอกตัวเองด้วย look-ahead bias, survivorship bias หรือ multiple testing

---

## 1. ช่องทางหลักในการค้นหาวิธีชนะ QQQ (5 Research Channels)

| Channel Tag | กลไกหลัก | ตัวอย่างไอเดียที่พร้อมโยนเข้ามาลอง |
|---|---|---|
| `stocks` | คัดหุ้นรายตัวแบบกระจุกตัว (5–15 ตัว) ตัดตัวถ่วงใน QQQ | Quality-Growth/ROIC leaders, Earnings-Revision Momentum, Nasdaq-100 top-N / pre-inclusion |
| `leverage` | Leverage ระดับกลางบนดัชนีผันผวนต่ำ (`QQQ/SPY`) | `1.2x–1.5x QQQ` (`QQQM+QLD`), Volatility-Managed `QLD/TQQQ`, SMA200 Trend-Gated Leverage |
| `return_stacking` | ถือหุ้น ~100% + ซ้อนผลตอบแทนที่ไม่สัมพันธ์กับหุ้น | `GDE` (Equity+Gold), `RSST` (Equity+Managed Futures), `NTSX` / `RSSB` |
| `thematic_1x` | 1x ETF ธีมธุรกิจ/Multi-Pillar + Kill-Switch | AI-Chain Multi-Pillar (`SMH/DRAM/VGT/CIBR`), Structural CapEx/Supply Bottlenecks |
| `regime_sizing` | ปรับขนาดเดิมพัน/จังหวะเติมเงินตามสภาวะตลาด | Crash/VIX-spike deployment, Macro Liquidity / Credit Spread regime, Cash-buffer rules |

---

## 2. มาตรวัดกลางสำหรับทุกไอเดีย (Canonical Yardstick)

ทุกไอเดียที่รันผ่าน `make idea-run ID=<NNN>` จะถูกบังคับตรวจครบทุกด่านอัตโนมัติ:
1. **Automatic Zero-Look-Ahead Audit (`LookAheadError`):** ระบบจะสุ่มช็อกราคาหลังวันตัด (`× 0.15` และ `× 4.0`) และตรวจว่า `target_weights(panel, t)` ณ วันก่อนช็อกคืนค่าน้ำหนักเท่าเดิมเป๊ะ 100% — ถ้าแอบเห็นอนาคตแม้แต่วันเดียวระบบจะ **Abort ทันที**
2. **Benchmark & Cash Flow:** เทียบ `QQQ` บนทั้ง **`20:80` lump+monthly DCA** (หลัก) และ **`100:0` lump sum** (รอง), ค่าเทรด **`15 bp/ข้าง`** ทุกดอลลาร์ที่ซื้อขาย, เงินสดคิดดอกเบี้ย **`FRED DFF`** (พร้อมเช็กขอบล่าง `0%` อัตโนมัติเมื่อถือเงินสด `> 1%`)
3. **Horizons:** **`36m` (3 ปี)**, **`60m` (5 ปี)**, และ **`84m` (7 ปี)** พร้อม Flexible Exit ยืดได้ถึงเดือนที่ 84 เมื่อชนตลาดหมี (`<= -25%` จากยอด 12 เดือน)
4. **Real-World Pain & Currency:** วัด **`TWR Max DD`** (ไม่ถูกเบาะ DCA บัง), **`Cost-Basis Min`**, **`Behavioral Abandonment`** (`W/B <= 0.75` หรือ `TWR DD <= -50%` → สลับเข้า `QQQ`), **`THB Fixed-Cashflow (FRED DEXTHUS)`**, และ **`n_eff`** (จำนวนตัวอย่างอิสระโดยประมาณ)
5. **Multiple-Testing Ledger (`experiments/ledger.csv`):** ทุกการรันบันทึกจำนวน trial (`trials_added`) ลงสมุดกลาง เพื่อให้เห็น `M` สะสมทั้งโปรเจกต์เสมอ

---

## 3. ความหมายของคำตัดสิน (Honest Verdicts)

- **`CANDIDATE`:** ไม่ได้เลือกชื่อด้วยความรู้ย้อนหลัง (`hindsight=False`), ชนะ `QQQ` ทั้งค่ากลาง (`E1 > 0`) และอัตราชนะ (`E2 > 0`) ที่ทั้ง `60m` และ `84m`, และยังชนะ `QQQ > 50%` ภายใต้ `Abandonment` → **มีสิทธิ์ส่งเข้าด่านยืนยันนอกตัวอย่าง / ชุดข้อมูลปิดผนึก `1932–1984`**
- **`PASS`:** ผ่านการยืนยันนอกตัวอย่างแบบล็อกสเปกล่วงหน้าแล้วเท่านั้น (ห้ามให้ `PASS` จากการสำรวจรอบแรก)
  - **เจ้าของสั่งข้ามด่านปิดผนึก `1932–1984` ถาวร (2026-12-07)** → ตอนนี้ไม่มีเส้นทางไปสู่ `PASS`; คำตัดสินสูงสุดคือ `CANDIDATE` (ไม่ใช้ hindsight) / `HYPOTHESIS` (ใช้ hindsight). ช่วง `1985–2005` (ข้อมูล design ที่ไม่ปิดผนึก) ใช้เป็นด่านนอกตัวอย่างแทนได้ผ่าน `--extend-proxy` (ดู `docs/RESEARCH_2026-12-07.md`)
- **`HYPOTHESIS`:** เลือกชื่อกอง/หุ้นด้วยความรู้ปี 2026 (`hindsight=True`) — ใช้ดูพฤติกรรมความเสี่ยงและ stress test เชิงพรรณนาเท่านั้น ไม่มีสิทธิ์เป็น `CANDIDATE`/`PASS`
- **`WATCH`:** สัญญาณผสม (เช่น `E1 > 0` แต่ `E2 <= 0` หรือพังเมื่อเจอ `Abandonment`) — ควรตรวจ stress test เพิ่มก่อนตัดสินใจ
- **`FAIL` / `NO_EVIDENCE`:** ไม่ผ่านเกณฑ์ — เก็บไว้ใน Graveyard เพื่อไม่ให้วนกลับมาทดสอบซ้ำโดยไม่รู้ตัว

---

## 4. วิธีโยนไอเดียใหม่เข้ามาทดสอบใน 3 คำสั่ง

```bash
# 1. สร้างไฟล์ไอเดียใหม่พร้อมโครง pre-registration
make idea-new NAME=vol-managed-qld CHANNEL=leverage

# 2. เขียนกฎ target_weights(panel, t) ใน experiments/ideas/<NNN>_vol_managed_qld.py แล้วรันทดสอบ
make idea-run ID=001

# 3. ดูตาราง Leaderboard & Graveyard รวมทุกช่องทาง
make idea-board
```

*(หรือเพียงแค่พิมพ์บอก AI ว่า **"ลองไอเดีย ... หน่อย ว่าจะชนะ QQQ ได้ไหม"** — AI จะโหลด skill `test-idea` เพื่อทำครบทั้ง 3 ขั้นตอนให้อัตโนมัติ)*
