"""Build the chart page (HTML), the PNG, and REPORT.md from out/*.json. No new numbers are made here."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yfinance as yf  # noqa: E402
from params import BEAR_MAX_RET, BULL_MIN_RET, HERE, OUT, T0  # noqa: E402

M = json.loads((OUT / "scenario_model.json").read_text())
OPT = json.loads((OUT / "options_engine.json").read_text())
ANA = json.loads((OUT / "analog_engine.json").read_text())
ROB = json.loads((OUT / "analog_robustness.json").read_text())
S0 = M["s0"]
MONTHS = [
    "Nov 26",
    "Dec 26",
    "Jan 27",
    "Feb 27",
    "Mar 27",
    "Apr 27",
    "May 27",
    "Jun 27",
    "Jul 27",
    "Aug 27",
    "Sep 27",
    "Oct 27",
    "Nov 27",
]
HIST_LAB = [
    "Nov 25",
    "Dec 25",
    "Jan 26",
    "Feb 26",
    "Mar 26",
    "Apr 26",
    "May 26",
    "Jun 26",
    "Jul 26",
    "Aug 26",
    "Sep 26",
    "Oct 26",
]
STORY = {
    "base": "ปีงบ FY27 ยังเป็นปีทำสถิติ (บริษัทไกด์ Q1 รายได้ $61.5B) แต่ตลาดตีราคาไว้ที่ P/E ราว 4–5 เท่าแล้ว เพราะกลัวว่ากำไรอยู่ที่ยอดวัฏจักร ราคาจึงแกว่งตามข่าวราคา DRAM/HBM และเงินลงทุน AI อยู่ในกรอบกว้าง",
    "bear": "ราคาหน่วยความจำขึ้นสุดในปี 2027 (มุมมองของ Citi) กำลังผลิตใหม่ของ Samsung และ SK Hynix เข้าตลาด margin ลดจาก 87% และตลาดเทขายกลุ่ม AI ต่อเนื่องแบบวันที่ 5 พ.ย.",
    "bull": "ราคา HBM ปี 2027 ขึ้นราว +121% (TrendForce) กำไรปี FY28 สูงกว่าที่ตลาดคาด ตลาดยอมจ่าย P/E สูงขึ้น ราคากลับไปแถวจุดสูงเดิม $1,213 หรือสูงกว่า",
}
COND = {
    "bear": f"≤ ${S0 * (1 + BEAR_MAX_RET):,.0f}  (≤ −25%)",
    "base": f"${S0 * (1 + BEAR_MAX_RET):,.0f}–{S0 * (1 + BULL_MIN_RET):,.0f}",
    "bull": f"≥ ${S0 * (1 + BULL_MIN_RET):,.0f}  (≥ +50%)",
}


def history() -> list[dict]:
    h = yf.Ticker("MU").history(period="15mo", auto_adjust=True)["Close"].dropna()
    h.index = h.index.tz_localize(None)
    me = h.loc[:"2026-10-31"].resample("ME").last().loc["2025-11-30":]
    pts = [{"x": i - 12, "c": round(float(v), 1)} for i, v in enumerate(me.to_list())]
    pts.append({"x": 0, "c": round(S0, 2)})
    return pts


def _rng(key: str) -> str:
    v = [ROB["strict"][w][key] for w in ROB["strict"]]
    return f"{min(v):.0%}–{max(v):.0%}"


def build_data() -> dict:
    hd = M["headline"]["headline"]
    rank = sorted(hd, key=hd.get, reverse=True)
    scen = {}
    for k in ("bull", "base", "bear"):
        s = M["scenarios"][k]
        b = s["band_p10_p25_p50_p75_p90"]
        scen[k] = {
            "p": round(hd[k], 3),
            "path": [S0] + [round(v, 1) for v in s["path"][1:]],
            "p25": [S0] + b[1],
            "p75": [S0] + b[3],
            "tmed": s["terminal_median"],
            "t10": s["terminal_p10_p90"][0],
            "t90": s["terminal_p10_p90"][1],
            "touch_dn": s["p_touch_minus30pct"],
            "touch_up": s["p_touch_plus50pct"],
            "eps5": s["terminal_median"] / 5,
            "eps7": s["terminal_median"] / 7,
            "story": STORY[k],
            "cond": COND[k],
        }
    allb = M["all_paths_band_p5_p25_p50_p75_p95"]
    opt = M["headline"]["options_mu_mid"]
    ana = M["headline"]["analog_mean_strict"]
    cases = OPT["cases"]
    sens_names = {
        "mu_rf": "เท่าดอกเบี้ย 4.7%",
        "mu_rf+2.5": "7.2%",
        "mu_mid": "14.3% (ที่ใช้)",
        "mu_20": "20%",
        "mu_30": "30%",
    }
    return {
        "s0": S0,
        "t0": T0,
        "atm_iv": M["sigma_used"],
        "rank": rank,
        "scen": scen,
        "hist": history(),
        "xticks": [
            [-12, "Nov 25"],
            [-9, "Feb 26"],
            [-6, "May 26"],
            [-3, "Aug 26"],
            [0, "Nov 26"],
            [3, "Feb 27"],
            [6, "May 27"],
            [9, "Aug 27"],
            [12, "Nov 27"],
        ],
        "mlabel": HIST_LAB + MONTHS,
        "all": {"p25": [S0] + allb[1], "p75": [S0] + allb[3]},
        "ev": [
            {
                "name": "ราคา option ของ MU ปรับเป็นโลกจริง (70%)",
                **{k: opt[k] for k in ("bull", "base", "bear")},
            },
            {
                "name": "เหตุการณ์ในอดีตที่คล้ายกัน, 114 ครั้ง (30%)",
                **{k: ana[k] for k in ("bull", "base", "bear")},
            },
            {"name": "ผลรวมที่ใช้จัดอันดับ", "hi": True, **{k: hd[k] for k in ("bull", "base", "bear")}},
            {
                "name": "ตรวจซ้ำ: Monte Carlo 60,000 เส้นทาง",
                **{k: M["mc_bucket_share"][k] for k in ("bull", "base", "bear")},
            },
        ],
        "sens": [
            {
                "name": sens_names[n],
                "hi": n == "mu_mid",
                **{k: cases[n][k] for k in ("bull", "base", "bear")},
            }
            for n in ("mu_rf", "mu_rf+2.5", "mu_mid", "mu_20", "mu_30")
        ],
        "ev_note": (
            "Base อันดับ 1 ในทุกกรณีที่ทดสอบ ส่วน <b>Bear กับ Bull ใกล้กันมาก</b>: Bear นำเมื่อผลตอบแทนคาดหวังต่ำกว่าราว 25%/ปี "
            "Bull นำเมื่อสูงกว่านั้น หรือเมื่อดูเฉพาะเหตุการณ์ในอดีตหลังปี 2010 "
            f"(ช่วงของวิธีถ่วงน้ำหนักเหตุการณ์ในอดีต: Bear {_rng('bear')}, Bull {_rng('bull')}) "
            "น้ำหนัก 70/30 เป็นดุลยพินิจของผู้เขียน กำหนดก่อนวาดเส้นทาง · เกณฑ์ Bear −25% กับ Bull +50% ไม่สมมาตรในสเกลล็อก (−25% ใกล้ศูนย์กว่า) ถ้าใช้เกณฑ์สมมาตร Bear ≤ −33% ราคา option ให้ Bear 27% เทียบ Bull 24% Bear ยังนำแต่หวุดหวิดขึ้น"
        ),
        "ctx": [
            "ราคา: yfinance และ TradingView ปิด 13 พ.ย. 2026 ที่ $778.31 / $778.06 ตรงกัน ข้อมูล option ดึง 16 พ.ย. ก่อนตลาดเปิด (ราคาของศุกร์) ใช้สัญญา 17 ก.ย. และ 17 ธ.ค. 2027 ปรับให้ตรงอายุ 1 ปีพอดี",
            "ราคาล่วงหน้า (forward) ที่ option บอกอยู่ต่ำกว่าราคาตลาด (≈$770 เทียบ $819 ถ้าคิดดอกเบี้ยเต็ม) สาเหตุที่เป็นไปได้: put แพงกว่า call (ต้นทุนยืมหุ้น), สิทธิ์ใช้ก่อนกำหนดของ option แบบอเมริกัน, ราคาของศุกร์ที่ดึงตอนก่อนตลาดเปิด ผมใช้ค่าจาก option เอง เพราะตอนแรกที่ลองใช้ราคาตลาดคูณดอกเบี้ย ความผันผวนของ put กับ call ไม่ตรงกัน ทำให้ smile ชันเกินจริงและผลเอนไปทาง Bull (Bull 28% / Bear 20%) จึงทิ้งวิธีนั้น (ผลสุดท้ายไม่ไวต่อเรื่องนี้ เพราะผมกำหนดผลตอบแทนคาดหวังโลกจริงไว้ภายหลัง)",
            'งบจากเว็บสรุปผล ยังไม่ได้เทียบกับแถลงข่าวต้นฉบับ: ปีงบ 2026 รายได้ $133.2B, Q4 $54.2B, gross margin 87%, ไกด์ Q1 FY27 $61.5B / margin ~86.25% ช่วง EPS ที่ไกด์ต่างกันตามแหล่ง (<a href="https://quartr.com/events/micron-technology-mu-q4-2026_3Yxg2NZC">Quartr</a>)',
            'EPS ล่วงหน้าขัดกันเอง: $169 (แพ็กของ repo, est_eps_1y) กับ $207.76 (yfinance forwardEps) ผมจึงไม่ใช้เป็นตัวตั้งราคา แค่ใช้อธิบาย "ต้องเชื่ออะไร"',
            'ราคาเป้าหมายนักวิเคราะห์ขัดกัน: เฉลี่ย $1,562 (yfinance, ช่วง $361–3,000), $1,378–1,408 (MarketBeat), Citi ลดเป็น $1,150 และคาดราคาหน่วยความจำขึ้นสุดในปี 2027 โดยหุ้นมักขึ้นสุดก่อน 2–4 เดือน (<a href="https://www.tipranks.com/news/memory-prices-will-peak-next-year-warns-citi-as-it-cuts-micron-mu-price-target-by-18">TipRanks</a>) ไม่ใช้เป็นตัวตั้งอัตราผลตอบแทน',
            'อุปทาน: TrendForce ประเมินราคา HBM เฉลี่ยปี 2027 +121% และอุปทาน DRAM/HBM เซิร์ฟเวอร์ +27% แต่เตือนว่าราคาแพงเกินอาจกดดีมานด์ (<a href="https://iconnect007.com/article/151778/hbm-supply-constraints-persist-2027-prices-seen-rising-121-yoy/151775/aep">iConnect007</a>)',
            'บริบทตลาด: 5 พ.ย. MU −17.5% ตอนที่ S&P 500 −4.4% และ SMH −11.2% (ตัวเลขทั้งหมดตรวจจาก yfinance ตรงกับ <a href="https://www.trefis.com/stock/mu/articles/623345/what-sent-micron-stock-lower/2026-11-06">Trefis</a>) ผลตอบแทนพันธบัตร 10 ปี 5.15% และกำลังขึ้น NVDA รายงานงบ 17 พ.ย. MU รายงานงบ 15 ธ.ค.',
            "ข้อจำกัด: ความผันผวน 60.5% มาจากราคา option ณ วันนั้น ถ้าตลาดผันผวนกว่า (MU ผันผวนจริง 84% ในรอบ 1 ปี) ช่วงของทุกเส้นทางจะกว้างขึ้น · เหตุการณ์ในอดีตมาจากหุ้นชิปที่ยังอยู่ (เอนเอียงไปทางผู้รอด) และกระจุกในบางปี เช่น 2000 · เส้นที่วาดเป็นตัวอย่างจำลอง ไม่ใช่การทำนายรายเดือน",
        ],
    }


def write_png(d: dict) -> None:
    fig, ax = plt.subplots(figsize=(12, 6.4), dpi=150)
    col = {"base": "#2a78d6", "bear": "#eb6834", "bull": "#1baf7a"}
    ls = {"base": "-", "bear": "--", "bull": ":"}
    mk = {"base": "o", "bear": "s", "bull": "^"}
    ax.plot(
        [h["x"] for h in d["hist"]],
        [h["c"] for h in d["hist"]],
        color="#7b7f89",
        lw=2,
        label="History (month-end close)",
    )
    for i, k in enumerate(d["rank"]):
        s = d["scen"][k]
        ax.fill_between(range(13), s["p25"], s["p75"], color=col[k], alpha=0.16, lw=0)
        ax.plot(
            range(13),
            s["path"],
            color=col[k],
            ls=ls[k],
            lw=2.4,
            marker=mk[k],
            ms=6,
            mec="white",
            mew=1.2,
            label=f"#{i + 1} {k.capitalize()}  {s['p']:.0%}   (median end ${s['tmed']:,.0f})",
        )
        ax.annotate(
            f"#{i + 1} {k.capitalize()} {s['p']:.0%}\n${s['path'][12]:,.0f}",
            (12, s["path"][12]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=col[k],
            fontsize=10,
            fontweight="bold",
        )
    ax.axhline(d["s0"], color="#6d7079", lw=1, ls=(0, (1, 3)))
    ax.axvline(0, color="#6d7079", lw=1)
    for x, t, ha in ((0.15, "NVDA earnings 11-17", "right"), (1.0, "MU earnings 12-15", "left")):
        ax.axvline(x, color="#6d7079", lw=1, ls=(0, (3, 3)), alpha=0.7)
        ax.text(
            x + (-0.12 if ha == "right" else 0.12),
            ax.get_ylim()[1] * 0.0 + 1900,
            t,
            ha=ha,
            fontsize=8.5,
            color="#4c4f57",
        )
    ax.set_xticks([t[0] for t in d["xticks"]], [t[1] for t in d["xticks"]])
    ax.set_xlim(-12, 14.6)
    ax.set_ylim(0, 2200)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.grid(axis="y", color="#e7e8ec", lw=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(
        f"MU: three 12-month price paths, ranked by probability  (start ${d['s0']:,.2f}, close {d['t0']})",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.text(
        0.01,
        0.01,
        "Band = 25-75% of the paths in each group. Bear <= -25%, Bull >= +50% at month 12. Education only, not investment advice.",
        fontsize=8,
        color="#6d7079",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(HERE / "mu_scenarios.png")


def write_html(d: dict) -> None:
    tpl = (HERE / "page_template.html").read_text()
    (HERE / "mu_scenarios.html").write_text(
        tpl.replace("/*DATA*/", json.dumps(d, ensure_ascii=False))
    )


def pct(v: float) -> str:
    return f"{v:.0%}"


def write_report(d: dict) -> None:
    sc, rk = d["scen"], d["rank"]
    nm = {
        "base": "Base — ทรงตัว / แกว่งในกรอบ",
        "bear": "Bear — วัฏจักรขาลง",
        "bull": "Bull — ซูเปอร์ไซเคิลต่อ",
    }
    lines = [
        "# MU: 3 เส้นทางราคา 12 เดือน (จัดอันดับตามความน่าจะเป็น)",
        "",
        f"> เพื่อการศึกษาเท่านั้น ไม่ใช่คำแนะนำทางการเงิน · ราคาเริ่มต้น ${d['s0']:,.2f} (ปิด {d['t0']}) · สร้างเมื่อ 2026-11-16",
        "",
        "![chart](mu_scenarios.png)",
        "",
        "## ผลลัพธ์",
        "",
        "| อันดับ | เส้นทาง | ความน่าจะเป็น | เงื่อนไขราคาเดือนที่ 12 | ราคากลาง | ช่วง 10–90% |",
        "|---|---|---|---|---|---|",
    ]
    for i, k in enumerate(rk):
        s = sc[k]
        lines.append(
            f"| {i + 1} | {nm[k]} | **{pct(s['p'])}** | {s['cond']} | ${s['tmed']:,.0f} | ${s['t10']:,.0f}–{s['t90']:,.0f} |"
        )
    lines += [
        "",
        "**อ่านผลอย่างไร (ความเห็น):**",
        "- Base (ราว 43%) อันดับ 1 ในทุกกรณีที่ทดสอบ: ราคาอีก 12 เดือนมีแนวโน้มอยู่ในกรอบกว้าง $584–$1,167",
        "- Bear กับ Bull ใกล้กัน (32% กับ 25%) ลำดับ 2–3 พลิกได้ ขึ้นกับว่าคาดผลตอบแทนปีหน้าเกินราว 25% หรือไม่ ถ่วงน้ำหนักเหตุการณ์ในอดีตแบบไหน หรือวางเกณฑ์ Bear ที่ −25% หรือ −33% (เกณฑ์สมมาตรกับ Bull +50% ในสเกลล็อก: ราคา option ให้ Bear 27% เทียบ Bull 24%)",
        f"- แม้ปลายปีหน้าไม่ได้ลงลึก ราคาก็มีโอกาสสูงที่จะแกว่งแรงระหว่างทาง: ทุกเส้นทางรวมกัน {M['p_touch_minus30_any']:.0%} แตะ −30% (≈$545) ที่จุดใดจุดหนึ่ง และ {M['p_touch_plus50_any']:.0%} แตะ +50% (≈$1,167)",
        "",
        "## ราคารายเดือนของเส้นทางที่วาด (USD)",
        "",
        "| เดือน | " + " | ".join(f"{k.capitalize()} {pct(sc[k]['p'])}" for k in rk) + " |",
        "|---|" + "---|" * len(rk),
    ]
    for i in range(1, 13):
        lines.append(
            f"| M{i} · {MONTHS[i]} | " + " | ".join(f"{sc[k]['path'][i]:,.0f}" for k in rk) + " |"
        )
    lines += [
        "",
        'เส้นที่วาดคือเส้นทางจำลองที่ "ทั่วไป" ของแต่ละกลุ่ม (ปลายทางที่ค่ากลาง ความแกว่งรายเดือนระดับปกติ) ความแกว่งระหว่างเดือนเป็นสัญญาณรบกวนจำลอง ไม่ได้บอกว่าเดือนไหนจะขึ้นหรือลง ช่วง 25–75% ของแต่ละกลุ่มอยู่ในไฟล์ `out/scenario_model.json`',
        "",
        "## สิ่งที่ต้องเชื่อให้ได้ (ราคา = EPS × P/E)",
        "",
        "ณ ราคา $778 MU เทรดที่ P/E ราว 4.6 เท่าของ EPS ปีงบ FY27 ตามแพ็ก ($169) ตารางนี้คำนวณ EPS ที่ราคากลางของแต่ละเส้นทางต้องการ เป็นเลขคำนวณง่าย ๆ ไม่ใช่ประมาณการกำไร",
        "",
        "| เส้นทาง | ราคากลางเดือนที่ 12 | EPS ที่ต้องมีที่ P/E 5 | ที่ P/E 7 |",
        "|---|---|---|---|",
    ]
    for k in rk:
        s = sc[k]
        lines.append(
            f"| {k.capitalize()} | ${s['tmed']:,.0f} | ${s['eps5']:,.0f} | ${s['eps7']:,.0f} |"
        )
    lines += [
        "",
        "เทียบกับ EPS Q4 FY26 $33.42 (×4 = $134) และไกด์ Q1 FY27 ~$38 (×4 ≈ $153) EPS ประมาณการล่วงหน้า $169 (แพ็ก) หรือ $208 (yfinance) Base ≈ กำไรใกล้ระดับปัจจุบัน Bull ≈ กำไรสูงกว่า consensus หรือ P/E สูงขึ้น Bear ≈ กำไรหด หรือ P/E ต่ำกว่า 5",
        "",
        "## ความน่าจะเป็นมาจากไหน",
        "",
        "| แหล่ง (น้ำหนัก) | Bull | Base | Bear |",
        "|---|---|---|---|",
    ]
    for r in d["ev"]:
        lines.append(f"| {r['name']} | {pct(r['bull'])} | {pct(r['base'])} | {pct(r['bear'])} |")
    lines += [
        "",
        "ความไวต่อผลตอบแทนคาดหวัง/ปี (จากราคา option):",
        "",
        "| ผลตอบแทนคาดหวัง/ปี | Bull | Base | Bear |",
        "|---|---|---|---|",
    ]
    for r in d["sens"]:
        lines.append(f"| {r['name']} | {pct(r['bull'])} | {pct(r['base'])} | {pct(r['bear'])} |")
    lines += [
        "",
        "**วิธี** (เกณฑ์กลุ่มกำหนดก่อนคำนวณ: Bear ≤ −25%, Bull ≥ +50% จากราคาเริ่มต้น):",
        "1. **ราคา option ของ MU** (หลัก 70%): ดึงสัญญา 17 ก.ย. และ 17 ธ.ค. 2027 หาราคาล่วงหน้าจาก put-call parity คำนวณความผันผวนแบบ Black-76 ทำ smile แล้วอ่านความน่าจะเป็นจากอนุพันธ์ของราคา call ตามราคาใช้สิทธิ์ ปรับเป็นโลกจริงโดยให้ผลตอบแทนคาดหวัง = ดอกเบี้ย 1 ปี 4.65% + (beta ปรับ Blume 1.94 × ERP 5%) = 14.3%/ปี",
        "2. **เหตุการณ์ในอดีตที่คล้ายกัน** (30%): ในหุ้นชิป 30 ตัว หาวันที่ราคาห่างจุดสูงสุด 252 วัน −25% ถึง −50% และ +100% ขึ้นไปใน 12 เดือน (MU วันนี้ −36% / +218%) นับแต่ละช่วงเป็น 1 ครั้ง → 114 ครั้ง ใน 25 หุ้น 31 ปี ใช้ค่าเฉลี่ยของวิธีถ่วงน้ำหนัก 4 แบบ (ต่อครั้ง, ต่อปี, ไม่รวมปี 2000, ตั้งแต่ 2010)",
        "3. **Monte Carlo** (ตรวจซ้ำและวาดเส้นทาง): bootstrap ผลตอบแทนรายวันของ MU 10 ปี ปรับความผันผวนเป็น 60.5% (ATM IV) 60,000 เส้นทาง สัดส่วนตกกลุ่มได้ Bull 23% / Base 44% / Bear 33% ใกล้เคียงข้อ 1 ตามที่คาด (ข้อ 3 ไม่ได้เป็นหลักฐานอิสระ)",
        "",
        "## ข้อมูลและข้อควรระวัง",
        "",
    ]
    for t in d["ctx"]:
        lines.append(f"- {t}")
    lines += [
        "",
        "## ไฟล์และวิธีรันซ้ำ",
        "",
        "ทุกสคริปต์อยู่ในโฟลเดอร์นี้ ใช้ `.venv/bin/python` จากรากโปรเจกต์: `options_engine.py` → `analog_engine.py` → `scenario_model.py` → `make_report.py` ผลดิบอยู่ใน `out/` (รวมสำเนาตาราง option ที่ใช้ `option_chain_used.csv`) หน้าเว็บ `mu_scenarios.html`, ภาพ `mu_scenarios.png` ผลดึงข้อมูลสด ถ้ารันใหม่ตัวเลขจะเปลี่ยนตามวัน",
        "",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    data = build_data()
    (OUT / "chart_data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1))
    write_png(data)
    write_html(data)
    write_report(data)
    print("ok", data["rank"], {k: data["scen"][k]["p"] for k in data["rank"]})
