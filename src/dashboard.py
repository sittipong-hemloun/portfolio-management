"""Streamlit dashboard: a window onto the evidence pack, Ops diagnostics, and Research Lab.

Run with `make app`. It only DISPLAYS what the CLI tools already computed plus the broker
positions in config/holdings.yaml. Nothing here scores, ranks, labels or recommends: tables
keep the file's order (the reader may click a header to sort), and colour is only ever the
sign of a profit/loss or an explicit rule/diagnostic status already computed on disk. Every
figure is dated with where it came from.
"""

from __future__ import annotations

import contextlib
import html
import importlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402
import yfinance as yf  # noqa: E402

import dashboard_common as dc  # noqa: E402
import dashboard_guide as dg  # noqa: E402
import dashboard_research as dr  # noqa: E402


def _reload_if_stale() -> None:
    """Reload sibling dashboard modules when edited while Streamlit is running."""
    mtimes: dict[str, float] = st.session_state.setdefault("_helper_mtimes", {})
    changed = False
    for mod in (dg, dc, dr):
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            continue
        mtime = Path(mod_file).stat().st_mtime
        if mtimes.get(mod.__name__) not in (None, mtime):
            changed = True
        mtimes[mod.__name__] = mtime
    if changed or not hasattr(dc, "is_thai_mode"):
        importlib.reload(dg)
        importlib.reload(dc)
        importlib.reload(dr)


_reload_if_stale()
import edca as ed  # noqa: E402
import holdings as hd  # noqa: E402
import outcomes as oc  # noqa: E402
import review as rv  # noqa: E402
import runs as rn  # noqa: E402
from digest import _DEFAULT_COLS as FACT_COLS_DEFAULT  # noqa: E402
from digest import column_help  # noqa: E402
from etf_universe import universe_tickers  # noqa: E402

# Re-export for unit tests & backward compatibility
_is_pct = dc.is_pct

FUND_COLS_DEFAULT = [
    "n_holdings",
    "weight_covered",
    "rev_growth_lookthru",
    "rev_growth_wt",
    "rev_growth_med",
    "earnings_growth_lookthru",
    "earnings_growth_wt",
    "earnings_growth_med",
    "est_rev_growth_1y_lookthru",
    "est_eps_up90_1y_share",
    "est_eps_rev90_1y_med",
    "fmp_rec_chg_3m_wt",
    "earn_weight_7d",
    "next_earnings",
    "net_margin_wt",
    "net_margin_med",
    "roe_lookthru",
    "roe_wt",
    "roe_med",
    "profitable_share_of_covered",
    "fwd_pe_wt",
    "fwd_pe_med",
    "ps_wt",
    "ps_med",
    "ev_ebitda_wt",
    "ev_ebitda_med",
    "top3_weight",
    "rollup_method",
]
_IDENTITY = {"name", "sub_sector", "group", "benchmark", "quote_date", "error", "facts_error"}

WORKSPACES: dict[str, list[str]] = {
    "Daily Ops": ["Portfolio", "Pillar Health", "Review", "Watch", "EDCA"],
    "Evidence Pack": ["Fundamentals", "ETF Facts", "Macro", "History", "Pack Reports"],
    "Research & Track": ["Beat-QQQ Lab", "Outcomes", "Glossary"],
}

_WORKSPACE_LABELS_TH: dict[str, str] = {
    "Daily Ops": "ดูแลพอร์ต",
    "Evidence Pack": "ข้อมูลตลาด",
    "Research & Track": "วิจัย & ศัพท์",
}

_PAGE_LABELS_TH: dict[str, str] = {
    "Portfolio": "ภาพรวมพอร์ต",
    "Pillar Health": "ตรวจสุขภาพกองทุน",
    "Review": "เช็กกฎพอร์ต",
    "Watch": "แจ้งเตือนราคา",
    "EDCA": "ออมรายเดือน (EDCA)",
    "Fundamentals": "พื้นฐานธุรกิจ",
    "ETF Facts": "ราคาและแนวโน้ม",
    "Macro": "ภาพรวมเศรษฐกิจ",
    "History": "กราฟย้อนหลัง",
    "Pack Reports": "รายงานฉบับเต็ม",
    "Beat-QQQ Lab": "ห้องทดลองเทียบ QQQ",
    "Outcomes": "ตรวจผลลัพธ์ที่ผ่านมา",
    "Glossary": "พจนานุกรมคำศัพท์",
}


# ---------------------------------------------------------------- cached loaders
@st.cache_data(ttl=60)
def _review_doc() -> dict[str, Any]:
    dec_path = _ROOT / "data" / "review_decisions.json"
    md_path = _ROOT / "data" / "review.md"
    changes_path = _ROOT / "analysis" / "target_changes.csv"
    decisions: dict[str, Any] = {}
    md_text = ""
    changes = pd.DataFrame()
    if dec_path.exists():
        with contextlib.suppress(Exception):
            decisions = json.loads(dec_path.read_text(encoding="utf-8"))
    if md_path.exists():
        with contextlib.suppress(Exception):
            md_text = md_path.read_text(encoding="utf-8")
    if changes_path.exists():
        with contextlib.suppress(Exception):
            changes = pd.read_csv(changes_path)
    return {"decisions": decisions, "md": md_text, "changes": changes}


@st.cache_data(ttl=60)
def _watch_doc() -> dict[str, Any]:
    csv_path = _ROOT / "data" / "watch.csv"
    md_path = _ROOT / "data" / "watch.md"
    cfg_path = _ROOT / "config" / "watch.yaml"
    df = pd.DataFrame()
    md_text = ""
    cfg: dict[str, Any] = {}
    if csv_path.exists():
        with contextlib.suppress(Exception):
            df = pd.read_csv(csv_path)
    if md_path.exists():
        with contextlib.suppress(Exception):
            md_text = md_path.read_text(encoding="utf-8")
    if cfg_path.exists():
        with contextlib.suppress(Exception), open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    return {"df": df, "md": md_text, "config": cfg}


@st.cache_data(ttl=60)
def _edca_doc() -> dict[str, Any]:
    cfg_path = _ROOT / "config" / "edca.yaml"
    ledger_path = _ROOT / "analysis" / "edca" / "ledger.csv"
    md_path = _ROOT / "data" / "edca.md"
    cfg: dict[str, Any] = {}
    plan, plan_error = None, ""
    ledger = pd.DataFrame()
    md_text = ""
    if cfg_path.exists():
        with contextlib.suppress(Exception), open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        try:
            plan = ed.load_plan(cfg_path)
        except (OSError, ValueError) as exc:
            plan_error = str(exc)
    if ledger_path.exists():
        with contextlib.suppress(Exception):
            ledger = ed.read_ledger(ledger_path)  # any ledger version, in LEDGER_COLS
    if md_path.exists():
        with contextlib.suppress(Exception):
            md_text = md_path.read_text(encoding="utf-8")
    return {"config": cfg, "plan": plan, "plan_error": plan_error, "ledger": ledger, "md": md_text}


def edca_summary(plan: ed.EdcaPlan | None, ledger: pd.DataFrame) -> dict[str, Any]:
    """The latest buy month's rows, the buy-back reserve after every recorded month,
    and the funds the plan bought against the review. Facts from the ledger."""
    out: dict[str, Any] = {"month": None, "this_month": pd.DataFrame(), "against_review": []}
    start = plan.reserve_start_usd if plan is not None else None
    out["reserve_usd"], out["unconfirmed"] = ed.reserve_balance(ledger, start)
    if ledger.empty or "buy_month" not in ledger or ledger["buy_month"].dropna().empty:
        return out
    month = str(ledger["buy_month"].dropna().astype(str).max())
    this = ledger[ledger["buy_month"].astype(str) == month]
    against = this[this["status"].astype(str).str.contains("review ignored", regex=False)]
    out.update(month=month, this_month=this, against_review=sorted(set(against["ticker"])))
    return out


def edca_cycle_rules(plan: ed.EdcaPlan | None) -> dict[str, str]:
    """The owner's take-profit / deploy levels in words, or 'not set'."""
    tp = plan.take_profit if plan is not None else None
    dep = plan.deploy if plan is not None else None
    return {
        "Take profit": (
            f"> {tp.level:.0%} above SMA200 → sell {tp.sell_fraction:.0%}" if tp else "not set"
        ),
        "Deploy": (
            f"≥ {dep.level:.0%} below 252-day high → spend {dep.fraction:.0%} of reserve"
            if dep
            else "not set"
        ),
    }


def edca_policy_text(plan: ed.EdcaPlan | None) -> str:
    """What the plan does with a fund the review blocks, in one sentence."""
    if plan is not None and plan.on_blocked == "buy":
        return (
            "on_blocked: buy — the plan buys by the EDCA rule even when make review says "
            "WAIT / SELL / FROZEN; rows marked 'review ignored' are bought against the review."
        )
    return "on_blocked: hold — the plan buys only funds make review rates HOLD or ADD."


_CYCLE_HEADING = "### รอบขายทำกำไร / เงินสำรอง"


def edca_cycle_section(md_text: str) -> str:
    """The take-profit / reserve lines `make edca` wrote under its cycle heading (the
    levels that would trigger, the reserve before / after, warnings), or ''."""
    if _CYCLE_HEADING not in md_text:
        return ""
    body = md_text.split(_CYCLE_HEADING, 1)[1].lstrip("\n")
    return body.split("\n\n", 1)[0].strip()


@st.cache_data(ttl=60)
def _outcomes_doc() -> dict[str, Any]:
    csv_path = _ROOT / "data" / "outcomes.csv"
    md_path = _ROOT / "data" / "outcomes.md"
    df = pd.DataFrame()
    md_text = ""
    if csv_path.exists():
        with contextlib.suppress(Exception):
            df = pd.read_csv(csv_path)
    if md_path.exists():
        with contextlib.suppress(Exception):
            md_text = md_path.read_text(encoding="utf-8")
    return {"df": df, "md": md_text}


@st.cache_data(ttl=60)
def _holdings_doc() -> dict[str, Any]:
    return hd.load_holdings()


@st.cache_data(ttl=60)
def _run(run_date: str) -> rn.Run:
    return rn.load_run(run_date)


@st.cache_data(ttl=60)
def _history(metric: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    return rn.facts_history(metric, list(tickers))


@st.cache_data(ttl=60)
def _fund_history(metric: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    return rn.fundamentals_history(metric, list(tickers))


@st.cache_data(ttl=300, show_spinner="Fetching daily bars from yfinance...")
def _fetch_closes(tickers: tuple[str, ...]) -> dict[str, Any]:
    """{ticker: (date, close)} from yfinance daily bars; failures land in `errors`."""
    closes, errors = {}, {}
    for tk in tickers:
        try:
            got = hd.last_close(yf.Ticker(tk).history(period="5d"))
        except Exception as e:
            errors[tk] = f"{type(e).__name__}: {e}"
            continue
        if got is None:
            errors[tk] = "no priced bar returned"
        else:
            closes[tk] = got
    return {"closes": closes, "errors": errors}


@st.cache_data(ttl=300, show_spinner="Fetching two years of daily bars from yfinance...")
def _fetch_history(tickers: tuple[str, ...], period: str = "2y") -> dict[str, Any]:
    """{"closes": wide auto-adjusted daily closes, "errors": {ticker: message}}."""
    try:
        raw = yf.download(
            list(tickers), period=period, interval="1d", auto_adjust=True, progress=False
        )["Close"]
    except Exception as e:
        return {
            "closes": pd.DataFrame(),
            "errors": {t: f"{type(e).__name__}: {e}" for t in tickers},
        }
    closes = raw.to_frame(tickers[0]) if isinstance(raw, pd.Series) else raw
    errors = {
        t: "no priced bar returned" for t in tickers if t not in closes or closes[t].dropna().empty
    }
    return {"closes": closes.drop(columns=list(errors), errors="ignore"), "errors": errors}


# ---------------------------------------------------------------- sidebar
def _sidebar(run_dates: list[str]) -> tuple[rn.Run, str]:
    st.sidebar.markdown(
        '<div class="pf-brand">'
        '<div class="pf-brand-title">Portfolio Workbench</div>'
        '<div class="pf-brand-sub">Evidence-first · Facts only</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    st.sidebar.markdown(
        '<div class="pf-section-label">ภาษา / Display</div>', unsafe_allow_html=True
    )
    st.sidebar.radio(
        "Display language",
        ["ไทย (เข้าใจง่าย)", "English (Tech)"],
        index=0,
        horizontal=True,
        key="ui_lang",
        label_visibility="collapsed",
    )
    thai = dc.is_thai_mode()

    st.sidebar.markdown(
        f'<div class="pf-section-label">{"หมวดเมนู" if thai else "Workspace"}</div>',
        unsafe_allow_html=True,
    )
    workspace = st.sidebar.radio(
        "Workspace",
        list(WORKSPACES.keys()),
        horizontal=True,
        format_func=lambda k: _WORKSPACE_LABELS_TH[k] if thai else k,
        label_visibility="collapsed",
    )
    st.sidebar.markdown(
        f'<div class="pf-section-label">{"เลือกหน้า" if thai else "Pages"}</div>',
        unsafe_allow_html=True,
    )
    page = st.sidebar.radio(
        "Page",
        WORKSPACES[workspace],
        format_func=lambda k: _PAGE_LABELS_TH[k] if thai else k,
        label_visibility="collapsed",
    )

    st.sidebar.divider()
    st.sidebar.markdown('<div class="pf-section-label">Evidence Pack</div>', unsafe_allow_html=True)
    run_date = st.sidebar.selectbox(
        "Run date", list(reversed(run_dates)), index=0, label_visibility="collapsed"
    )
    if st.sidebar.button("Reload files", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    run = _run(run_date)
    meta = run.meta
    today = date.today().isoformat()
    if run_date != today:
        st.sidebar.warning(
            f"Pack is from {run_date} (today is {today}). Run `make brief` to refresh."
        )
    st.sidebar.caption(
        f"ETFs: {meta.get('n_etfs', '?')} · git `{str(meta.get('git_sha', '?'))[:7]}`"
        + (" (dirty)" if meta.get("git_dirty") else "")
        + (f"\nas-of: {meta['as_of']}" if meta.get("as_of") else "")
    )
    if run.facts is not None and "quote_date" in run.facts:
        qd = run.facts["quote_date"].dropna()
        if not qd.empty:
            st.sidebar.caption(f"Price bars: {qd.min()} → {qd.max()}")

    with st.sidebar.expander("Data freshness", expanded=False):
        fresh = dc.collect_freshness(
            run_date,
            holdings_doc=_holdings_doc(),
            review_decisions=_review_doc().get("decisions"),
        )
        rows = "".join(dc.kv_row_html(item["source"], item["date"]) for item in fresh)
        st.markdown(rows, unsafe_allow_html=True)

    return run, page


# ---------------------------------------------------------------- Portfolio page
def _build_held_status_strip(tickers: list[str], run: rn.Run) -> pd.DataFrame:
    """Cross-system factual status for held tickers from pillar_check, review, watch, catalysts."""
    pillar_df = dr.load_default_pillar_df()
    rev_rows = _review_doc().get("decisions", {}).get("rows", {})
    watch_df = _watch_doc().get("df", pd.DataFrame())
    cat_df = run.catalysts

    records: list[dict[str, Any]] = []
    for tk in tickers:
        row: dict[str, Any] = {"ticker": tk}
        if not pillar_df.empty and tk in pillar_df.index:
            p = pillar_df.loc[tk]
            row["pillar_status"] = str(p.get("status", ""))
            flags = [
                str(p.get(k))
                for k in ("red_flags", "yellow_flags")
                if pd.notna(p.get(k)) and str(p.get(k)).lower() not in ("", "none", "nan")
            ]
            row["pillar_flags"] = "; ".join(flags) if flags else "none"
        else:
            row["pillar_status"] = "—"
            row["pillar_flags"] = "—"

        rv_row = rev_rows.get(tk, {})
        row["review_action"] = str(rv_row.get("action", "—")) if rv_row else "—"

        if not watch_df.empty and "ticker" in watch_df.columns:
            w_sub = watch_df[watch_df["ticker"] == tk]
            n_trig = int(w_sub["met_latest"].astype(bool).sum()) if "met_latest" in w_sub else 0
            row["watch_alerts"] = f"{n_trig} triggered / {len(w_sub)}" if len(w_sub) else "none"
        else:
            row["watch_alerts"] = "—"

        if cat_df is not None and tk in cat_df.index:
            c = cat_df.loc[tk]
            row["earn_weight_7d"] = c.get("earn_weight_7d")
            row["next_earnings"] = (
                str(c.get("next_earnings")) if pd.notna(c.get("next_earnings")) else "none"
            )
        else:
            row["earn_weight_7d"] = float("nan")
            row["next_earnings"] = "—"
        records.append(row)
    return pd.DataFrame(records).set_index("ticker")


def _render_plain_thai_portfolio_summary(
    broker: pd.DataFrame,
    value: float,
    pnl_pct: float,
    acct: dict[str, Any],
) -> None:
    """One-card plain-Thai factual digest of the current portfolio & alerts (no advice)."""
    top_tk = str(broker["weight_pct"].idxmax())
    top_w = float(broker.loc[top_tk, "weight_pct"])
    pillar_df = dr.load_default_pillar_df()
    p_summ = dr.pillar_status_summary(pillar_df)
    watch_df = _watch_doc().get("df", pd.DataFrame())
    n_trig = (
        int(watch_df["met_latest"].astype(bool).sum())
        if not watch_df.empty and "met_latest" in watch_df.columns
        else 0
    )

    thb_txt = f" (ประมาณ {acct['value_thb']:,.0f} บาท)" if "value_thb" in acct else ""
    parts = [
        f"ตอนนี้พอร์ตถือทั้งหมด **{len(broker)} กองทุน** มูลค่ารวม **${value:,.2f}**{thb_txt} "
        f"(กำไร/ขาดทุนยังไม่รับรู้ **{pnl_pct:+.1f}%**) โดยกระจุกตัวมากสุดที่ **{top_tk} ({top_w:.1f}%)**"
    ]
    if not pillar_df.empty:
        reds = [r["ticker"] for r in p_summ["reds"]]
        yels = [y["ticker"] for y in p_summ["yellows"]]
        health_bits = []
        if reds:
            health_bits.append(f"สัญญาณอันตราย RED: **{', '.join(reds)}**")
        if yels:
            health_bits.append(f"เฝ้าระวัง YELLOW: **{', '.join(yels)}**")
        if not health_bits:
            health_bits.append("ทุกกองสถานะปกติ (OK)")
        parts.append("ผลตรวจสุขภาพกองทุนล่าสุด: " + " · ".join(health_bits))
    if not watch_df.empty:
        parts.append(
            f"แจ้งเตือนราคา: เข้าเงื่อนไขแล้ว **{n_trig}** จาก {len(watch_df)} รายการ "
            "(ดูคำอธิบายศัพท์ทั้งหมดได้ที่เมนู **วิจัย & ศัพท์ → พจนานุกรมคำศัพท์**)"
        )
    with st.container(border=True):
        st.markdown("**สรุปภาพรวมแบบอ่านง่าย**")
        for line in parts:
            st.markdown(f"- {line}")


def _tab_portfolio(run: rn.Run) -> None:
    doc = _holdings_doc()
    broker = hd.positions_frame(doc)
    acct = doc.get("account_totals", {})
    summed = hd.totals(broker)
    fx = doc.get("usd_thb")

    cost = acct.get("cost_usd", summed["cost_usd"])
    value = acct.get("value_usd", summed["value_usd"])
    pnl = acct.get("unrealized_pnl_usd", value - cost)
    pnl_pct = acct.get("unrealized_pnl_pct", (value - cost) / cost * 100 if cost else float("nan"))

    dc.render_page_header(
        "Daily Ops",
        "Portfolio & Risk",
        f"Broker snapshot from {doc.get('broker', 'broker')} (`config/holdings.yaml`) paired with "
        "cross-system diagnostics and offline risk context.",
        badges=[
            (f"Snapshot {str(doc.get('as_of', '?'))[:10]}", "neutral"),
            (f"Pack {run.date}", "info"),
        ],
        page_key="Portfolio",
    )

    # Hero KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True):
        st.metric("Value (USD)", f"{value:,.2f}")
        if "value_thb" in acct and fx:
            st.caption(f"≈ {acct['value_thb']:,.0f} THB (@ {fx})")
    with k2, st.container(border=True):
        st.metric("Cost (USD)", f"{cost:,.2f}")
    with k3, st.container(border=True):
        st.metric("Unrealized P/L (USD)", f"{pnl:+,.2f}", f"{pnl_pct:+.2f}%")
    with k4, st.container(border=True):
        st.metric("Positions", str(len(broker)))

    if dc.is_thai_mode() and not broker.empty:
        _render_plain_thai_portfolio_summary(broker, value, pnl_pct, acct)

    tab_over, tab_facts, tab_live = st.tabs(
        ["ภาพรวม & สัญญาณเตือน", "ข้อมูลราคาของกองที่ถือ", "เช็กราคาล่าสุด & ความเสี่ยง 2 ปี"]
        if dc.is_thai_mode()
        else ["Overview & Diagnostics", "Held ETF Facts", "Live Price & 2Y Risk"]
    )

    with tab_over:
        with st.container(border=True):
            st.markdown("**Broker positions**")
            shown = broker[[c for c in broker.columns if c != "name"] + ["name"]]
            styled = shown.style.map(dc.sign_colour, subset=["pnl_usd", "pnl_pct"])
            st.dataframe(
                styled,
                width="stretch",
                column_config={
                    "shares": st.column_config.NumberColumn("Shares", format="%.7f"),
                    "avg_cost_usd": st.column_config.NumberColumn("Avg Cost", format="%.4f"),
                    "cost_usd": st.column_config.NumberColumn("Cost", format="%.2f"),
                    "last_price_usd": st.column_config.NumberColumn("App Price", format="%.2f"),
                    "value_usd": st.column_config.NumberColumn("Value", format="%.2f"),
                    "pnl_usd": st.column_config.NumberColumn("P/L USD", format="%+.2f"),
                    "pnl_pct": st.column_config.NumberColumn("P/L %", format="%+.2f%%"),
                    "weight_pct": st.column_config.NumberColumn("Weight", format="%.2f%%"),
                    "name": st.column_config.Column("Name"),
                },
            )
            gaps = hd.account_total_gaps(doc)
            if any(abs(g) >= 0.05 for g in gaps.values()):
                st.warning(f"Positions do not add up to the broker's account totals: {gaps}")

        # Balanced 2-column visual row: Allocation + Offline 1Y Correlation
        v_left, v_right = st.columns([1, 1])
        with v_left, st.container(border=True):
            st.markdown("**Portfolio allocation (%)**")
            st.altair_chart(dc.allocation_bar_chart(broker), width="stretch")

        with v_right, st.container(border=True):
            st.markdown(f"**1Y return correlation (offline pack {run.date})**")
            held_in_corr = (
                [
                    t
                    for t in broker.index
                    if t in run.correlation_1y.index and t in run.correlation_1y.columns
                ]
                if run.correlation_1y is not None
                else []
            )
            if len(held_in_corr) >= 2 and run.correlation_1y is not None:
                st.altair_chart(
                    dc.corr_heatmap_chart(
                        run.correlation_1y.loc[held_in_corr, held_in_corr], height=180
                    ),
                    width="stretch",
                )
            else:
                st.info("Need at least 2 held tickers in pack `correlation_1y.csv`.")

        if not broker.empty:
            with st.container(border=True):
                st.markdown("**Cross-system diagnostics for held tickers**")
                st.caption(
                    "Latest outputs on disk from `make pillar-check`, `make review`, "
                    "`make watch`, and pack `catalysts.csv`."
                )
                strip = _build_held_status_strip(list(broker.index), run)
                styled_strip = (
                    dc.shown(strip)
                    .style.map(dc.pillar_status_color, subset=["pillar_status"])
                    .map(dc.action_colour, subset=["review_action"])
                )
                st.dataframe(styled_strip, column_config=dc.column_config(strip), width="stretch")

    with tab_facts, st.container(border=True):
        st.markdown(f"**Pack facts for held tickers ({run.date})**")
        not_covered = hd.missing_from_watchlist(broker.index, universe_tickers())
        in_pack = [] if run.facts is None else [t for t in broker.index if t in run.facts.index]
        if in_pack and run.facts is not None:
            cols = [c for c in FACT_COLS_DEFAULT if c in run.facts.columns]
            dc.render_table(run.facts.loc[in_pack, cols])
            letf_cols = [c for c in run.facts.columns if c.startswith("letf_")]
            levered = [
                t for t in in_pack if letf_cols and pd.notna(run.facts.loc[t, "letf_leverage"])
            ]
            if levered:
                st.markdown("**Leveraged / inverse ETF breakdown**")
                st.caption(
                    "Return vs leverage × underlying, split into path/volatility effect and costs, "
                    "plus annualized variance drag."
                )
                dc.render_table(run.facts.loc[levered, letf_cols])
        if not_covered:
            st.info(f"No facts for {', '.join(not_covered)}: not in `config/watchlist.yaml`.")
        stale = [t for t in broker.index if t not in not_covered and t not in in_pack]
        if stale:
            st.info(f"{', '.join(stale)} is in the watchlist but absent from pack {run.date}.")

    with tab_live:
        with st.container(border=True):
            st.markdown("**Recompute at latest yfinance daily bar**")
            st.caption(
                "Opt-in network call. Cross-check only (forming intraday bar while US market is open)."
            )
            if st.button("Fetch last daily bars"):
                st.session_state["closes"] = _fetch_closes(tuple(broker.index))
            got = st.session_state.get("closes")
            if got:
                closes = {tk: px for tk, (_, px) in got["closes"].items()}
                marked = hd.mark_to_prices(broker, closes)
                marked.insert(
                    0, "bar_date", [got["closes"].get(tk, (None,))[0] for tk in marked.index]
                )
                marked.insert(1, "app_price_usd", broker["last_price_usd"])
                st.dataframe(
                    marked.style.map(dc.sign_colour, subset=["pnl_usd", "pnl_pct"]),
                    width="stretch",
                    column_config={
                        "bar_date": st.column_config.Column("Bar Date"),
                        "price_usd": st.column_config.NumberColumn("yf Last Bar", format="%.2f"),
                        "app_price_usd": st.column_config.NumberColumn("App Price", format="%.2f"),
                        "cost_usd": st.column_config.NumberColumn("Cost", format="%.2f"),
                        "value_usd": st.column_config.NumberColumn("Value", format="%.2f"),
                        "pnl_usd": st.column_config.NumberColumn("P/L USD", format="%+.2f"),
                        "pnl_pct": st.column_config.NumberColumn("P/L %", format="%+.2f%%"),
                        "weight_pct": st.column_config.NumberColumn("Weight", format="%.2f%%"),
                    },
                )
                if got["errors"]:
                    st.error(
                        "No price for: " + "; ".join(f"{t} ({m})" for t, m in got["errors"].items())
                    )
                else:
                    t = hd.totals(marked)
                    st.caption(
                        f"Total {t['value_usd']:,.2f} USD vs cost {t['cost_usd']:,.2f}: "
                        f"{t['pnl_usd']:+,.2f} USD ({t['pnl_pct']:+.2f}%)."
                    )

        _portfolio_risk_section(broker)


def _portfolio_risk_section(broker: pd.DataFrame) -> None:
    with st.container(border=True):
        st.markdown("**Risk of the current mix (live 2Y history)**")
        st.caption(
            "Opt-in network call: replays today's weights over the trailing common 2Y window "
            "(daily rebalanced). Describes the mix, not realised P&L."
        )
        if st.button("Fetch daily history"):
            st.session_state["history"] = _fetch_history(tuple(broker.index))
        got = st.session_state.get("history")
        if not got:
            return
        if got["errors"]:
            st.error("No history for: " + "; ".join(f"{t} ({m})" for t, m in got["errors"].items()))
            return
        closes = got["closes"][list(broker.index)]
        last = {t: float(closes[t].dropna().iloc[-1]) for t in broker.index}
        weights = (hd.mark_to_prices(broker, last)["weight_pct"] / 100).to_dict()
        rets = hd.aligned_returns(closes)
        per, summ = hd.portfolio_risk(rets, weights)
        st.caption(
            f"{summ['n_days']} common trading days, {summ['start']} → {summ['end']} "
            "(youngest holding sets the start)."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Annualised volatility", f"{summ['ann_vol']:.1%}")
        c2.metric("Max drawdown of mix", f"{summ['max_drawdown']:.1%}")
        c3.metric("Worst 21-day return", f"{summ['worst_21d']:.1%}")
        st.dataframe(
            per * [100, 100, 100, 1],
            width="stretch",
            column_config={
                "weight": st.column_config.NumberColumn("Weight", format="%.1f%%"),
                "ann_vol": st.column_config.NumberColumn("Ann. Vol", format="%.1f%%"),
                "risk_share": st.column_config.NumberColumn(
                    "Share of Risk",
                    format="%.1f%%",
                    help="Share of the mix's variance from this position; sums to 100%.",
                ),
                "corr_to_portfolio": st.column_config.NumberColumn("Corr to Mix", format="%.2f"),
            },
        )
        cl, cr = st.columns(2)
        with cl:
            st.altair_chart(dc.weight_vs_risk_chart(per), width="stretch")
        with cr:
            st.altair_chart(dc.corr_heatmap_chart(rets.corr(), height=250), width="stretch")


# ---------------------------------------------------------------- Evidence Pack pages
def _tab_fundamentals(run: rn.Run) -> None:
    if run.fundamentals is None:
        dc.render_page_header(
            "Evidence Pack",
            "Business Demand & Valuation",
            "Look-through constituent revenue growth, profitability, analyst ratings, and multiples.",
            badges=[(f"Pack {run.date}", "neutral")],
        )
        st.info(f"The {run.date} pack has no fundamentals (made with --no-fundamentals).")
        return
    from fundamentals import LEGACY_ROLLUP_METHOD  # local: keeps app start-up light

    fund = run.fundamentals
    if "rollup_method" not in fund:
        fund = fund.assign(rollup_method=LEGACY_ROLLUP_METHOD)
    methods = sorted(fund["rollup_method"].dropna().unique())

    dc.render_page_header(
        "Evidence Pack",
        "Business Demand & Valuation",
        "Look-through constituent fundamentals (`*_lookthru`), FMP rating changes, and upcoming "
        "earnings catalysts. Compare weighted (`_wt`) against median (`_med`).",
        badges=[
            (f"Pack {run.date}", "info"),
            (", ".join(methods) or "unknown", "neutral"),
        ],
        page_key="Fundamentals",
    )

    extra_parts = [fund]
    seen_cols = set(fund.columns)
    for src_df in (run.fmp_ratings, run.analyst_trends, run.catalysts):
        if src_df is not None:
            new_cols = [c for c in src_df.columns if c not in seen_cols]
            if new_cols:
                extra_parts.append(src_df[new_cols].reindex(fund.index))
                seen_cols.update(new_cols)
    if run.facts is not None:
        id_cols = [c for c in ("name", "group") if c in run.facts.columns and c not in seen_cols]
        if id_cols:
            extra_parts.insert(0, run.facts[id_cols].reindex(fund.index))
    fund = pd.concat(extra_parts, axis=1).copy()

    with st.container(border=True):
        left, mid = st.columns([1, 2])
        groups = (
            left.multiselect("Group", sorted(fund["group"].dropna().unique()), key="fund_groups")
            if "group" in fund.columns
            else []
        )
        query = mid.text_input("Find ETF or name", "", key="fund_query").strip().lower()
        view = fund
        if groups:
            view = view[view["group"].isin(groups)]
        if query:
            hit = view.index.astype(str).str.lower().str.contains(query, regex=False)
            if "name" in view.columns:
                hit = hit | view["name"].fillna("").str.lower().str.contains(query, regex=False)
            view = view[hit]
        st.caption(
            f"Showing {len(view)} of {len(fund)} ETFs (file order; click any header to sort)."
        )

    tab_tbl, tab_map, tab_hold = st.tabs(
        ["Fundamentals Table", "Growth vs Valuation Map", "Constituent Drill-Down"]
    )

    with tab_tbl, st.container(border=True):
        options = list(view.columns)
        with st.expander("Choose columns"):
            cols = st.multiselect(
                "Columns",
                options,
                default=[c for c in ["name", "group", *FUND_COLS_DEFAULT] if c in options],
                key="fund_cols",
                label_visibility="collapsed",
            )
        if cols:
            dc.render_table(view[cols])
            dc.legend_for_shown(cols)

    with tab_map, st.container(border=True):
        gv_chart = dc.growth_valuation_chart(view)
        if gv_chart is not None:
            st.caption(
                "Descriptive scatter (no score or rank). Bubble size = `weight_covered`. "
                "Very low P/E paired with extreme growth can indicate a cyclical peak trap."
            )
            st.altair_chart(gv_chart, width="stretch")
        else:
            st.info("Need `est_rev_growth_1y_lookthru` and `fwd_pe_wt` to render the map.")

    with tab_hold, st.container(border=True):
        if run.constituents is not None and not run.constituents.empty:
            pick = st.selectbox("Select ETF", list(fund.index), key="fund_pick")
            rows = run.constituents[run.constituents["etf"] == pick].drop(columns=["etf"])
            dc.render_table(rows.reset_index(drop=True), hide_index=True)
        else:
            st.info("No constituent table in this pack.")


def _tab_facts(run: rn.Run) -> None:
    dc.render_page_header(
        "Evidence Pack",
        "ETF Price, Trend & Momentum",
        "Watchlist return horizons, moving-average trend gates, volatility, liquidity, and RRG coordinates.",
        badges=[(f"Pack {run.date}", "info")],
        page_key="ETF Facts",
    )
    if run.facts is None:
        st.info(f"The {run.date} pack has no facts.csv.")
        return

    f = run.facts
    with st.container(border=True):
        left, mid = st.columns([1, 2])
        groups = left.multiselect("Group", sorted(f["group"].dropna().unique()))
        query = mid.text_input("Find ticker or name", "").strip().lower()
        view = f
        if groups:
            view = view[view["group"].isin(groups)]
        if query:
            hit = view.index.str.lower().str.contains(query, regex=False) | view["name"].fillna(
                ""
            ).str.lower().str.contains(query, regex=False)
            view = view[hit]
        st.caption(f"Showing {len(view)} of {len(f)} ETFs (file order; hover headers for units).")
        if "error" in f and f["error"].notna().any():
            bad = list(f.index[f["error"].notna()])
            st.warning(f"Rows with no metrics: {', '.join(bad)} (see the `error` column).")

    tab_tbl, tab_rrg, tab_corr = st.tabs(
        ["Facts Table", "RRG Quadrant Map", "1Y Correlation Explorer"]
    )

    with tab_tbl, st.container(border=True):
        options = list(f.columns)
        with st.expander("Choose columns"):
            cols = st.multiselect(
                "Columns",
                options,
                default=[c for c in FACT_COLS_DEFAULT if c in f.columns],
                label_visibility="collapsed",
            )
        if cols:
            dc.render_table(view[cols])
            dc.legend_for_shown(cols)

    with tab_rrg, st.container(border=True):
        rrg = dc.rrg_quadrant_chart(view)
        if rrg is not None:
            st.caption("Trailing RS-Ratio vs RS-Momentum vs benchmark. Dashed lines mark 100/100.")
            st.altair_chart(rrg, width="stretch")
        else:
            st.info("No RRG coordinates available for the filtered rows.")

    with tab_corr, st.container(border=True):
        if run.correlation_1y is not None and not run.correlation_1y.empty:
            all_tks = list(run.correlation_1y.index)
            held = [t for t in hd.positions_frame(_holdings_doc()).index if t in all_tks]
            default_sel = held + [t for t in all_tks[:8] if t not in held]
            sel = st.multiselect(
                "Select ETFs to compare", all_tks, default=default_sel[:10], key="corr_pick"
            )
            if len(sel) >= 2:
                st.altair_chart(
                    dc.corr_heatmap_chart(run.correlation_1y.loc[sel, sel]),
                    width="stretch",
                )
        else:
            st.info("No `correlation_1y.csv` in this pack.")


def _macro_proxy_row(macro_df: pd.DataFrame, proxy: str) -> pd.Series | None:
    if "proxy" not in macro_df.columns:
        return None
    hit = macro_df[macro_df["proxy"] == proxy]
    return hit.iloc[0] if not hit.empty else None


def _tab_macro(run: rn.Run) -> None:
    thai = dc.is_thai_mode()
    dc.render_page_header(
        "Evidence Pack",
        "Macro Environment & Spreads",
        "Rates, credit stress, volatility, and real-economy proxies. Spreads are plain subtraction.",
        badges=[(f"Pack {run.date}", "info")],
        page_key="Macro",
    )
    if run.macro is None:
        st.info(f"The {run.date} pack has no macro.csv.")
        return

    m = run.macro
    ratios = run.macro_ratios or {}

    def _card_metric(
        col: Any,
        label: str,
        proxy: str | None = None,
        ratio_key: str | None = None,
        fmt: str = "{:.2f}",
        delta_fmt: str = "{:+.2f} (1m)",
    ) -> None:
        if proxy is not None:
            r = _macro_proxy_row(m, proxy)
            if r is None or pd.isna(r.get("last")):
                col.metric(label, "—")
                return
            val = fmt.format(float(r["last"]))
            chg = r.get("chg_1m")
            delta = delta_fmt.format(float(chg)) if pd.notna(chg) else None
            col.metric(label, val, delta, delta_color="off")
        elif ratio_key is not None and ratio_key in ratios and ratios[ratio_key] is not None:
            col.metric(label, fmt.format(float(ratios[ratio_key])))
        else:
            col.metric(label, "—")

    # 3 distinct category cards side-by-side for 3-second macro scanning
    g1, g2, g3 = st.columns(3)
    with g1, st.container(border=True):
        st.markdown("**ดอกเบี้ยและต้นทุนเงิน**" if thai else "**Rates & Yield Curve**")
        if thai:
            st.caption("ดอกเบี้ยยิ่งสูง หุ้นกลุ่มเติบโตมักถูกกดดัน")
        c1, c2 = st.columns(2)
        _card_metric(c1, "พันธบัตร 10 ปี" if thai else "US 10Y", proxy="^TNX", fmt="{:.2f}%")
        _card_metric(
            c2,
            "ดอกเบี้ยแท้จริง 10 ปี" if thai else "Real 10Y",
            ratio_key="real_10y_yield",
            fmt="{:.2f}%",
        )
        c3, c4 = st.columns(2)
        _card_metric(
            c3,
            "ส่วนต่าง 10Y−13W" if thai else "10Y − 13W",
            ratio_key="10y_minus_13w_bp",
            fmt="{:+.0f} bp",
        )
        _card_metric(c4, "ดอกเบี้ย Fed" if thai else "Fed Funds", proxy="DFF", fmt="{:.2f}%")

    with g2, st.container(border=True):
        st.markdown("**ความกลัวและตลาดสินเชื่อ**" if thai else "**Volatility & Credit**")
        if thai:
            st.caption("VIX < 20 ตลาดสงบ · HY OAS พุ่งสูง = กังวลหนี้เสีย")
        c1, c2 = st.columns(2)
        _card_metric(c1, "ดัชนีความกลัว (VIX)" if thai else "VIX", proxy="^VIX", fmt="{:.2f}")
        _card_metric(
            c2, "ส่วนต่างหุ้นกู้เสี่ยงสูง" if thai else "HY OAS", ratio_key="hy_oas_bp", fmt="{:.0f} bp"
        )
        c3, c4 = st.columns(2)
        _card_metric(
            c3, "ความเครียดการเงิน" if thai else "Stress (STLFSI4)", proxy="STLFSI4", fmt="{:+.2f}"
        )
        _card_metric(c4, "HYG / LQD (1m)", ratio_key="hyg_lqd_chg_1m", fmt="{:+.2%}")

    with g3, st.container(border=True):
        st.markdown("**ดอลลาร์และสินค้าโภคภัณฑ์**" if thai else "**Dollar & Commodities**")
        if thai:
            st.caption("DXY = ความแข็งดอลลาร์ · Copper/Gold ขึ้น = เศรษฐกิจคึกคัก")
        c1, c2 = st.columns(2)
        _card_metric(
            c1, "ดอลลาร์ (DXY)" if thai else "US Dollar (DXY)", proxy="DX-Y.NYB", fmt="{:.2f}"
        )
        _card_metric(
            c2,
            "ทองแดง/ทองคำ (1m)" if thai else "Copper / Gold (1m)",
            ratio_key="copper_gold_chg_1m",
            fmt="{:+.1%}",
        )
        c3, c4 = st.columns(2)
        _card_metric(
            c3, "ทองคำ" if thai else "Gold", proxy="GC=F", fmt="${:,.0f}", delta_fmt="{:+,.0f} (1m)"
        )
        _card_metric(c4, "น้ำมัน WTI" if thai else "WTI Crude", proxy="CL=F", fmt="${:.2f}")

    tab_all, tab_ratios = st.tabs(["All Macro Proxies", "Derived Spreads & Ratios"])
    with tab_all, st.container(border=True):
        dc.render_table(m, hide_index=True)
    with tab_ratios, st.container(border=True):
        if ratios:
            ratio_df = pd.DataFrame([{"metric": k, "value": v} for k, v in ratios.items()])
            st.dataframe(ratio_df, width="stretch", hide_index=True)
            with st.expander("Raw macro_ratios.json"):
                st.json(ratios)
        else:
            st.info("No `macro_ratios.json` in this pack.")


def _tab_history(run: rn.Run) -> None:
    dc.render_page_header(
        "Evidence Pack",
        "Historical Series",
        "Track price/trend metrics across live runs or fundamental drift across runs + weekly snapshots.",
        badges=[(f"Latest {run.date}", "info")],
        page_key="History",
    )

    held_all = list(hd.positions_frame(_holdings_doc()).index)
    with st.container(border=True):
        source = st.radio(
            "Dataset",
            ["Price & Trend (facts.csv)", "Business Fundamentals (runs + snapshots)"],
            horizontal=True,
        )

        if source.startswith("Price"):
            if run.facts is None:
                st.info(f"The {run.date} pack has no facts.csv.")
                return
            f = run.facts
            metrics = [c for c in f.columns if c not in _IDENTITY and dc.is_numeric(f[c])]
            held = [t for t in held_all if t in f.index]
            left, mid = st.columns([1, 2])
            default_metric = "ret_1m" if "ret_1m" in metrics else metrics[0]
            metric = left.selectbox("Metric", metrics, index=metrics.index(default_metric))
            tickers = mid.multiselect("ETFs", list(f.index), default=held)
            if not tickers:
                st.info("Pick at least one ETF.")
                return
            hist = _history(metric, tuple(tickers))
            if hist.empty:
                since = rn.ta.FACTS_COMPARABLE_SINCE.get(metric)
                if since:
                    st.info(
                        f"`{metric}` changed formula in facts_method {since}; only packs from "
                        f"{since} on are charted."
                    )
                else:
                    st.info("No run has that metric for these ETFs.")
                return
        else:
            if run.fundamentals is None:
                st.info(f"The {run.date} pack has no fundamentals.csv.")
                return
            fd = run.fundamentals
            metrics = [c for c in fd.columns if dc.is_numeric(fd[c])]
            held = [t for t in held_all if t in fd.index]
            left, mid = st.columns([1, 2])
            default_m = (
                "est_rev_growth_1y_lookthru"
                if "est_rev_growth_1y_lookthru" in metrics
                else metrics[0]
            )
            metric = left.selectbox("Fundamental metric", metrics, index=metrics.index(default_m))
            tickers = mid.multiselect("ETFs", list(fd.index), default=held)
            if not tickers:
                st.info("Pick at least one ETF.")
                return
            hist = _fund_history(metric, tuple(tickers))
            if hist.empty:
                st.info(
                    "No comparable observations for that metric/ETF set (weighted multiples filter "
                    "to `v2-harmonic` runs only)."
                )
                return

    with st.container(border=True):
        tip = dc.extra_help(metric) or column_help(metric) or ""
        is_p = dc.is_pct(metric)
        st.caption(
            f"**{dc.column_label(metric)}** (`{metric}`)"
            + (f" — {tip}" if tip else "")
            + f" · {len(hist)} observation(s)."
        )
        plot = hist * 100.0 if is_p else hist
        melted = plot.reset_index(names="date").melt(
            id_vars="date", var_name="ticker", value_name="value"
        )
        chart = dc.style_chart(
            alt.Chart(melted.dropna(subset=["value"]))
            .mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2.4)
            .encode(
                x=alt.X("date:N", title="Date"),
                y=alt.Y(
                    "value:Q",
                    title=f"{dc.column_label(metric)} (%)" if is_p else dc.column_label(metric),
                ),
                color=alt.Color("ticker:N", title="ETF"),
                tooltip=[
                    alt.Tooltip("date:N", title="Date"),
                    alt.Tooltip("ticker:N", title="ETF"),
                    alt.Tooltip("value:Q", title=dc.column_label(metric), format=".2f"),
                ],
            )
            .properties(height=360)
        )
        st.altair_chart(chart, width="stretch")
        with st.expander("Values table"):
            st.dataframe(plot.T, width="stretch")


def _tab_reports(run: rn.Run) -> None:
    reports = run.report_files or {}
    dc.render_page_header(
        "Evidence Pack",
        "Pack Reports & Price Prior",
        "Written briefs and deterministic digests attached to the selected evidence pack.",
        badges=[(f"Pack {run.date}", "info"), (f"{len(reports)} docs", "neutral")],
        page_key="Pack Reports",
    )
    if run.prior is not None and not run.prior.empty:
        with st.expander("Price-history prior table (prior.csv)", expanded=False):
            st.caption(
                "Price-history percentile from `prior_signals` in `config/run.yaml`. Evidence only."
            )
            dc.render_table(run.prior)
    if not reports:
        st.info(f"No markdown reports found in `analysis/runs/{run.date}/`.")
        return
    pick = st.selectbox("Select document", list(reports.keys()), index=0)
    path = reports[pick]
    with contextlib.suppress(Exception):
        dc.render_prose(
            path.read_text(encoding="utf-8"),
            source_label=f"analysis/runs/{run.date}/{path.name}",
        )


# ---------------------------------------------------------------- Ops pages (Review, Watch, EDCA)
def _render_review_card(ticker: str, r: dict[str, Any]) -> None:
    thai = dc.is_thai_mode()
    action = str(r.get("action", "—")).upper()
    tone = dc.status_tone(action)
    action_label = dg.explain_action_label(action, thai)
    weight = str(r.get("weight", "") or "")
    why_raw = r.get("why")
    why_txt = dg.explain_review_why_th(str(why_raw)) if (thai and why_raw) else why_raw
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'margin-bottom:0.45rem;">'
            f'<div><span style="font-size:1.08rem;font-weight:700;color:#0F172A;">'
            f"{html.escape(ticker)}</span>"
            + (
                f'<span style="margin-left:0.6rem;font-size:0.84rem;color:#475569;">'
                f"{html.escape(weight)}</span>"
                if weight
                else ""
            )
            + f"</div>{dc.pill_html(action_label, tone)}</div>",
            unsafe_allow_html=True,
        )
        fields = [
            ("สาเหตุ" if thai else "Why", why_txt),
            ("เงื่อนไขผ่านเกณฑ์" if thai else "Flip to pass", r.get("flip")),
            ("หากปลดพัก" if thai else "If unfrozen", r.get("if_unfrozen")),
            ("สถิติกฎในอดีต" if thai else "Gate record", r.get("gate_record")),
            ("เกณฑ์จุดออก" if thai else "Exit rule", r.get("exit")),
            ("อันดับโมเมนตัม" if thai else "Prior tercile", r.get("prior")),
            ("ตัวแทนที่ผ่านเกณฑ์" if thai else "Replace with", r.get("replace_with")),
        ]
        rows_html = [
            dc.kv_row_html(k, str(v))
            for k, v in fields
            if v is not None and str(v).strip() not in ("", "none", "no_exit_rule")
        ]
        if rows_html:
            st.markdown("".join(rows_html), unsafe_allow_html=True)


def _tab_review(run: rn.Run) -> None:
    data = _review_doc()
    decisions = data.get("decisions", {})
    md_text = data.get("md", "")
    changes: pd.DataFrame = data.get("changes", pd.DataFrame())
    price_date = decisions.get("price_date", "?")
    pack_date = decisions.get("pack_date", "?")

    dc.render_page_header(
        "Daily Ops",
        "Portfolio Review",
        "Rule-implied actions from `config/target.yaml` applied to `config/holdings.yaml`. "
        "Facts and arithmetic — never advice.",
        badges=[
            (f"Price {price_date}", "neutral"),
            (f"Pack {pack_date}", "info"),
        ],
        page_key="Review",
    )
    if not decisions and not md_text:
        st.info(
            "No review found in `data/review_decisions.json` or `data/review.md`. Run `make review`."
        )
        return

    rows = decisions.get("rows", {})
    if rows:
        df_sheet = pd.DataFrame.from_dict(rows, orient="index")
        df_sheet.index.name = "ticker"

        if "action" in df_sheet.columns:
            counts = df_sheet["action"].astype(str).str.upper().value_counts()
            cols_kpi = st.columns(5)
            for col, label in zip(cols_kpi, ("ADD", "HOLD", "WAIT", "SELL", "FROZEN"), strict=True):
                with col, st.container(border=True):
                    st.metric(label, str(int(counts.get(label, 0))))

        # Scannable per-ticker decision cards (no truncated cells!)
        tickers_all = list(rows.keys())
        n_cols = min(2, max(1, len(tickers_all)))
        for i in range(0, len(tickers_all), n_cols):
            cols_row = st.columns(n_cols)
            for col, tk in zip(cols_row, tickers_all[i : i + n_cols], strict=False):
                with col:
                    _render_review_card(str(tk), rows[tk])

        tab_ev, tab_raw, tab_swaps, tab_md = st.tabs(
            ["Pack Evidence", "Decision Table", "Target Swap Log", "Full Report (.md)"]
        )
        with tab_ev, st.container(border=True):
            tickers = [t for t in df_sheet.index if str(t).upper() != "CASH"]
            pack_dir = _ROOT / "analysis" / "runs" / run.date
            ev = rv.evidence_table(tickers, pack_dir)
            if ev is not None and not ev.empty:
                st.caption(
                    "Context facts from the evidence pack (no rule reads them directly): "
                    "SEC N-PORT 3M net flows, rating change, and 7-day constituent earnings weight."
                )
                dc.render_table(ev)
            else:
                st.info("No pack evidence rows available for reviewed funds.")

        with tab_raw, st.container(border=True):
            styled = df_sheet.style.map(
                dc.action_colour, subset=["action"] if "action" in df_sheet.columns else []
            )
            st.dataframe(styled, width="stretch")

        with tab_swaps, st.container(border=True):
            if not changes.empty:
                show_c = [
                    c
                    for c in [
                        "date",
                        "pack_date",
                        "out",
                        "in",
                        "weight",
                        "why",
                        "wait_level",
                        "exit_level",
                    ]
                    if c in changes.columns
                ]
                st.dataframe(changes[show_c], width="stretch", hide_index=True)
            else:
                st.info("No swaps logged in `analysis/target_changes.csv`.")

        with tab_md:
            if md_text:
                dc.render_prose(md_text, source_label="data/review.md")
            else:
                st.info("No `data/review.md` found.")
    elif md_text:
        dc.render_prose(md_text, source_label="data/review.md")


def _tab_watch(run: rn.Run) -> None:
    data = _watch_doc()
    df = data.get("df", pd.DataFrame())
    md_text = data.get("md", "")
    cfg = data.get("config", {})

    if df.empty and not md_text and not cfg:
        dc.render_page_header(
            "Daily Ops",
            "Watch Conditions & Alerts",
            "Owner-defined conditions from `config/watch.yaml` checked against recent closes.",
        )
        st.info("No watch conditions found. Run `make watch` first.")
        return

    if not df.empty:

        def _get_status(r: pd.Series) -> str:
            if bool(r.get("met_latest")):
                return "Triggered"
            dist = r.get("distance")
            if pd.notna(dist) and abs(float(dist)) <= 0.03:
                return "Near (<3%)"
            return "Normal"

        view_df = df.copy()
        view_df.insert(0, "status", view_df.apply(_get_status, axis=1))

        n_total = len(view_df)
        n_triggered = int((view_df["status"] == "Triggered").sum())
        n_near = int((view_df["status"] == "Near (<3%)").sum())
        n_normal = n_total - n_triggered - n_near

        badges: list[tuple[str, str]] = []
        if n_triggered:
            badges.append((f"{n_triggered} Triggered", "danger"))
        if n_near:
            badges.append((f"{n_near} Near", "warn"))
        badges.append((f"{n_total} Rules", "neutral"))

        dc.render_page_header(
            "Daily Ops",
            "Watch Conditions & Alerts",
            "Owner-defined price and breadth thresholds from `config/watch.yaml`, checked against "
            "completed closes. Facts only.",
            badges=badges,
            page_key="Watch",
        )

        c1, c2, c3, c4 = st.columns(4)
        with c1, st.container(border=True):
            st.metric("Total watched", str(n_total))
        with c2, st.container(border=True):
            st.metric("Triggered today", str(n_triggered))
        with c3, st.container(border=True):
            st.metric("Near level (<3%)", str(n_near))
        with c4, st.container(border=True):
            st.metric("Normal", str(n_normal))

        if n_triggered > 0:
            trig_rows = view_df[view_df["status"] == "Triggered"]
            items = [f"**{r['ticker']}** ({r['when']})" for _, r in trig_rows.iterrows()]
            st.error(f"**Triggered:** {', '.join(items)}")
        if n_near > 0:
            near_rows = view_df[view_df["status"] == "Near (<3%)"]
            items = [
                f"**{r['ticker']}** ({r['when']}, {r['distance']:+.1%})"
                for _, r in near_rows.iterrows()
                if pd.notna(r.get("distance"))
            ]
            st.warning(f"**Approaching (<3%):** {', '.join(items)}")

        with st.container(border=True):
            left, mid, right = st.columns([1, 1, 2])
            all_statuses = ["All", "Triggered", "Near (<3%)", "Normal"]
            sel_status = left.selectbox("Filter status", all_statuses, index=0)
            when_kinds = (
                sorted(view_df["when"].dropna().unique()) if "when" in view_df.columns else []
            )
            sel_when = mid.multiselect("Condition kind", when_kinds, default=[])
            query = right.text_input("Find ticker / note", "").strip().upper()

            filtered = view_df
            if sel_status != "All":
                filtered = filtered[filtered["status"] == sel_status]
            if sel_when:
                filtered = filtered[filtered["when"].isin(sel_when)]
            if query:
                hit = filtered["ticker"].str.upper().str.contains(query, regex=False)
                if "note" in filtered.columns:
                    hit = hit | filtered["note"].fillna("").str.upper().str.contains(
                        query, regex=False
                    )
                filtered = filtered[hit]

            disp_cols = [
                c
                for c in [
                    "status",
                    "ticker",
                    "when",
                    "level",
                    "value",
                    "distance",
                    "as_of",
                    "first_met_in_window",
                    "note",
                ]
                if c in filtered.columns
            ]
            styled = dc.shown(filtered[disp_cols]).style.map(
                dc.watch_status_color, subset=["status"]
            )
            st.dataframe(
                styled,
                column_config=dc.column_config(filtered[disp_cols]),
                width="stretch",
                hide_index=True,
            )

        if not view_df.dropna(subset=["distance"]).empty:
            with st.container(border=True):
                st.markdown("**Distance to condition level (%)**")
                st.caption("Colored by alert status; dashed line marks 0% threshold.")
                st.altair_chart(dc.watch_distance_chart(view_df), width="stretch")
    else:
        dc.render_page_header(
            "Daily Ops",
            "Watch Conditions & Alerts",
            "Owner-defined conditions from `config/watch.yaml`.",
        )

    if md_text:
        with st.expander("Watch report markdown (data/watch.md)", expanded=df.empty):
            dc.render_prose(md_text, source_label="data/watch.md")


def _tab_edca(run: rn.Run) -> None:
    data = _edca_doc()
    cfg = data.get("config", {})
    plan = data.get("plan")
    ledger = data.get("ledger", pd.DataFrame())
    md_text = data.get("md", "")

    status_badge = ("Confirmed", "ok") if cfg.get("confirmed", False) else ("Unconfirmed", "warn")
    blocked_mode = str(cfg.get("on_blocked", "hold")).lower()
    dc.render_page_header(
        "Daily Ops",
        "Enhanced Dollar-Cost Averaging (EDCA)",
        "Monthly Dunham-Friesen step rule plus take-profit / buy-back reserve from `config/edca.yaml`.",
        badges=[status_badge, (f"on_blocked: {blocked_mode}", "info")],
        page_key="EDCA",
    )

    if not cfg and ledger.empty and not md_text:
        st.info("No EDCA data found. Run `make edca` first.")
        return

    if data.get("plan_error"):
        st.warning(f"`config/edca.yaml` does not load: {data['plan_error']}")

    summary = edca_summary(plan, ledger)
    currency = str(cfg.get("currency", "USD"))
    _edca_plan_metrics(cfg, summary, plan)

    if summary["unconfirmed"] > 0:
        st.info(
            f"{summary['unconfirmed']} ledger row(s) have blank `actual_usd` — estimated from "
            "rule amounts until actual fills are logged in `analysis/edca/ledger.csv`."
        )

    if summary["month"] is not None:
        left, right = st.columns([1.2, 1])
        with left:
            _edca_month_card(summary, currency, md_text)
        with right, st.container(border=True):
            st.markdown("**Contribution timeline**")
            timeline = dc.edca_timeline_chart(ledger, currency)
            if timeline is not None:
                st.altair_chart(timeline, width="stretch")
            else:
                st.info("Not enough monthly rows for a timeline yet.")

        tab_this, tab_led, tab_md = st.tabs(
            [f"This Month ({summary['month']})", "Full Ledger", "EDCA Brief (.md)"]
        )
        with tab_this, st.container(border=True):
            this_month = summary["this_month"]
            show_cols = [
                c
                for c in [
                    "ticker", "kind", "status", "signal_month", "signal_return", "rule_amount",
                    "invest_now", "held_back", "price", "est_shares", "reserve_flow_usd",
                    "reserve_usd", "actual_usd",
                ]
                if c in this_month.columns
            ]  # fmt: skip
            dc.render_table(this_month[show_cols].set_index("ticker"))

        with tab_led, st.container(border=True):
            st.caption(
                "`actual_usd` and `note` are the owner's log; reserve balance counts `actual_usd` first."
            )
            dc.render_table(ledger.set_index("buy_month"))

        with tab_md:
            if md_text:
                dc.render_prose(md_text, source_label="data/edca.md")
            else:
                st.info("No `data/edca.md` found.")
    elif md_text:
        dc.render_prose(md_text, source_label="data/edca.md")


def _edca_plan_metrics(
    cfg: dict[str, Any], summary: dict[str, Any], plan: ed.EdcaPlan | None
) -> None:
    """The plan in two clean bordered cards: budget rules + reserve cycle."""
    m_range = cfg.get("monthly_range")
    currency = cfg.get("currency", "USD")
    funds = ", ".join(f"{t} {w:g}" for t, w in plan.funds.items()) if plan and plan.funds else ""

    p_left, p_right = st.columns([1.2, 1])
    with p_left, st.container(border=True):
        st.markdown("**Monthly step plan**")
        c1, c2, c3 = st.columns(3)
        if m_range and len(m_range) == 2:
            c1.metric("Monthly range", f"{m_range[0]:,}–{m_range[1]:,} {currency}")
            base = (m_range[0] + m_range[1]) / 2
            step = (m_range[1] - m_range[0]) / 2
            c2.metric("Base ± Step", f"{base:,.0f} ± {step:,.0f}")
        elif "base" in cfg:
            c1.metric("Base amount", f"{cfg.get('base', 0):,} {currency}")
            c2.metric("Step amount", f"±{cfg.get('step', 0):,} {currency}")
        else:
            c1.metric("Currency", currency)
            c2.metric("Base / Step", "From target.yaml")
        c3.metric(
            "On blocked fund",
            str(cfg.get("on_blocked", "hold")).upper(),
            help=edca_policy_text(plan) + (f" | funds: {funds}" if funds else ""),
        )

    with p_right, st.container(border=True):
        st.markdown("**Buy-back reserve & cycle**")
        r1, r2, r3 = st.columns(3)
        unconfirmed = summary["unconfirmed"]
        r1.metric(
            "Reserve (USD)",
            f"{summary['reserve_usd']:,.2f}",
            help="reserve_start_usd + take-profit + to_reserve − deploys; "
            + (
                f"{unconfirmed} row(s) estimated (no actual_usd)"
                if unconfirmed
                else "every row confirmed by actual_usd"
            ),
        )
        for col, (label, value) in zip((r2, r3), edca_cycle_rules(plan).items(), strict=True):
            col.metric(label, value, help="Configured in config/edca.yaml")


def _edca_month_card(summary: dict[str, Any], currency: str, md_text: str) -> None:
    """Latest buy month headline figures & cycle status inside a card."""
    month, this_month = summary["month"], summary["this_month"]
    with st.container(border=True):
        st.markdown(f"**This month ({month})**")
        if summary["against_review"]:
            st.warning(
                f"Bought against review: {', '.join(summary['against_review'])} "
                "(`on_blocked: buy` invests anyway)."
            )
        invest = pd.to_numeric(this_month.get("invest_now"), errors="coerce")
        held = pd.to_numeric(this_month.get("held_back"), errors="coerce")
        flow = pd.to_numeric(this_month.get("reserve_flow_usd"), errors="coerce")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric(f"Invest now ({currency})", f"{invest.sum():,.2f}")
        mc2.metric(f"Held back ({currency})", f"{held.sum():,.2f}")
        mc3.metric("Reserve flow (USD)", f"{flow.sum():+,.2f}")
        section = edca_cycle_section(md_text)
        if section:
            st.markdown(section)


# ---------------------------------------------------------------- Outcomes page
def _tab_outcomes(run: rn.Run) -> None:
    data = _outcomes_doc()
    df = data.get("df", pd.DataFrame())
    md_text = data.get("md", "")

    dc.render_page_header(
        "Research & Track",
        "Recorded Pick Outcomes",
        "Realised returns, benchmark spreads, level breaches, and probability calibration from "
        "`analysis/runs/*/picks.json`. Measurements only — no grades.",
        badges=[(f"{len(df)} records", "neutral")] if not df.empty else None,
        page_key="Outcomes",
    )

    if df.empty and not md_text:
        st.info("No outcomes found. Run `make outcomes` first.")
        return

    if not df.empty:
        picks_only = df[df["role"] == "pick"] if "role" in df.columns else df
        n_picks = len(picks_only)
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1, st.container(border=True):
            st.metric("Picks recorded", str(n_picks))
        with c2, st.container(border=True):
            val = (
                f"{picks_only['ret'].median():+.1%}"
                if "ret" in picks_only.columns and not picks_only["ret"].dropna().empty
                else "—"
            )
            st.metric("Median return", val)
        with c3, st.container(border=True):
            val = (
                f"{picks_only['excess_vs_ref'].median():+.1%}"
                if "excess_vs_ref" in picks_only.columns
                and not picks_only["excess_vs_ref"].dropna().empty
                else "—"
            )
            st.metric("vs SPY (median)", val)
        with c4, st.container(border=True):
            val = (
                f"{picks_only['reached_upside_low'].astype(bool).mean():.0%}"
                if "reached_upside_low" in picks_only.columns
                and not picks_only["reached_upside_low"].dropna().empty
                else "—"
            )
            st.metric("Reached upside low", val)
        with c5, st.container(border=True):
            val = (
                f"{picks_only['breaches'].notna().mean():.0%}"
                if "breaches" in picks_only.columns and not picks_only["breaches"].dropna().empty
                else "—"
            )
            st.metric("Hit stop / breach", val)

        with st.container(border=True):
            left, mid, right = st.columns([1, 1, 2])
            roles = sorted(df["role"].dropna().unique()) if "role" in df.columns else []
            selected_roles = left.multiselect(
                "Role", roles, default=["pick"] if "pick" in roles else roles
            )
            run_dates = (
                sorted(df["run_date"].dropna().unique(), reverse=True)
                if "run_date" in df.columns
                else []
            )
            selected_dates = mid.multiselect("Run date", run_dates, default=[])
            query = right.text_input("Find ticker", "").strip().upper()

            view = df
            if selected_roles and "role" in view.columns:
                view = view[view["role"].isin(selected_roles)]
            if selected_dates and "run_date" in view.columns:
                view = view[view["run_date"].isin(selected_dates)]
            if query and "ticker" in view.columns:
                view = view[view["ticker"].str.upper().str.contains(query, regex=False)]

            out_cols = [
                c
                for c in [
                    "run_date", "role", "rank", "ticker", "base_date", "trading_days",
                    "entry_prior_tercile", "ret", "ref_ret", "excess_vs_ref", "bench_ret",
                    "excess_vs_bench", "universe_median_ret", "excess_vs_universe",
                    "universe_pctile", "max_gain", "max_loss", "upside_low",
                    "reached_upside_low", "breaches", "ret_at_first_breach",
                    "ret_since_first_breach",
                ]
                if c in view.columns
            ]  # fmt: skip

            st.caption(f"Showing {len(view)} of {len(df)} records.")
            if out_cols:
                styled_view = dc.shown(view[out_cols])
                color_cols = [
                    c
                    for c in [
                        "ret", "excess_vs_ref", "excess_vs_bench", "excess_vs_universe",
                        "ret_at_first_breach", "ret_since_first_breach",
                    ]
                    if c in styled_view.columns
                ]  # fmt: skip
                st.dataframe(
                    styled_view.style.map(dc.sign_colour, subset=color_cols),
                    column_config=dc.column_config(view[out_cols]),
                    width="stretch",
                    hide_index=True,
                )

        if "excess_vs_ref" in view.columns:
            chart_data = view.dropna(subset=["excess_vs_ref", "ticker"]).copy()
            if not chart_data.empty:
                with st.container(border=True):
                    st.markdown("**Excess return vs SPY (%)**")
                    chart_data["excess_pct"] = chart_data["excess_vs_ref"] * 100.0
                    chart_data["label"] = (
                        chart_data["ticker"].astype(str)
                        + " ("
                        + chart_data["run_date"].astype(str)
                        + ")"
                    )
                    bars = (
                        alt.Chart(chart_data)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                        .encode(
                            x=alt.X("label:N", title=None, sort=None),
                            y=alt.Y("excess_pct:Q", title="Excess vs SPY (%)"),
                            color=alt.condition(
                                "datum.excess_pct >= 0",
                                alt.value(dc.GAIN),
                                alt.value(dc.LOSS),
                            ),
                            tooltip=[
                                alt.Tooltip("label:N", title="Pick"),
                                alt.Tooltip("excess_pct:Q", title="vs SPY (%)", format="+.1f"),
                            ],
                        )
                    )
                    zero = (
                        alt.Chart(pd.DataFrame({"y": [0]}))
                        .mark_rule(strokeDash=[4, 4], color=dc.SLATE)
                        .encode(y="y:Q")
                    )
                    st.altair_chart(
                        dc.style_chart((bars + zero).properties(height=260)), width="stretch"
                    )

        cal = oc.calibration(df)
        if not cal.empty and cal["n_forecasts"].sum() > 0:
            with st.container(border=True):
                st.markdown("**Forecast calibration (Brier score)**")
                st.caption("0.00 = perfect forecast; 0.25 = equivalent to guessing 50/50.")
                dc.render_table(cal.set_index("forecast"))

    if md_text:
        with st.expander("Outcomes markdown report (data/outcomes.md)", expanded=df.empty):
            dc.render_prose(md_text, source_label="data/outcomes.md")


# ---------------------------------------------------------------- entry point
def main() -> None:
    icon_file = dc.ROOT / "src" / "static" / "icon-192.png"
    page_icon = str(icon_file) if icon_file.exists() else ":bar_chart:"
    st.set_page_config(page_title="Portfolio Workbench", page_icon=page_icon, layout="wide")
    dc.inject_design_system()
    run_dates = rn.list_runs()
    if not run_dates:
        st.error("No evidence pack found under analysis/runs/. Run `make brief` first.")
        st.stop()
    run, page = _sidebar(run_dates)

    routes = {
        "Portfolio": lambda: _tab_portfolio(run),
        "Pillar Health": dr.render_pillar_health,
        "Review": lambda: _tab_review(run),
        "Watch": lambda: _tab_watch(run),
        "EDCA": lambda: _tab_edca(run),
        "Fundamentals": lambda: _tab_fundamentals(run),
        "ETF Facts": lambda: _tab_facts(run),
        "Macro": lambda: _tab_macro(run),
        "History": lambda: _tab_history(run),
        "Pack Reports": lambda: _tab_reports(run),
        "Beat-QQQ Lab": dr.render_research_lab,
        "Outcomes": lambda: _tab_outcomes(run),
        "Glossary": lambda: dg.render_glossary_page(dc.render_page_header, dc.pill_html),
    }
    routes[page]()
    dc.inject_pwa_head()


main()
