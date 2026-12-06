"""Pillar Health & Kill-Switch and Beat-QQQ Research Lab pages for the dashboard.

Displays deterministic diagnostics from `make pillar-check`, `experiments/ledger.csv`,
`data/ideas/`, and research reports under `data/`. Never scores, ranks, or invents weights.
"""

from __future__ import annotations

import contextlib
import html
import json
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

import dashboard_common as dc
import dashboard_guide as dg

_PILLAR_SUMMARY_COLS = [
    "status",
    "red_flags",
    "yellow_flags",
    "eff_cov",
    "est_rev_0y",
    "est_rev_1y",
    "rev_1y_drift",
    "profitable_w",
    "eps_up90",
    "fwd_pe_wt",
    "fwd_over_trail",
    "peak_trap",
    "aum_usd",
    "dollar_vol_20d",
    "close_vs_sma200",
    "dist_252d_high",
    "rel_12m_vs_qqq",
    "ref_w",
    "held_w",
    "drift_pp",
    "band_breach",
    "dip_cap_hit",
    "data_notes",
]

_LAB_COLS_DEFAULT = [
    "id",
    "slug",
    "channel",
    "verdict",
    "hindsight",
    "trials_added",
    "span",
    "n_eff_60m",
    "E1_60m",
    "E2_60m",
    "E1_84m",
    "twr_dd_max_60m",
    "abandon_60m",
    "ab_bqqq_60m",
    "E1_60m_thb",
    "turnover_py",
    "notes",
]

_KNOWN_RESEARCH_REPORTS = (
    ("Beat-QQQ 43 Procedures (Design)", "beat_qqq_test_design.md"),
    ("Beat-QQQ 43 Procedures (ETF)", "beat_qqq_test_etf.md"),
    ("Growth Replay 3–7Y", "growth_replay_3_7y.md"),
    ("Growth Replay (Latest)", "growth_replay.md"),
    ("RAM Leverage Test (R1–R6)", "leverage_test.md"),
    ("Signal Test (Price Prior)", "signal_test.md"),
    ("Business Test (SEC Trailing Growth)", "business_test.md"),
    ("Consensus Test (DoltHub)", "consensus_test.md"),
    ("Analyst Rating Test (FMP)", "rating_test.md"),
    ("Trend Gate Rule Replay", "rule_replay.md"),
    ("Base Rates", "base_rates.md"),
)


# ---------------------------------------------------------------- pure helpers (tested)
def pillar_status_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Counts by Kill-Switch status and ticker lists for RED / YELLOW flags."""
    counts = {"OK": 0, "YELLOW": 0, "RED": 0, "UNKNOWN": 0}
    reds: list[dict[str, str]] = []
    yellows: list[dict[str, str]] = []
    if df.empty or "status" not in df.columns:
        return {"counts": counts, "reds": reds, "yellows": yellows}

    for tk, row in df.iterrows():
        st_val = str(row.get("status", "UNKNOWN")).upper()
        counts[st_val] = counts.get(st_val, 0) + 1
        if st_val == "RED":
            reds.append({"ticker": str(tk), "flags": str(row.get("red_flags", ""))})
        elif st_val == "YELLOW":
            yellows.append({"ticker": str(tk), "flags": str(row.get("yellow_flags", ""))})
    return {"counts": counts, "reds": reds, "yellows": yellows}


def lab_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Headline ledger facts: entry count, cumulative trials M, and verdict breakdown."""
    if df.empty:
        return {"n_entries": 0, "total_trials": 0, "verdicts": {}, "hindsight_count": 0}
    trials = pd.to_numeric(df.get("trials_added"), errors="coerce").fillna(0).sum()
    verdicts = df["verdict"].astype(str).str.upper().value_counts().to_dict()
    hindsight_series = df.get("hindsight", pd.Series(dtype=object)).astype(str).str.lower()
    hindsight_count = int((hindsight_series == "true").sum())
    return {
        "n_entries": len(df),
        "total_trials": int(trials),
        "verdicts": verdicts,
        "hindsight_count": hindsight_count,
    }


# ---------------------------------------------------------------- cached loaders
@st.cache_data(ttl=60)
def discover_pillar_sets(root_str: str = str(dc.ROOT)) -> dict[str, dict[str, str]]:
    """Map display label -> {'csv', 'md', 'meta'} paths for data/pillar_check*.csv."""
    data_dir = Path(root_str) / "data"
    if not data_dir.is_dir():
        return {}
    found: dict[str, dict[str, str]] = {}
    csvs = sorted(data_dir.glob("pillar_check*.csv"))
    csvs.sort(key=lambda p: (0 if p.name == "pillar_check.csv" else 1, p.name))
    for p in csvs:
        stem = p.stem
        label = (
            "Default (current holdings)"
            if stem == "pillar_check"
            else f"Preset: {stem.removeprefix('pillar_check_').upper()}"
        )
        found[label] = {
            "csv": str(p),
            "md": str(p.with_suffix(".md")),
            "meta": str(p.with_suffix(".csv.meta.json")),
        }
    return found


@st.cache_data(ttl=60)
def load_pillar_doc(csv_path: str, md_path: str, meta_path: str) -> dict[str, Any]:
    df = pd.DataFrame()
    md_text = ""
    meta: dict[str, Any] = {}
    p_csv, p_md, p_meta = Path(csv_path), Path(md_path), Path(meta_path)
    if p_csv.exists():
        with contextlib.suppress(Exception):
            df = pd.read_csv(p_csv, index_col="ticker")
    if p_md.exists():
        with contextlib.suppress(Exception):
            md_text = p_md.read_text(encoding="utf-8")
    if p_meta.exists():
        with contextlib.suppress(Exception):
            meta = json.loads(p_meta.read_text(encoding="utf-8"))
    return {"df": df, "md": md_text, "meta": meta}


@st.cache_data(ttl=60)
def load_default_pillar_df(root_str: str = str(dc.ROOT)) -> pd.DataFrame:
    """Convenience loader for Portfolio cross-tab health strip."""
    p = Path(root_str) / "data" / "pillar_check.csv"
    if not p.exists():
        return pd.DataFrame()
    with contextlib.suppress(Exception):
        return pd.read_csv(p, index_col="ticker")
    return pd.DataFrame()


@st.cache_data(ttl=60)
def load_lab_ledger(root_str: str = str(dc.ROOT)) -> pd.DataFrame:
    p = Path(root_str) / "experiments" / "ledger.csv"
    if not p.exists():
        return pd.DataFrame()
    with contextlib.suppress(Exception):
        return pd.read_csv(p)
    return pd.DataFrame()


@st.cache_data(ttl=60)
def discover_idea_reports(root_str: str = str(dc.ROOT)) -> dict[str, dict[str, str]]:
    """Discover per-idea reports written by `make idea-run` under data/ideas/."""
    ideas_dir = Path(root_str) / "data" / "ideas"
    if not ideas_dir.is_dir():
        return {}
    out: dict[str, dict[str, str]] = {}
    for md_path in sorted(ideas_dir.glob("*.md")):
        out[md_path.stem] = {
            "md": str(md_path),
            "csv": str(md_path.with_suffix(".csv")),
        }
    return out


@st.cache_data(ttl=60)
def discover_research_reports(root_str: str = str(dc.ROOT)) -> dict[str, str]:
    """Discover repo-wide research markdown reports under data/."""
    data_dir = Path(root_str) / "data"
    if not data_dir.is_dir():
        return {}
    found: dict[str, str] = {}
    for label, fname in _KNOWN_RESEARCH_REPORTS:
        p = data_dir / fname
        if p.exists():
            found[label] = str(p)
    return found


# ---------------------------------------------------------------- Pillar Health page
def _fmt_pct(val: Any) -> str:
    return f"{float(val):.1%}" if pd.notna(val) else "—"


def _fmt_compact_usd(val: Any) -> str:
    if pd.isna(val):
        return "—"
    v = float(val)
    if abs(v) >= 1e9:
        return f"${v / 1e9:.2f}B"
    if abs(v) >= 1e6:
        return f"${v / 1e6:.1f}M"
    return f"${v:,.0f}"


def _render_pillar_card(ticker: str, row: pd.Series) -> None:
    thai = dc.is_thai_mode()
    st_val = str(row.get("status", "UNKNOWN")).upper()
    tone = dc.status_tone(st_val)
    badge_txt = dg.explain_pillar_status_label(st_val, thai)
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'margin-bottom:0.5rem;">'
            f'<span style="font-size:1.1rem;font-weight:700;color:#0F172A;">'
            f"{html.escape(ticker)}</span>"
            f"{dc.pill_html(badge_txt, tone)}"
            f"</div>",
            unsafe_allow_html=True,
        )
        m1, m2, m3 = st.columns(3)
        m1.metric("คาดการณ์รายได้ 1 ปี" if thai else "1Y Est Rev", _fmt_pct(row.get("est_rev_1y")))
        fwd_pe = row.get("fwd_pe_wt")
        m2.metric(
            "P/E ล่วงหน้า" if thai else "Fwd P/E",
            f"{float(fwd_pe):.1f}x" if pd.notna(fwd_pe) else "—",
        )
        m3.metric("สัดส่วนที่ถือ" if thai else "Held Wt", _fmt_pct(row.get("held_w")))

        rows_html: list[str] = []
        red_f = str(row.get("red_flags", "") or "")
        if red_f and red_f.lower() not in ("none", "nan"):
            rows_html.append(
                dc.kv_row_html(
                    "สัญญาณอันตราย" if thai else "RED flags",
                    dg.explain_pillar_flags_th(red_f) if thai else red_f,
                )
            )
        yel_f = str(row.get("yellow_flags", "") or "")
        if yel_f and yel_f.lower() not in ("none", "nan"):
            rows_html.append(
                dc.kv_row_html(
                    "จุดเฝ้าระวัง" if thai else "YELLOW flags",
                    dg.explain_pillar_flags_th(yel_f) if thai else yel_f,
                )
            )
        notes = str(row.get("data_notes", "") or "")
        if notes and notes.lower() not in ("ok", "none", "nan"):
            rows_html.append(dc.kv_row_html("หมายเหตุข้อมูล" if thai else "Data note", notes))
        rows_html.append(
            dc.kv_row_html(
                "ขนาดกอง / สภาพคล่อง" if thai else "AUM / $Vol",
                f"{_fmt_compact_usd(row.get('aum_usd'))}  ·  "
                f"{_fmt_compact_usd(row.get('dollar_vol_20d'))}/d",
            )
        )
        rows_html.append(
            dc.kv_row_html(
                "ข้อมูลครบ / จากยอด" if thai else "Eff. Coverage",
                f"{_fmt_pct(row.get('eff_cov'))}  ·  "
                + ("ห่างจุดสูงสุด " if thai else "vs 52w High ")
                + _fmt_pct(row.get("dist_252d_high")),
            )
        )
        st.markdown("".join(rows_html), unsafe_allow_html=True)


def render_pillar_health() -> None:
    sets = discover_pillar_sets()
    if not sets:
        dc.render_page_header(
            "Daily Ops",
            "Multi-Pillar Health & Kill-Switch",
            "6-month deterministic health diagnostics from config/run.yaml.",
        )
        st.info("No pillar check output found in `data/pillar_check.csv`. Run `make pillar-check`.")
        return

    labels = list(sets.keys())
    selected = st.session_state.get("pillar_set_select", labels[0])
    if selected not in sets:
        selected = labels[0]
    paths = sets[selected]
    doc = load_pillar_doc(paths["csv"], paths["md"], paths["meta"])
    df: pd.DataFrame = doc["df"]
    meta: dict[str, Any] = doc["meta"]
    summ = pillar_status_summary(df)
    counts = summ["counts"]

    badges: list[tuple[str, str]] = []
    if counts.get("RED", 0):
        badges.append((f"{counts['RED']} RED", "danger"))
    if counts.get("YELLOW", 0):
        badges.append((f"{counts['YELLOW']} YELLOW", "warn"))
    if counts.get("OK", 0):
        badges.append((f"{counts['OK']} OK", "ok"))
    if meta.get("pack_date"):
        badges.append((f"Pack {meta['pack_date']}", "neutral"))

    dc.render_page_header(
        "Daily Ops",
        "Multi-Pillar Health & Kill-Switch",
        "Two-tier structural viability and thesis-drift diagnostics (`make pillar-check`). "
        "Risk flags only — never scores or invents target weights.",
        badges=badges,
        page_key="Pillar Health",
    )

    with st.container(border=True):
        t1, t2 = st.columns([2, 3])
        selected = t1.selectbox(
            "Diagnostic set", labels, index=labels.index(selected), key="pillar_set_select"
        )
        if selected != labels[labels.index(selected)]:  # pragma: no cover
            paths = sets[selected]
            doc = load_pillar_doc(paths["csv"], paths["md"], paths["meta"])
            df, meta = doc["df"], doc["meta"]
            summ = pillar_status_summary(df)
            counts = summ["counts"]
        if meta:
            gen = str(meta.get("generated_utc", "?"))[:19].replace("T", " ")
            t2.caption(f"Generated UTC: `{gen}`  ·  Source: `{Path(paths['csv']).name}`")

    if df.empty:
        st.warning("Selected pillar_check CSV is empty.")
        return

    # KPI summary strip
    k1, k2, k3, k4 = st.columns(4)
    with k1, st.container(border=True):
        st.metric("Pillars checked", str(len(df)))
    with k2, st.container(border=True):
        st.metric("RED (Kill-Switch)", str(counts.get("RED", 0)))
    with k3, st.container(border=True):
        st.metric("YELLOW (Warning)", str(counts.get("YELLOW", 0)))
    with k4, st.container(border=True):
        st.metric("OK", str(counts.get("OK", 0)))

    # Scannable per-pillar cards (up to 3 columns per row)
    tickers = list(df.index)
    n_cols = min(3, max(1, len(tickers)))
    for i in range(0, len(tickers), n_cols):
        cols_row = st.columns(n_cols)
        for col, tk in zip(cols_row, tickers[i : i + n_cols], strict=False):
            with col:
                _render_pillar_card(str(tk), df.loc[tk])

    # Progressive disclosure tabs for detailed matrix, drift chart, and full report
    tab_tbl, tab_chart, tab_md = st.tabs(["Diagnostic Matrix", "Weight Drift", "Full Report (.md)"])
    with tab_tbl, st.container(border=True):
        cols = [c for c in _PILLAR_SUMMARY_COLS if c in df.columns]
        with st.expander("Choose columns"):
            chosen = st.multiselect(
                "Pillar columns",
                list(df.columns),
                default=cols,
                key="pillar_cols",
                label_visibility="collapsed",
            )
        if chosen:
            view = df[chosen]
            styled = dc.shown(view).style.map(
                dc.pillar_status_color, subset=["status"] if "status" in view.columns else []
            )
            st.dataframe(styled, column_config=dc.column_config(view), width="stretch")
            dc.legend_for_shown(chosen)

    with tab_chart, st.container(border=True):
        if {"ref_w", "held_w"} <= set(df.columns):
            w_df = df[["ref_w", "held_w"]].dropna(how="all") * 100.0
            if not w_df.empty:
                melted = w_df.reset_index(names="ticker").melt(
                    id_vars="ticker",
                    value_vars=["held_w", "ref_w"],
                    var_name="series",
                    value_name="pct",
                )
                melted["series"] = melted["series"].map({"held_w": "Held %", "ref_w": "Target %"})
                chart = dc.style_chart(
                    alt.Chart(melted)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X("ticker:N", title=None),
                        xOffset="series:N",
                        y=alt.Y("pct:Q", title="Weight (%)"),
                        color=alt.Color(
                            "series:N",
                            scale=alt.Scale(
                                domain=["Held %", "Target %"], range=[dc.INFO, "#94A3B8"]
                            ),
                            legend=alt.Legend(title=None),
                        ),
                        tooltip=[
                            alt.Tooltip("ticker:N", title="Pillar"),
                            alt.Tooltip("series:N", title="Series"),
                            alt.Tooltip("pct:Q", title="Weight (%)", format=".1f"),
                        ],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, width="stretch")
            else:
                st.info("No weight data available in this diagnostic set.")
        else:
            st.info("Reference/held weight columns not present in this CSV.")

    with tab_md:
        if doc["md"]:
            dc.render_prose(doc["md"], source_label=f"data/{Path(paths['md']).name}")
        else:
            st.info("No markdown report found for this preset.")


# ---------------------------------------------------------------- Beat-QQQ Research Lab page
def render_research_lab() -> None:
    ledger = load_lab_ledger()
    summ = lab_summary(ledger)
    dc.render_page_header(
        "Research & Track",
        "Beat-QQQ Research Lab",
        "Canonical 3–7Y QQQ yardstick (20:80 & 100:0, 15 bp/side, FRED DFF, THB DEXTHUS, "
        "auto zero-look-ahead). Tracks cumulative trials M so multiple-testing bias is never hidden.",
        badges=[
            (f"M = {summ['total_trials']} trials", "info"),
            ("1932–1984 Sealed", "neutral"),
        ],
        page_key="Beat-QQQ Lab",
    )

    tab_board, tab_ideas, tab_reports = st.tabs(
        ["Leaderboard & Graveyard", "Idea Runs (data/ideas)", "Evidence Tests & Replays"]
    )

    with tab_board:
        _render_lab_leaderboard(ledger, summ)
    with tab_ideas:
        _render_idea_runs()
    with tab_reports:
        _render_research_reports()


def _render_lab_leaderboard(ledger: pd.DataFrame, summ: dict[str, Any]) -> None:
    if ledger.empty:
        st.info("No experiments found in `experiments/ledger.csv`.")
        return

    v = summ["verdicts"]
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1, st.container(border=True):
        st.metric("Entries", str(summ["n_entries"]))
    with c2, st.container(border=True):
        st.metric(
            "Cumulative Trials (M)",
            str(summ["total_trials"]),
            help="Sum of trials_added across all logged procedures; guards multiple-testing bias.",
        )
    with c3, st.container(border=True):
        st.metric("PASS", str(v.get("PASS", 0)))
    with c4, st.container(border=True):
        st.metric("HYPOTHESIS", str(v.get("HYPOTHESIS", 0)))
    with c5, st.container(border=True):
        st.metric("FAIL / NO_EVIDENCE", str(v.get("FAIL", 0) + v.get("NO_EVIDENCE", 0)))

    with st.container(border=True):
        f1, f2, f3 = st.columns([1, 1, 1])
        channels = sorted(ledger["channel"].dropna().astype(str).unique())
        sel_channels = f1.multiselect("Channel", channels, default=[])
        verdicts = sorted(ledger["verdict"].dropna().astype(str).unique())
        sel_verdicts = f2.multiselect("Verdict", verdicts, default=[])
        hindsight_mode = f3.selectbox(
            "Hindsight filter",
            ["All", "Point-in-time only (hindsight=False)", "Hindsight only (hindsight=True)"],
            index=0,
        )

        view = ledger.copy()
        if sel_channels:
            view = view[view["channel"].astype(str).isin(sel_channels)]
        if sel_verdicts:
            view = view[view["verdict"].astype(str).isin(sel_verdicts)]
        if hindsight_mode.startswith("Point-in-time"):
            view = view[view["hindsight"].astype(str).str.lower() == "false"]
        elif hindsight_mode.startswith("Hindsight"):
            view = view[view["hindsight"].astype(str).str.lower() == "true"]

        cols = [c for c in _LAB_COLS_DEFAULT if c in view.columns]
        styled = dc.shown(view[cols]).style.map(
            dc.verdict_color, subset=["verdict"] if "verdict" in cols else []
        )
        st.dataframe(
            styled,
            column_config=dc.column_config(view[cols]),
            width="stretch",
            hide_index=True,
        )
        dc.legend_for_shown(cols)

    has_60m = view.dropna(subset=["E1_60m"]).copy() if "E1_60m" in view.columns else pd.DataFrame()
    if not has_60m.empty:
        with st.container(border=True):
            st.markdown("**60-Month Excess Return vs Risk Trade-off**")
            s1, s2 = st.columns(2)
            x_opt = s1.selectbox(
                "X-axis (risk)",
                [c for c in ("twr_dd_max_60m", "abandon_60m", "turnover_py") if c in view.columns],
                index=0,
            )
            y_opt = s2.selectbox(
                "Y-axis (excess vs QQQ)",
                [c for c in ("E1_60m", "E2_60m", "E1_60m_thb", "ab_bqqq_60m") if c in view.columns],
                index=0,
            )
            chart = dc.lab_tradeoff_chart(view, x_opt, y_opt)
            if chart is not None:
                st.caption(
                    "Dashed horizontal line = 0% (QQQ benchmark). Hover any dot for details."
                )
                st.altair_chart(chart, width="stretch")


def _render_idea_runs() -> None:
    ideas = discover_idea_reports()
    if not ideas:
        st.info("No idea reports found in `data/ideas/`. Run `make idea-run ID=000`.")
        return
    pick = st.selectbox("Select idea report", list(ideas.keys()), index=0)
    paths = ideas[pick]
    csv_p, md_p = Path(paths["csv"]), Path(paths["md"])
    if csv_p.exists():
        with contextlib.suppress(Exception), st.container(border=True):
            df = pd.read_csv(csv_p)
            st.caption(f"Yardstick summary table (`{csv_p.name}`)")
            dc.render_table(df, hide_index=True)
    if md_p.exists():
        with contextlib.suppress(Exception):
            dc.render_prose(
                md_p.read_text(encoding="utf-8"), source_label=f"data/ideas/{md_p.name}"
            )


def _render_research_reports() -> None:
    reports = discover_research_reports()
    if not reports:
        st.info("No research reports found under `data/`.")
        return
    pick = st.selectbox("Select research report", list(reports.keys()), index=0)
    p = Path(reports[pick])
    with contextlib.suppress(Exception):
        dc.render_prose(p.read_text(encoding="utf-8"), source_label=str(p.relative_to(dc.ROOT)))
