"""Shared design system, display helpers, and Altair charts for the Streamlit dashboard.

Pure presentation: never scores, ranks, invents target weights, or recommends trades.
Every helper preserves the caller's row order and formats units consistently.
"""

from __future__ import annotations

import contextlib
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import dashboard_guide as dg
import outcomes as oc
from digest import column_help, is_pct_col

ROOT = Path(__file__).resolve().parent.parent

# Restrained institutional palette (blue for UI chrome; red/green reserved for financial/alert meaning)
INK = "#0F172A"
SLATE = "#475569"
MUTED = "#64748B"
BORDER = "#E2E8F0"
SURFACE = "#FFFFFF"
GAIN = "#15803D"
LOSS = "#DC2626"
WARN = "#D97706"
INFO = "#2563EB"
TEAL = "#0D9488"

_PILL_STYLES: dict[str, tuple[str, str, str]] = {
    "ok": ("#DCFCE7", "#166534", "#BBF7D0"),
    "warn": ("#FEF3C7", "#92400E", "#FDE68A"),
    "danger": ("#FEE2E2", "#991B1B", "#FECACA"),
    "info": ("#DBEAFE", "#1E40AF", "#BFDBFE"),
    "neutral": ("#F1F5F9", "#334155", "#E2E8F0"),
}

BIG_NUMBERS = {
    "aum",
    "aum_usd",
    "market_cap",
    "revenue",
    "avg_dollar_vol_20d",
    "dollar_vol_20d",
}

FUND_PCT_PREFIX = (
    "net_margin",
    "gross_margin",
    "rev_growth",
    "earnings_growth",
    "roe",
    "est_rev_growth",
    "est_eps_rev90",
)

FUND_PCT_EXACT = {
    "net_margin",
    "gross_margin",
    "rev_growth",
    "earnings_growth",
    "roe",
    "weight",
    "weight_covered",
    "weight_seen",
    "ccy_mismatch_weight",
    "profitable_weight",
    "profitable_share_of_covered",
    "fwd_over_trail_cov",
    "top1_weight",
    "top3_weight",
    "yield",
    "earn_weight_7d",
    "earn_weight_14d",
    "earn_weight_30d",
    "pct_1m",
}

ADDITIONAL_PCT_COLS = {
    # outcomes & watch
    "ret",
    "ref_ret",
    "excess_vs_ref",
    "bench_ret",
    "excess_vs_bench",
    "universe_median_ret",
    "excess_vs_universe",
    "universe_pctile",
    "max_gain",
    "max_loss",
    "upside_low",
    "upside_high",
    "ret_at_first_breach",
    "ret_since_first_breach",
    "ret_at_horizon",
    "p_beat_ref",
    "p_upside_before_stop",
    "signal_return",
    "mean_p",
    "hit_share",
    "entry_prior_pctile",
    "distance",
    # pillar_check (decimal fractions; expense_ratio is already %, fwd_over_trail is a ratio)
    "weight_cov",
    "eff_cov",
    "est_rev_0y",
    "est_rev_1y",
    "est_rev_1y_med",
    "rev_1y_drift",
    "profitable_w",
    "eps_up90",
    "eps_rev90_med",
    "aum_peak_chg",
    "nav_prem_pct",
    "close_vs_sma200",
    "dist_252d_high",
    "rel_12m_vs_qqq",
    "rel_24m_vs_qqq",
    "close_vs_sma200_proxy",
    "rel_12m_vs_qqq_proxy",
    "rel_24m_vs_qqq_proxy",
    "ref_w",
    "held_w",
    "drift_pp",
    # Beat-QQQ Research Lab ledger (decimal fractions)
    "E1_36m",
    "E2_36m",
    "E1_60m",
    "E2_60m",
    "E1_84m",
    "E2_84m",
    "twr_dd_max_60m",
    "abandon_60m",
    "ab_bqqq_60m",
    "E1_60m_thb",
    "turnover_py",
}

# Human-readable headers for cleaner table scanning (raw key stays in tooltip)
COLUMN_LABELS: dict[str, str] = {
    # Fundamentals & ratings
    "name": "Name",
    "group": "Group",
    "n_holdings": "Holdings",
    "weight_covered": "Coverage",
    "rev_growth_lookthru": "Rev Growth (LT)",
    "rev_growth_wt": "Rev Growth (Wt)",
    "rev_growth_med": "Rev Growth (Med)",
    "earnings_growth_lookthru": "EPS Growth (LT)",
    "earnings_growth_wt": "EPS Growth (Wt)",
    "earnings_growth_med": "EPS Growth (Med)",
    "est_rev_growth_1y_lookthru": "1Y Est Rev (LT)",
    "est_eps_up90_1y_share": "EPS Up 90d",
    "est_eps_rev90_1y_med": "EPS Rev 90d",
    "fmp_rec_chg_3m_wt": "FMP Rating Δ3m",
    "rec_chg_3m_wt": "Rating Δ3m",
    "earn_weight_7d": "Earnings 7d",
    "earn_weight_14d": "Earnings 14d",
    "earn_weight_30d": "Earnings 30d",
    "next_earnings": "Next Earnings",
    "net_margin_wt": "Net Margin (Wt)",
    "net_margin_med": "Net Margin (Med)",
    "roe_lookthru": "ROE (LT)",
    "roe_wt": "ROE (Wt)",
    "roe_med": "ROE (Med)",
    "profitable_share_of_covered": "Profitable %",
    "fwd_pe_wt": "Fwd P/E (Wt)",
    "fwd_pe_med": "Fwd P/E (Med)",
    "ps_wt": "P/S (Wt)",
    "ps_med": "P/S (Med)",
    "ev_ebitda_wt": "EV/EBITDA (Wt)",
    "ev_ebitda_med": "EV/EBITDA (Med)",
    "top3_weight": "Top-3 Wt",
    "rollup_method": "Roll-up",
    # ETF facts
    "close": "Close",
    "ret_1w": "1W",
    "ret_1m": "1M",
    "ret_3m": "3M",
    "ret_6m": "6M",
    "ret_12m": "12M",
    "ret_ytd": "YTD",
    "close_over_sma50": "vs SMA50",
    "close_over_sma200": "vs SMA200",
    "dist_from_252d_high": "vs 52w High",
    "rsi14": "RSI 14",
    "ann_vol_1y": "Vol 1Y",
    "max_dd_1y": "Max DD 1Y",
    "avg_dollar_vol_20d": "Avg $Vol 20d",
    "aum": "AUM",
    "rrg_quadrant": "RRG",
    "rrg_ratio": "RS-Ratio",
    "rrg_momentum": "RS-Mom",
    "chandelier_stop": "Chandelier",
    # Pillar check
    "status": "Status",
    "red_flags": "RED Flags",
    "yellow_flags": "YELLOW Flags",
    "eff_cov": "Eff. Coverage",
    "est_rev_0y": "0Y Est Rev",
    "est_rev_1y": "1Y Est Rev",
    "rev_1y_drift": "1Y Rev Drift",
    "profitable_w": "Profitable Wt",
    "eps_up90": "EPS Up 90d",
    "fwd_over_trail": "Fwd/Trail P/E",
    "peak_trap": "Peak Trap",
    "aum_usd": "AUM (USD)",
    "dollar_vol_20d": "$Vol 20d",
    "close_vs_sma200": "vs SMA200",
    "dist_252d_high": "vs 52w High",
    "rel_12m_vs_qqq": "12M vs QQQ",
    "ref_w": "Target Wt",
    "held_w": "Held Wt",
    "drift_pp": "Drift",
    "band_breach": "Band Breach",
    "dip_cap_hit": "Dip Cap",
    "data_notes": "Data Notes",
    # Portfolio cross-system
    "pillar_status": "Pillar",
    "pillar_flags": "Pillar Flags",
    "review_action": "Review",
    "watch_alerts": "Watch Alerts",
    # Watch
    "when": "Condition",
    "level": "Level",
    "value": "Current",
    "distance": "Distance",
    "as_of": "As of",
    "first_met_in_window": "First Met",
    "note": "Note",
    # Lab
    "id": "ID",
    "slug": "Idea",
    "channel": "Channel",
    "verdict": "Verdict",
    "hindsight": "Hindsight",
    "trials_added": "Trials",
    "span": "Span",
    "n_eff_60m": "n_eff (60m)",
    "E1_60m": "60m Excess",
    "E2_60m": "60m P10",
    "E1_84m": "84m Excess",
    "twr_dd_max_60m": "TWR Max DD",
    "abandon_60m": "Abandon %",
    "ab_bqqq_60m": "Beat & Hold %",
    "E1_60m_thb": "60m Excess (THB)",
    "turnover_py": "Turnover/yr",
    "notes": "Notes",
    # Outcomes
    "run_date": "Run Date",
    "role": "Role",
    "ret": "Return",
    "ref_ret": "SPY Ret",
    "excess_vs_ref": "vs SPY",
    "excess_vs_bench": "vs Bench",
    "excess_vs_universe": "vs Univ",
    "universe_pctile": "Univ %ile",
    "max_gain": "Max Gain",
    "max_loss": "Max Loss",
    # Macro
    "proxy": "Proxy",
    "desc": "Description",
    "last": "Last",
    "chg_1w": "Δ 1W",
    "chg_1m": "Δ 1M",
    "chg_3m": "Δ 3M",
    "pct_1m": "1M %",
}

WATCH_LEGEND = {
    "when": "Condition type: close_above, close_below, close_above_sma200, close_below_chandelier, breadth_above, etc.",
    "level": "Target threshold level (price or ratio)",
    "value": "Actual current value of the underlying metric",
    "distance": "Distance from current value to condition level (value / level - 1)",
    "met_latest": "True if condition holds on the latest close bar",
    "first_met_in_window": "First date within the 5-bar lookback window that met the condition",
    "note": "Analyst note or reason from config/watch.yaml",
    "status": "Alert state: Triggered, Near (<3%), Normal",
}

PILLAR_LEGEND = {
    "status": "Two-tier Kill-Switch diagnostic: OK, YELLOW (warning), RED (kill-switch), UNKNOWN",
    "red_flags": "Triggered RED kill-switch flags (structural/viability/thesis breaks)",
    "yellow_flags": "Triggered YELLOW warning flags (coverage, peak trap, drift, or liquidity)",
    "data_notes": "Coverage / swap / data-source caveats to verify manually",
    "eff_cov": "Effective business-data coverage of fund NAV",
    "est_rev_0y": "Look-through consensus revenue growth, current fiscal year",
    "est_rev_1y": "Look-through consensus revenue growth, next fiscal year",
    "rev_1y_drift": "Change in 1Y consensus revenue growth across weekly snapshots",
    "profitable_w": "Covered weight in profitable holdings",
    "eps_up90": "Share of holdings with upward 90-day EPS revisions",
    "fwd_over_trail": "Forward P/E divided by trailing P/E (<0.5 can signal cyclical peak earnings)",
    "peak_trap": "True when low forward P/E coincides with rapid deceleration (0Y >> 1Y)",
    "aum_peak_chg": "Current AUM change from observed snapshot peak",
    "nav_prem_pct": "Daily close premium/discount to NAV (same session)",
    "rel_12m_vs_qqq": "Trailing 12-month return minus QQQ",
    "rel_24m_vs_qqq": "Trailing 24-month return minus QQQ",
    "trend_src": "Source of the trend rules: own history, labelled proxy, or short_history",
    "unknown_flags": "Kill-switch rules that could not be evaluated (short history)",
    "ref_w": "Reference target pillar weight",
    "held_w": "Current held weight from config/holdings.yaml",
    "drift_pp": "Held weight minus reference weight",
    "band_breach": "True if held weight breached the rebalance band",
    "dip_cap_hit": "True if held weight reached the deep_dip_cap ceiling",
}

LAB_LEGEND = {
    "id": "Experiment ID (B### = prior baseline, H### = descriptive hypothesis, ### = pluggable lab idea)",
    "channel": "Research channel: stocks, leverage, return_stacking, thematic_1x, regime_sizing, other",
    "verdict": "Pre-registered verdict (PASS never assigned from exploration alone; hindsight capped at HYPOTHESIS)",
    "hindsight": "True if assets/weights were chosen with hindsight (descriptive only, not a causal test)",
    "trials_added": "Number of trials added to cumulative multiple-testing counter M",
    "n_eff_60m": "Effective non-overlapping 60-month windows",
    "E1_60m": "Median 60-month annualized excess return vs QQQ (20:80 lump+DCA)",
    "E2_60m": "10th-percentile (worst-decile) 60-month excess return vs QQQ",
    "twr_dd_max_60m": "Worst time-weighted max drawdown across 60-month windows",
    "abandon_60m": "Share of 60-month windows breaching behavioral abandonment threshold",
    "ab_bqqq_60m": "Share of 60-month windows beating QQQ without triggering abandonment",
    "E1_60m_thb": "Median 60-month excess return vs QQQ measured in THB (FRED DEXTHUS)",
    "turnover_py": "Annualized one-way portfolio turnover",
}

_DESIGN_CSS = """
<style>
/* ---- Canvas, typography & tabular numerals ---- */
html, body, [class*="css"] {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    -webkit-font-smoothing: antialiased;
}
.block-container {
    padding-top: max(1.6rem, env(safe-area-inset-top));
    padding-bottom: max(3rem, env(safe-area-inset-bottom));
    max-width: 1380px;
}
iframe[height="0"] {
    display: none;
}
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"],
.stDataFrame {
    font-variant-numeric: tabular-nums;
}

/* ---- Elevated crisp white cards ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    padding: 0.25rem 0.35rem;
}

/* ---- Metric refinement ---- */
[data-testid="stMetricLabel"] p {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: #64748B !important;
}
[data-testid="stMetricValue"] {
    color: #0F172A !important;
    letter-spacing: -0.02em;
}

/* ---- Editorial page header ---- */
.pf-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.75rem 1.5rem;
    padding-bottom: 1rem;
    margin-bottom: 1.25rem;
    border-bottom: 1px solid #E2E8F0;
}
.pf-eyebrow {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2563EB;
    margin-bottom: 0.2rem;
}
.pf-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0F172A;
    margin: 0;
    line-height: 1.2;
}
.pf-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin: 0.3rem 0 0 0;
    max-width: 760px;
    line-height: 1.45;
}
.pf-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
}

/* ---- Semantic status pills ---- */
.pf-pill {
    display: inline-flex;
    align-items: center;
    padding: 0.18rem 0.6rem;
    border-radius: 9999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    line-height: 1.4;
    white-space: nowrap;
}

/* ---- Sidebar brand & polish ---- */
.pf-brand {
    padding: 0.25rem 0 0.75rem 0;
    margin-bottom: 0.5rem;
    border-bottom: 1px solid #E2E8F0;
}
.pf-brand-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
}
.pf-brand-sub {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.1rem;
}
.pf-section-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0.65rem 0 0.25rem 0;
}

/* ---- Scannable KV rows inside cards ---- */
.pf-kv {
    display: grid;
    grid-template-columns: 110px 1fr;
    gap: 0.3rem 0.75rem;
    font-size: 0.86rem;
    line-height: 1.45;
    padding: 0.28rem 0;
    border-top: 1px solid #F1F5F9;
}
.pf-kv-k {
    color: #64748B;
    font-weight: 600;
    font-size: 0.78rem;
}
.pf-kv-v {
    color: #0F172A;
    font-variant-numeric: tabular-nums;
}

/* ---- Comfortable editorial reading width for long markdown briefs ---- */
.pf-prose {
    max-width: 860px;
    line-height: 1.65;
    color: #1E293B;
}

/* ---- Tabs refinement ---- */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    border-bottom: 1px solid #E2E8F0;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 0.95rem;
    font-weight: 600;
    font-size: 0.86rem;
}

/* ---- Mobile & standalone Home Screen ergonomics ---- */
@media (max-width: 768px) {
    .block-container {
        padding: max(1rem, env(safe-area-inset-top)) 0.75rem max(2.5rem, env(safe-area-inset-bottom)) 0.75rem;
    }
    .pf-header {
        gap: 0.5rem 0.75rem;
        padding-bottom: 0.75rem;
        margin-bottom: 0.9rem;
    }
    .pf-title {
        font-size: 1.35rem;
    }
    .pf-kv {
        grid-template-columns: 92px 1fr;
        font-size: 0.84rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        overflow-x: auto;
        flex-wrap: nowrap;
        -webkit-overflow-scrolling: touch;
        scrollbar-width: none;
    }
    .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        flex: 0 0 auto;
        white-space: nowrap;
        min-height: 44px;
        padding: 0.5rem 0.8rem;
    }
    button[kind] {
        min-height: 44px;
    }
}
</style>
"""

_PWA_HEAD_HTML = """
<script>
(function() {
  try {
    var doc = window.parent.document;
    var head = doc.head || doc.getElementsByTagName('head')[0];
    if (!head) return;
    function upsert(tag, keyAttr, keyVal, attrs) {
      var sel = tag + '[' + keyAttr + '="' + keyVal + '"]';
      var el = head.querySelector(sel);
      if (!el) {
        el = doc.createElement(tag);
        el.setAttribute(keyAttr, keyVal);
        head.appendChild(el);
      }
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, attrs[k]);
        }
      }
    }
    upsert('link', 'rel', 'manifest', { href: '/app/static/manifest.json' });
    upsert('link', 'rel', 'apple-touch-icon', { sizes: '180x180', href: '/app/static/apple-touch-icon.png' });
    upsert('meta', 'name', 'apple-mobile-web-app-capable', { content: 'yes' });
    upsert('meta', 'name', 'mobile-web-app-capable', { content: 'yes' });
    upsert('meta', 'name', 'apple-mobile-web-app-status-bar-style', { content: 'default' });
    upsert('meta', 'name', 'apple-mobile-web-app-title', { content: 'PortLab' });
    upsert('meta', 'name', 'theme-color', { content: '#2563EB' });
    upsert('meta', 'name', 'viewport', { content: 'width=device-width, initial-scale=1, viewport-fit=cover' });
  } catch (e) {}
})();
</script>
"""


def inject_design_system() -> None:
    """Inject restrained editorial CSS once per render."""
    st.markdown(_DESIGN_CSS, unsafe_allow_html=True)


def inject_pwa_head() -> None:
    """Inject web-app manifest, mobile icons, and viewport metadata into the parent head."""
    components.html(_PWA_HEAD_HTML, height=0)


def pill_html(text: str, tone: str = "neutral") -> str:
    """Return an HTML-escaped semantic pill badge."""
    bg, fg, bd = _PILL_STYLES.get(tone, _PILL_STYLES["neutral"])
    safe = html.escape(str(text))
    return (
        f'<span class="pf-pill" style="background:{bg};color:{fg};border:1px solid {bd};">'
        f"{safe}</span>"
    )


def status_tone(val: object) -> str:
    s = str(val).upper().strip()
    if s in ("OK", "ADD", "HOLD", "PASS"):
        return "ok"
    if s in ("YELLOW", "WAIT", "HYPOTHESIS", "UNPROVEN") or "NEAR" in s:
        return "warn"
    if s in ("RED", "SELL", "TRIM", "FAIL") or "TRIGGERED" in s:
        return "danger"
    if s in ("FROZEN", "REF"):
        return "info"
    return "neutral"


def is_thai_mode() -> bool:
    """True when the user is viewing Plain-Thai mode (default)."""
    return str(st.session_state.get("ui_lang", "ไทย (เข้าใจง่าย)")).startswith("ไทย")


def render_page_header(
    workspace: str,
    title: str,
    subtitle: str,
    badges: list[tuple[str, str]] | None = None,
    *,
    page_key: str | None = None,
) -> None:
    """Editorial page header with eyebrow, title, subtitle, status pills, and optional Thai guide."""
    thai = is_thai_mode()
    if thai and page_key and page_key in dg.PAGE_GUIDES_TH:
        guide = dg.PAGE_GUIDES_TH[page_key]
        title = guide["title"]
        subtitle = guide["subtitle"]
    badge_html = "".join(pill_html(lbl, tone) for lbl, tone in (badges or []))
    st.markdown(
        f"""
        <div class="pf-header">
          <div>
            <div class="pf-eyebrow">{html.escape(workspace)}</div>
            <h1 class="pf-title">{html.escape(title)}</h1>
            <p class="pf-subtitle">{html.escape(subtitle)}</p>
          </div>
          <div class="pf-badges">{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if page_key:
        dg.render_reading_guide(page_key, thai)


def kv_row_html(key: str, value: str) -> str:
    """Single aligned key-value line inside a decision or diagnostic card."""
    return (
        f'<div class="pf-kv">'
        f'<div class="pf-kv-k">{html.escape(key)}</div>'
        f'<div class="pf-kv-v">{html.escape(value)}</div>'
        f"</div>"
    )


def render_prose(md_text: str, source_label: str | None = None) -> None:
    """Render long Markdown briefs inside a comfortable-measure white reading card."""
    with st.container(border=True):
        if source_label:
            st.caption(f"Source: `{source_label}`")
        col_main, _ = st.columns([5, 1])
        with col_main:
            st.markdown(md_text)


# ---------------------------------------------------------------- formatting helpers
def is_pct(col: str) -> bool:
    """Column holds a DECIMAL fraction shown as a percent (0.12 -> 12.0%)."""
    return (
        is_pct_col(col)
        or col in FUND_PCT_EXACT
        or col in ADDITIONAL_PCT_COLS
        or col.endswith(("_cov", "_nonpos_weight", "_share"))
        or (
            col.startswith(FUND_PCT_PREFIX)
            and col.endswith(("_wt", "_med", "_lookthru", "_fill_wt", "_fill_med"))
        )
    )


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def shown(df: pd.DataFrame) -> pd.DataFrame:
    """Copy with decimal-fraction columns x100, so they can be formatted as percent."""
    out = df.copy()
    for c in out.columns:
        if is_pct(c) and is_numeric(out[c]):
            out[c] = out[c] * 100
    return out


def extra_help(col: str, *, thai: bool | None = None) -> str | None:
    use_th = is_thai_mode() if thai is None else thai
    if use_th and col in dg.COLUMN_HELP_TH:
        return dg.COLUMN_HELP_TH[col]
    return (
        column_help(col)
        or oc.OUTCOME_LEGEND.get(col)
        or WATCH_LEGEND.get(col)
        or PILLAR_LEGEND.get(col)
        or LAB_LEGEND.get(col)
    )


def column_label(col: str, *, thai: bool | None = None) -> str:
    """Clean human-readable label for table headers (Plain Thai or concise English)."""
    use_th = is_thai_mode() if thai is None else thai
    if use_th and col in dg.COLUMN_LABELS_TH:
        return dg.COLUMN_LABELS_TH[col]
    return COLUMN_LABELS.get(col, col)


def column_config(df: pd.DataFrame) -> dict[str, Any]:
    """Human-readable labels + technical tooltips + unit-aware number formats."""
    cfg: dict[str, Any] = {}
    for c in df.columns:
        label = column_label(c)
        raw_tip = extra_help(c)
        tip = (
            f"[{c}] {raw_tip}"
            if raw_tip and label != c
            else (raw_tip or (f"Field: {c}" if label != c else None))
        )
        if is_pct(c) and is_numeric(df[c]):
            cfg[c] = st.column_config.NumberColumn(label, help=tip, format="%.1f%%")
        elif c in BIG_NUMBERS and is_numeric(df[c]):
            cfg[c] = st.column_config.NumberColumn(label, help=tip, format="compact")
        elif is_numeric(df[c]) and not pd.api.types.is_integer_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(label, help=tip, format="%.2f")
        elif tip or label != c:
            cfg[c] = st.column_config.Column(label, help=tip)
    return cfg


def render_table(df: pd.DataFrame, **kw: Any) -> None:
    st.dataframe(shown(df), column_config=column_config(df), width="stretch", **kw)


def sign_colour(v: Any) -> str:
    if pd.isna(v) or v == 0:
        return ""
    return f"color: {GAIN if v > 0 else LOSS}; font-weight: 500"


def action_colour(v: object) -> str:
    s = str(v).upper()
    if s in ("SELL", "TRIM"):
        return f"color: {LOSS}; font-weight: 700"
    if s in ("ADD", "HOLD"):
        return f"color: {GAIN}; font-weight: 700"
    if s == "WAIT":
        return f"color: {WARN}; font-weight: 700"
    if s == "FROZEN":
        return f"color: {INFO}; font-weight: 700"
    return ""


def watch_status_color(v: object) -> str:
    s = str(v).upper()
    if "TRIGGERED" in s:
        return f"color: {LOSS}; font-weight: 700"
    if "NEAR" in s:
        return f"color: {WARN}; font-weight: 700"
    return f"color: {MUTED}"


def pillar_status_color(v: object) -> str:
    s = str(v).upper()
    if s == "RED":
        return f"color: {LOSS}; font-weight: 700"
    if s == "YELLOW":
        return f"color: {WARN}; font-weight: 700"
    if s == "OK":
        return f"color: {GAIN}; font-weight: 700"
    return f"color: {MUTED}"


def verdict_color(v: object) -> str:
    s = str(v).upper()
    if s == "PASS":
        return f"color: {GAIN}; font-weight: 700"
    if s == "FAIL":
        return f"color: {LOSS}; font-weight: 700"
    if s in ("HYPOTHESIS", "UNPROVEN"):
        return f"color: {WARN}; font-weight: 700"
    if s == "REF":
        return f"color: {INFO}; font-weight: 700"
    return f"color: {MUTED}"


def legend_for_shown(cols: list[str]) -> None:
    lines = [f"- **{column_label(c)}** (`{c}`) — {extra_help(c)}" for c in cols if extra_help(c)]
    if lines:
        with st.expander("Column glossary"):
            st.markdown("\n".join(lines))


# ---------------------------------------------------------------- freshness
def _file_mtime_iso(path: Path) -> str | None:
    if not path.exists():
        return None
    with contextlib.suppress(OSError):
        return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")
    return None


def collect_freshness(
    run_date: str,
    holdings_doc: dict[str, Any] | None = None,
    review_decisions: dict[str, Any] | None = None,
    root: Path | None = None,
) -> list[dict[str, str]]:
    """Date stamps for the key files read by the dashboard (facts only)."""
    base = root or ROOT
    items: list[dict[str, str]] = [{"source": "Evidence pack", "date": run_date}]

    h_asof = str((holdings_doc or {}).get("as_of") or "")
    items.append({"source": "Holdings", "date": h_asof[:10] if h_asof else "missing"})

    rev_date = str((review_decisions or {}).get("price_date") or "")
    items.append(
        {
            "source": "Review",
            "date": rev_date or (_file_mtime_iso(base / "data" / "review.md") or "missing"),
        }
    )

    for label, rel in (
        ("Watch", "data/watch.csv"),
        ("Pillar check", "data/pillar_check.csv"),
        ("EDCA", "data/edca.md"),
        ("Lab ledger", "experiments/ledger.csv"),
    ):
        p = base / rel
        meta_date = None
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        if meta_p.exists():
            with contextlib.suppress(Exception):
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                gen = str(meta.get("generated_utc") or meta.get("as_of") or "")
                if gen:
                    meta_date = gen[:10]
        items.append({"source": label, "date": meta_date or (_file_mtime_iso(p) or "missing")})
    return items


# ---------------------------------------------------------------- Altair chart theme & builders
def style_chart(chart: Any) -> Any:
    """Apply clean editorial styling to any Altair chart."""
    return (
        chart.configure(background="transparent", font="Inter, -apple-system, sans-serif")
        .configure_view(strokeWidth=0)
        .configure_axis(
            domainColor=BORDER,
            tickColor=BORDER,
            gridColor="#F1F5F9",
            gridDash=[3, 3],
            labelColor=MUTED,
            titleColor=SLATE,
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight=600,
            titlePadding=8,
        )
        .configure_legend(
            labelColor=SLATE,
            titleColor=SLATE,
            labelFontSize=11,
            titleFontSize=11,
            orient="top",
        )
    )


def allocation_bar_chart(broker: pd.DataFrame) -> Any:
    """Horizontal allocation bar chart with direct % labels."""
    df = broker[["weight_pct", "value_usd"]].copy().reset_index(names="ticker")
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, color=INFO, height=22)
        .encode(
            y=alt.Y("ticker:N", title=None, sort=None),
            x=alt.X("weight_pct:Q", title="Portfolio weight (%)", scale=alt.Scale(domainMax=100)),
            tooltip=[
                alt.Tooltip("ticker:N", title="Ticker"),
                alt.Tooltip("weight_pct:Q", title="Weight (%)", format=".1f"),
                alt.Tooltip("value_usd:Q", title="Value (USD)", format=",.2f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=11, fontWeight=600, color=INK)
        .encode(
            y=alt.Y("ticker:N", sort=None),
            x="weight_pct:Q",
            text=alt.Text("weight_pct:Q", format=".1f"),
        )
    )
    return style_chart((bars + labels).properties(height=max(160, len(df) * 42)))


def corr_heatmap_chart(corr: pd.DataFrame, height: int = 240) -> Any:
    """Color-coded correlation matrix heatmap with crisp labels."""
    clean = corr.copy()
    clean.index = clean.index.astype(str)
    clean.columns = clean.columns.astype(str)
    tickers = list(clean.index)
    melted = (
        clean.reset_index(names="row")
        .melt(id_vars="row", var_name="col", value_name="corr")
        .dropna(subset=["corr"])
    )
    melted["corr"] = pd.to_numeric(melted["corr"], errors="coerce")
    melted = melted.dropna(subset=["corr"])

    base = alt.Chart(melted).encode(
        x=alt.X("col:N", title=None, sort=tickers, axis=alt.Axis(labelAngle=-35)),
        y=alt.Y("row:N", title=None, sort=tickers),
    )
    rects = base.mark_rect(cornerRadius=3, stroke="#FFFFFF", strokeWidth=1.5).encode(
        color=alt.Color(
            "corr:Q",
            title="1Y Corr",
            scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
        ),
        tooltip=[
            alt.Tooltip("row:N", title="ETF A"),
            alt.Tooltip("col:N", title="ETF B"),
            alt.Tooltip("corr:Q", title="Corr", format=".2f"),
        ],
    )
    if len(tickers) <= 12:
        text = base.mark_text(fontSize=11, fontWeight=600).encode(
            text=alt.Text("corr:Q", format=".2f"),
            color=alt.condition(
                "abs(datum.corr) > 0.62",
                alt.value("#FFFFFF"),
                alt.value(INK),
            ),
        )
        return style_chart((rects + text).properties(height=max(height, len(tickers) * 32)))
    return style_chart(rects.properties(height=max(height, len(tickers) * 22)))


def weight_vs_risk_chart(per_df: pd.DataFrame) -> Any:
    """Side-by-side comparison of portfolio weight (%) and share of variance (%)."""
    df = per_df[["weight", "risk_share"]].copy() * 100.0
    df = df.reset_index(names="ticker").melt(
        id_vars="ticker",
        value_vars=["weight", "risk_share"],
        var_name="metric",
        value_name="pct",
    )
    df["metric"] = df["metric"].map({"weight": "Weight (%)", "risk_share": "Share of risk (%)"})
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("ticker:N", title=None),
            xOffset="metric:N",
            y=alt.Y("pct:Q", title="Percent (%)"),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(
                    domain=["Weight (%)", "Share of risk (%)"],
                    range=[INFO, WARN],
                ),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("ticker:N", title="Ticker"),
                alt.Tooltip("metric:N", title="Measure"),
                alt.Tooltip("pct:Q", title="Value (%)", format=".1f"),
            ],
        )
        .properties(height=250)
    )
    return style_chart(chart)


def watch_distance_chart(view_df: pd.DataFrame) -> Any:
    """Horizontal bar chart of watch condition distances colored by alert status."""
    df = view_df.dropna(subset=["distance"]).copy()
    df["dist_pct"] = pd.to_numeric(df["distance"], errors="coerce") * 100.0
    df["label"] = df["ticker"].astype(str) + " · " + df["when"].astype(str)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=20)
        .encode(
            y=alt.Y("label:N", title=None, sort=None),
            x=alt.X("dist_pct:Q", title="Distance to condition level (%)"),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(
                    domain=["Triggered", "Near (<3%)", "Normal"],
                    range=[LOSS, WARN, "#94A3B8"],
                ),
                legend=alt.Legend(title=None),
            ),
            tooltip=[
                alt.Tooltip("ticker:N", title="Ticker"),
                alt.Tooltip("when:N", title="Condition"),
                alt.Tooltip("status:N", title="Status"),
                alt.Tooltip("level:Q", title="Level", format=".2f"),
                alt.Tooltip("value:Q", title="Current", format=".2f"),
                alt.Tooltip("dist_pct:Q", title="Distance (%)", format="+.1f"),
            ],
        )
    )
    zero = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(strokeDash=[4, 4], color=SLATE)
        .encode(x="x:Q")
    )
    return style_chart((bars + zero).properties(height=max(200, len(df) * 32)))


def growth_valuation_chart(fund_df: pd.DataFrame) -> Any | None:
    """Descriptive scatter: 1Y look-through revenue growth vs forward P/E."""
    need = {"est_rev_growth_1y_lookthru", "fwd_pe_wt"}
    if not need <= set(fund_df.columns):
        return None
    keep = [
        c
        for c in ("est_rev_growth_1y_lookthru", "fwd_pe_wt", "weight_covered", "group")
        if c in fund_df.columns
    ]
    df = fund_df[keep].copy().reset_index(names="etf")
    df["growth_pct"] = pd.to_numeric(df["est_rev_growth_1y_lookthru"], errors="coerce") * 100.0
    df["fwd_pe"] = pd.to_numeric(df["fwd_pe_wt"], errors="coerce")
    df["cov_pct"] = (
        pd.to_numeric(df.get("weight_covered"), errors="coerce").fillna(0.5) * 100.0
        if "weight_covered" in df.columns
        else 50.0
    )
    df["group"] = df["group"].fillna("other").astype(str) if "group" in df.columns else "all"
    df = df.dropna(subset=["growth_pct", "fwd_pe"])
    df = df[(df["fwd_pe"] > 0) & (df["fwd_pe"] < 150)]
    if df.empty:
        return None

    points = (
        alt.Chart(df)
        .mark_circle(opacity=0.82, stroke="#FFFFFF", strokeWidth=1)
        .encode(
            x=alt.X("fwd_pe:Q", title="Forward P/E (harmonic weighted)"),
            y=alt.Y("growth_pct:Q", title="1Y Est. Revenue Growth look-through (%)"),
            size=alt.Size("cov_pct:Q", title="Coverage (%)", scale=alt.Scale(range=[55, 320])),
            color=alt.Color("group:N", title="Group"),
            tooltip=[
                alt.Tooltip("etf:N", title="ETF"),
                alt.Tooltip("group:N", title="Group"),
                alt.Tooltip("fwd_pe:Q", title="Fwd P/E", format=".1f"),
                alt.Tooltip("growth_pct:Q", title="1Y Rev Growth (%)", format=".1f"),
                alt.Tooltip("cov_pct:Q", title="Weight Covered (%)", format=".0f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=8, dy=-3, fontSize=10, color=SLATE, fontWeight=600)
        .encode(x="fwd_pe:Q", y="growth_pct:Q", text="etf:N")
    )
    return style_chart((points + labels).properties(height=380).interactive())


def rrg_quadrant_chart(facts_df: pd.DataFrame) -> Any | None:
    """Descriptive RRG scatter (rrg_ratio vs rrg_momentum) with 100/100 crosshairs."""
    if not {"rrg_ratio", "rrg_momentum"} <= set(facts_df.columns):
        return None
    keep = [c for c in ("rrg_ratio", "rrg_momentum", "rrg_quadrant") if c in facts_df.columns]
    df = facts_df[keep].copy().reset_index(names="ticker")
    df["rrg_ratio"] = pd.to_numeric(df["rrg_ratio"], errors="coerce")
    df["rrg_momentum"] = pd.to_numeric(df["rrg_momentum"], errors="coerce")
    df = df.dropna(subset=["rrg_ratio", "rrg_momentum"])
    if df.empty:
        return None
    df["rrg_quadrant"] = (
        df["rrg_quadrant"].fillna("unknown").astype(str)
        if "rrg_quadrant" in df.columns
        else "unknown"
    )

    quad_colors = alt.Scale(
        domain=["Leading", "Improving", "Weakening", "Lagging"],
        range=[GAIN, INFO, WARN, LOSS],
    )
    pts = (
        alt.Chart(df)
        .mark_circle(size=105, opacity=0.88, stroke="#FFFFFF", strokeWidth=1)
        .encode(
            x=alt.X("rrg_ratio:Q", title="RS-Ratio (100 = benchmark)", scale=alt.Scale(zero=False)),
            y=alt.Y(
                "rrg_momentum:Q",
                title="RS-Momentum (100 = flat)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color("rrg_quadrant:N", title="Quadrant", scale=quad_colors),
            tooltip=[
                alt.Tooltip("ticker:N", title="Ticker"),
                alt.Tooltip("rrg_quadrant:N", title="Quadrant"),
                alt.Tooltip("rrg_ratio:Q", title="RS-Ratio", format=".2f"),
                alt.Tooltip("rrg_momentum:Q", title="RS-Momentum", format=".2f"),
            ],
        )
    )
    lbl = (
        alt.Chart(df)
        .mark_text(align="left", dx=8, dy=-3, fontSize=10, color=SLATE, fontWeight=600)
        .encode(x="rrg_ratio:Q", y="rrg_momentum:Q", text="ticker:N")
    )
    vline = (
        alt.Chart(pd.DataFrame({"x": [100]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED)
        .encode(x="x:Q")
    )
    hline = (
        alt.Chart(pd.DataFrame({"y": [100]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED)
        .encode(y="y:Q")
    )
    return style_chart((vline + hline + pts + lbl).properties(height=380).interactive())


def edca_timeline_chart(ledger: pd.DataFrame, currency: str) -> Any | None:
    """Monthly cumulative invested amount (plan currency) and reserve balance (USD)."""
    if ledger.empty or "buy_month" not in ledger.columns:
        return None
    df = ledger.copy()
    df["buy_month"] = df["buy_month"].astype(str)
    df["invest_now"] = pd.to_numeric(df.get("invest_now"), errors="coerce").fillna(0.0)
    df["reserve_usd"] = pd.to_numeric(df.get("reserve_usd"), errors="coerce")
    monthly = (
        df.groupby("buy_month", as_index=False)
        .agg(monthly_invest=("invest_now", "sum"), reserve_usd=("reserve_usd", "last"))
        .sort_values("buy_month")
    )
    if monthly.empty:
        return None
    monthly["cum_invest"] = monthly["monthly_invest"].cumsum()

    inv_label = f"Cumulative invested ({currency})"
    bars = (
        alt.Chart(monthly)
        .mark_bar(opacity=0.35, color=INFO, cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("buy_month:N", title="Buy month"),
            y=alt.Y("monthly_invest:Q", title=f"Monthly ({currency})"),
            tooltip=[
                alt.Tooltip("buy_month:N", title="Month"),
                alt.Tooltip("monthly_invest:Q", title=f"Monthly ({currency})", format=",.0f"),
                alt.Tooltip("cum_invest:Q", title=inv_label, format=",.0f"),
                alt.Tooltip("reserve_usd:Q", title="Reserve (USD)", format=",.2f"),
            ],
        )
    )
    line = (
        alt.Chart(monthly)
        .mark_line(point=alt.OverlayMarkDef(size=65, filled=True), color=TEAL, strokeWidth=2.5)
        .encode(
            x=alt.X("buy_month:N", title="Buy month"),
            y=alt.Y("cum_invest:Q", title=inv_label),
        )
    )
    return style_chart(alt.layer(bars, line).resolve_scale(y="independent").properties(height=250))


def lab_tradeoff_chart(df: pd.DataFrame, x_col: str, y_col: str) -> Any | None:
    """Scatter of Beat-QQQ Lab ideas: excess return vs drawdown or abandonment."""
    if not {x_col, y_col} <= set(df.columns):
        return None
    view = df.copy()
    view["x_pct"] = pd.to_numeric(view[x_col], errors="coerce") * 100.0
    view["y_pct"] = pd.to_numeric(view[y_col], errors="coerce") * 100.0
    view = view.dropna(subset=["x_pct", "y_pct"])
    if view.empty:
        return None
    view["hindsight_str"] = view["hindsight"].astype(str)

    v_scale = alt.Scale(
        domain=["PASS", "HYPOTHESIS", "REF", "NO_EVIDENCE", "FAIL"],
        range=[GAIN, WARN, INFO, MUTED, LOSS],
    )
    pts = (
        alt.Chart(view)
        .mark_circle(size=135, opacity=0.9, stroke="#FFFFFF", strokeWidth=1.2)
        .encode(
            x=alt.X("x_pct:Q", title=f"{column_label(x_col)} (%)"),
            y=alt.Y("y_pct:Q", title=f"{column_label(y_col)} (%)"),
            color=alt.Color("verdict:N", title="Verdict", scale=v_scale),
            tooltip=[
                alt.Tooltip("id:N", title="ID"),
                alt.Tooltip("slug:N", title="Idea"),
                alt.Tooltip("channel:N", title="Channel"),
                alt.Tooltip("verdict:N", title="Verdict"),
                alt.Tooltip("hindsight_str:N", title="Hindsight"),
                alt.Tooltip("x_pct:Q", title=f"{column_label(x_col)} (%)", format="+.1f"),
                alt.Tooltip("y_pct:Q", title=f"{column_label(y_col)} (%)", format="+.1f"),
            ],
        )
    )
    lbl = (
        alt.Chart(view)
        .mark_text(align="left", dx=9, dy=-3, fontSize=10, color=SLATE, fontWeight=600)
        .encode(x="x_pct:Q", y="y_pct:Q", text="id:N")
    )
    hline = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(strokeDash=[4, 4], color=SLATE)
        .encode(y="y:Q")
    )
    return style_chart((hline + pts + lbl).properties(height=350).interactive())
