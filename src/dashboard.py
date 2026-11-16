"""Streamlit dashboard: a window onto the evidence pack and the owner's holdings.

Run with `make app`. It only DISPLAYS what `make brief` already computed plus the broker
positions in config/holdings.yaml. Nothing here scores, ranks, labels or recommends: tables
keep the file's order (the reader may click a header to sort), and colour is only ever the
sign of a profit/loss. Every figure is dated with where it came from.
"""

from __future__ import annotations

import contextlib
import json
import sys
from datetime import date
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import yaml  # noqa: E402
import yfinance as yf  # noqa: E402

import edca as ed  # noqa: E402
import holdings as hd  # noqa: E402
import outcomes as oc  # noqa: E402
import review as rv  # noqa: E402
import runs as rn  # noqa: E402
from digest import _DEFAULT_COLS as FACT_COLS_DEFAULT  # noqa: E402
from digest import column_help, is_pct_col  # noqa: E402
from etf_universe import universe_tickers  # noqa: E402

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
_BIG_NUMBERS = {"aum", "market_cap", "revenue", "avg_dollar_vol_20d"}
_FUND_PCT_PREFIX = (
    "net_margin",
    "gross_margin",
    "rev_growth",
    "earnings_growth",
    "roe",
    "est_rev_growth",
    "est_eps_rev90",
)
_FUND_PCT_EXACT = {
    "net_margin",
    "gross_margin",
    "rev_growth",
    "earnings_growth",
    "roe",
    "weight",
    "weight_covered",
    "ccy_mismatch_weight",
    "profitable_weight",
    "profitable_share_of_covered",
    "fwd_over_trail_cov",
    "top1_weight",
    "top3_weight",
    "yield",
}
_GAIN, _LOSS = "#2e9e5b", "#d6455d"
_ADDITIONAL_PCT_COLS = {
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
}

_WATCH_LEGEND = {
    "when": "Condition type: close_above, close_below, close_above_sma200, close_below_chandelier, breadth_above, etc.",
    "level": "Target threshold level (price or ratio)",
    "value": "Actual current value of the underlying metric",
    "distance": "Distance from current value to condition level (value / level - 1)",
    "met_latest": "True if condition holds on the latest close bar",
    "first_met_in_window": "First date within the 5-bar lookback window that met the condition",
    "note": "Analyst note or reason from config/watch.yaml",
    "status": "Alert state: 🔴 Triggered, 🟡 Near (<3%), ⚪ Normal",
}


# ---------------------------------------------------------------- display helpers
def _is_pct(col: str) -> bool:
    """Column holds a DECIMAL fraction shown as a percent (0.12 -> 12.0%)."""
    return (
        is_pct_col(col)
        or col in _FUND_PCT_EXACT
        or col in _ADDITIONAL_PCT_COLS
        or col.endswith(("_cov", "_nonpos_weight", "_share"))
        or (col.startswith(_FUND_PCT_PREFIX) and col.endswith(("_wt", "_med", "_lookthru")))
    )


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _shown(df: pd.DataFrame) -> pd.DataFrame:
    """Copy with decimal-fraction columns x100, so they can be formatted as percent."""
    out = df.copy()
    for c in out.columns:
        if _is_pct(c) and _numeric(out[c]):
            out[c] = out[c] * 100
    return out


def _column_config(df: pd.DataFrame) -> dict:
    """Header tooltips from digest.METRIC_LEGEND and outcomes.OUTCOME_LEGEND plus unit-aware formats."""
    cfg = {}
    for c in df.columns:
        tip = column_help(c) or oc.OUTCOME_LEGEND.get(c) or _WATCH_LEGEND.get(c)
        if _is_pct(c) and _numeric(df[c]):
            cfg[c] = st.column_config.NumberColumn(help=tip, format="%.1f%%")
        elif c in _BIG_NUMBERS and _numeric(df[c]):
            cfg[c] = st.column_config.NumberColumn(help=tip, format="compact")
        elif _numeric(df[c]) and not pd.api.types.is_integer_dtype(df[c]):
            cfg[c] = st.column_config.NumberColumn(help=tip, format="%.2f")
        elif tip:
            cfg[c] = st.column_config.Column(help=tip)
    return cfg


def _table(df: pd.DataFrame, **kw) -> None:
    st.dataframe(_shown(df), column_config=_column_config(df), width="stretch", **kw)


def _sign_colour(v) -> str:
    if pd.isna(v) or v == 0:
        return ""
    return f"color: {_GAIN if v > 0 else _LOSS}"


def _action_colour(v: object) -> str:
    s = str(v).upper()
    if s in ("SELL", "TRIM"):
        return f"color: {_LOSS}; font-weight: bold"
    if s in ("ADD", "HOLD"):
        return f"color: {_GAIN}; font-weight: bold"
    if s == "WAIT":
        return "color: #e69138; font-weight: bold"
    if s == "FROZEN":
        return "color: #3b82f6; font-weight: bold"
    return ""


def _watch_status_color(v: object) -> str:
    s = str(v)
    if "Triggered" in s:
        return f"color: {_LOSS}; font-weight: bold"
    if "Near" in s:
        return "color: #e69138; font-weight: bold"
    return "color: #888888"


def _legend_for_shown(cols: list[str]) -> None:
    lines = [f"- `{c}` — {column_help(c)}" for c in cols if column_help(c)]
    if lines:
        with st.expander("What these columns mean"):
            st.markdown("\n".join(lines))


# ---------------------------------------------------------------- cached loaders
@st.cache_data(ttl=60)
def _review_doc() -> dict:
    dec_path = _ROOT / "data" / "review_decisions.json"
    md_path = _ROOT / "data" / "review.md"
    decisions = {}
    md_text = ""
    if dec_path.exists():
        with contextlib.suppress(Exception):
            decisions = json.loads(dec_path.read_text(encoding="utf-8"))
    if md_path.exists():
        with contextlib.suppress(Exception):
            md_text = md_path.read_text(encoding="utf-8")
    return {"decisions": decisions, "md": md_text}


@st.cache_data(ttl=60)
def _watch_doc() -> dict:
    csv_path = _ROOT / "data" / "watch.csv"
    md_path = _ROOT / "data" / "watch.md"
    cfg_path = _ROOT / "config" / "watch.yaml"
    df = pd.DataFrame()
    md_text = ""
    cfg = {}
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
def _edca_doc() -> dict:
    cfg_path = _ROOT / "config" / "edca.yaml"
    ledger_path = _ROOT / "analysis" / "edca" / "ledger.csv"
    md_path = _ROOT / "data" / "edca.md"
    cfg = {}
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


def edca_summary(plan: ed.EdcaPlan | None, ledger: pd.DataFrame) -> dict:
    """The latest buy month's rows, the buy-back reserve after every recorded month,
    and the funds the plan bought against the review. Facts from the ledger."""
    out = {"month": None, "this_month": pd.DataFrame(), "against_review": []}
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
def _outcomes_doc() -> dict:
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
def _holdings_doc() -> dict:
    return hd.load_holdings()


@st.cache_data(ttl=60)
def _run(run_date: str) -> rn.Run:
    return rn.load_run(run_date)


@st.cache_data(ttl=60)
def _history(metric: str, tickers: tuple[str, ...]) -> pd.DataFrame:
    return rn.facts_history(metric, list(tickers))


@st.cache_data(ttl=300, show_spinner="Fetching daily bars from yfinance...")
def _fetch_closes(tickers: tuple[str, ...]) -> dict:
    """{ticker: (date, close)} from yfinance daily bars; failures land in `errors`."""
    closes, errors = {}, {}
    for tk in tickers:
        try:
            got = hd.last_close(yf.Ticker(tk).history(period="5d"))
        except Exception as e:  # network / vendor failure: show it, don't hide it
            errors[tk] = f"{type(e).__name__}: {e}"
            continue
        if got is None:
            errors[tk] = "no priced bar returned"
        else:
            closes[tk] = got
    return {"closes": closes, "errors": errors}


@st.cache_data(ttl=300, show_spinner="Fetching two years of daily bars from yfinance...")
def _fetch_history(tickers: tuple[str, ...], period: str = "2y") -> dict:
    """{"closes": wide auto-adjusted daily closes, "errors": {ticker: message}}."""
    try:
        raw = yf.download(
            list(tickers), period=period, interval="1d", auto_adjust=True, progress=False
        )["Close"]
    except Exception as e:  # network / vendor failure: show it, don't hide it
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
def _sidebar(run_dates: list[str]) -> rn.Run:
    st.sidebar.header("Evidence pack")
    run_date = st.sidebar.selectbox("Run date", list(reversed(run_dates)), index=0)
    run = _run(run_date)
    meta = run.meta
    today = date.today().isoformat()
    if run_date != today:
        st.sidebar.warning(
            f"This pack is from {run_date}; today is {today}. Prices are as of each "
            "row's `quote_date`. Run `make brief` for a fresh pack."
        )
    st.sidebar.caption(
        f"generated {meta.get('generated_utc', '?')}  \n"
        f"git `{meta.get('git_sha', '?')}`"
        + (" (**dirty**: code differed from this sha)" if meta.get("git_dirty") else "")
        + f"  \nETFs: {meta.get('n_etfs', '?')}"
        + (f"  \nas-of: {meta['as_of']}" if meta.get("as_of") else "")
    )
    if run.facts is not None and "quote_date" in run.facts:
        qd = run.facts["quote_date"].dropna()
        if not qd.empty:
            st.sidebar.caption(f"price bars: {qd.min()} to {qd.max()}")
    st.sidebar.caption("Facts only. Nothing here scores, ranks or recommends.")
    return run


# ---------------------------------------------------------------- tabs
def _tab_portfolio(run: rn.Run) -> None:
    doc = _holdings_doc()
    broker = hd.positions_frame(doc)
    acct = doc.get("account_totals", {})
    summed = hd.totals(broker)
    fx = doc.get("usd_thb")

    st.subheader("Broker snapshot")
    st.caption(
        f"{doc.get('broker', 'broker')} app, {doc.get('as_of', '?')}. Prices are the app's "
        "intraday display at that moment, not a close. Source: config/holdings.yaml."
    )
    cost = acct.get("cost_usd", summed["cost_usd"])
    value = acct.get("value_usd", summed["value_usd"])
    pnl = acct.get("unrealized_pnl_usd", value - cost)
    pnl_pct = acct.get("unrealized_pnl_pct", (value - cost) / cost * 100 if cost else float("nan"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Cost (USD)", f"{cost:,.2f}")
    c2.metric("Value (USD)", f"{value:,.2f}")
    c3.metric("Unrealized P/L (USD)", f"{pnl:+,.2f}", f"{pnl_pct:+.2f}%")
    if "value_thb" in acct and fx:
        st.caption(f"Value = {acct['value_thb']:,.2f} THB at the app's 1 USD = {fx} THB.")

    shown = broker[[c for c in broker.columns if c != "name"] + ["name"]]
    styled = shown.style.map(_sign_colour, subset=["pnl_usd", "pnl_pct"])
    st.dataframe(
        styled,
        width="stretch",
        column_config={
            "shares": st.column_config.NumberColumn(format="%.7f"),
            "avg_cost_usd": st.column_config.NumberColumn("avg cost", format="%.4f"),
            "cost_usd": st.column_config.NumberColumn("cost", format="%.2f"),
            "last_price_usd": st.column_config.NumberColumn("app price", format="%.2f"),
            "value_usd": st.column_config.NumberColumn("value", format="%.2f"),
            "pnl_usd": st.column_config.NumberColumn("P/L USD", format="%+.2f"),
            "pnl_pct": st.column_config.NumberColumn("P/L %", format="%+.2f%%"),
            "weight_pct": st.column_config.NumberColumn("weight", format="%.2f%%"),
        },
    )
    gaps = hd.account_total_gaps(doc)
    if any(abs(g) >= 0.05 for g in gaps.values()):
        st.warning(f"Positions do not add up to the broker's account totals: {gaps}")
    st.bar_chart(broker["weight_pct"], y_label="weight % (broker snapshot)", height=220)

    st.subheader("Recompute at the last yfinance daily bar")
    st.caption(
        "Opt-in network call. shares x the last daily bar yfinance returns, cost unchanged. "
        "While the US market is open that bar is still forming, so it is an intraday price, "
        "not a close; bars can also lag a session behind other sources. A cross-check, "
        "not a quote."
    )
    if st.button("Fetch last daily bars"):
        st.session_state["closes"] = _fetch_closes(tuple(broker.index))
    got = st.session_state.get("closes")
    if got:
        closes = {tk: px for tk, (_, px) in got["closes"].items()}
        marked = hd.mark_to_prices(broker, closes)
        marked.insert(0, "bar_date", [got["closes"].get(tk, (None,))[0] for tk in marked.index])
        marked.insert(1, "app_price_usd", broker["last_price_usd"])
        st.dataframe(
            marked.style.map(_sign_colour, subset=["pnl_usd", "pnl_pct"]),
            width="stretch",
            column_config={
                "price_usd": st.column_config.NumberColumn("yf last bar", format="%.2f"),
                "app_price_usd": st.column_config.NumberColumn("app price", format="%.2f"),
                "cost_usd": st.column_config.NumberColumn("cost", format="%.2f"),
                "value_usd": st.column_config.NumberColumn("value", format="%.2f"),
                "pnl_usd": st.column_config.NumberColumn("P/L USD", format="%+.2f"),
                "pnl_pct": st.column_config.NumberColumn("P/L %", format="%+.2f%%"),
                "weight_pct": st.column_config.NumberColumn("weight", format="%.2f%%"),
            },
        )
        if got["errors"]:
            st.error("No price for: " + "; ".join(f"{t} ({m})" for t, m in got["errors"].items()))
        else:
            t = hd.totals(marked)
            st.caption(
                f"Total {t['value_usd']:,.2f} USD vs cost {t['cost_usd']:,.2f}: "
                f"{t['pnl_usd']:+,.2f} USD ({t['pnl_pct']:+.2f}%)."
            )

    _portfolio_risk_section(broker)

    st.subheader(f"Facts for held tickers (pack {run.date})")
    not_covered = hd.missing_from_watchlist(broker.index, universe_tickers())
    in_pack = [] if run.facts is None else [t for t in broker.index if t in run.facts.index]
    if in_pack:
        cols = [c for c in FACT_COLS_DEFAULT if c in run.facts.columns]
        _table(run.facts.loc[in_pack, cols])
        letf_cols = [c for c in run.facts.columns if c.startswith("letf_")]
        levered = [t for t in in_pack if letf_cols and pd.notna(run.facts.loc[t, "letf_leverage"])]
        if levered:
            st.caption(
                "Daily-reset leveraged / inverse funds: return vs leverage x the underlying, split "
                "into the volatility/path effect and costs, plus the yearly variance drag. The "
                "underlying is the watchlist tag and may be a proxy for the fund's own index."
            )
            _table(run.facts.loc[levered, letf_cols])
    if not_covered:
        st.info(
            f"No facts for {', '.join(not_covered)}: not in config/watchlist.yaml, so `make "
            "brief` does not fetch them. That list is yours to edit."
        )
    stale = [t for t in broker.index if t not in not_covered and t not in in_pack]
    if stale:
        st.info(f"{', '.join(stale)} is in the watchlist but has no row in the {run.date} pack.")


def _portfolio_risk_section(broker: pd.DataFrame) -> None:
    st.subheader("Risk of the current mix")
    st.caption(
        "Opt-in network call: two years of auto-adjusted daily closes from yfinance. Shares x "
        "the last close give today's weights; that mix is replayed over the trailing common "
        "window, rebalanced daily. It describes the mix, not your realised P&L, and does not "
        "say what the mix should be."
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
        f"{summ['n_days']} common trading days, {summ['start']} to {summ['end']} "
        "(the youngest holding sets the start)."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Annualised volatility", f"{summ['ann_vol']:.1%}")
    c2.metric("Max drawdown of the mix", f"{summ['max_drawdown']:.1%}")
    c3.metric("Worst 21-day return", f"{summ['worst_21d']:.1%}")
    st.dataframe(
        per * [100, 100, 100, 1],
        width="stretch",
        column_config={
            "weight": st.column_config.NumberColumn("weight", format="%.1f%%"),
            "ann_vol": st.column_config.NumberColumn("ann. vol", format="%.1f%%"),
            "risk_share": st.column_config.NumberColumn(
                "share of risk",
                format="%.1f%%",
                help="Share of the mix's variance from this position; sums to 100%, "
                "negative = it offsets the rest.",
            ),
            "corr_to_portfolio": st.column_config.NumberColumn("corr to mix", format="%.2f"),
        },
    )
    st.caption("Correlation of daily returns, same window.")
    st.dataframe(rets.corr().round(2), width="stretch")


def _tab_facts(run: rn.Run) -> None:
    if run.facts is None:
        st.info(f"The {run.date} pack has no facts.csv.")
        return
    f = run.facts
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
    options = list(f.columns)
    with st.expander("Choose columns"):
        cols = st.multiselect(
            "Columns",
            options,
            default=[c for c in FACT_COLS_DEFAULT if c in f.columns],
            label_visibility="collapsed",
        )
    st.caption(
        f"{len(view)} of {len(f)} ETFs, file order (ticker). Click a header to sort yourself; "
        "hover a header for units."
    )
    if "error" in f and f["error"].notna().any():
        bad = list(f.index[f["error"].notna()])
        st.warning(f"Rows with no metrics: {', '.join(bad)} (see the `error` column).")
    if cols:
        _table(view[cols])
        _legend_for_shown(cols)


def _tab_fundamentals(run: rn.Run) -> None:
    if run.fundamentals is None:
        st.info(f"The {run.date} pack has no fundamentals (made with --no-fundamentals).")
        return
    from fundamentals import LEGACY_ROLLUP_METHOD  # local: keeps app start-up light

    fund = run.fundamentals
    if (
        "rollup_method" not in fund
    ):  # packs from before the harmonic roll-up (db.save_run does the same)
        fund = fund.assign(rollup_method=LEGACY_ROLLUP_METHOD)
    methods = sorted(fund["rollup_method"].dropna().unique())
    st.caption(
        "Built from each fund's listed top holdings only (see `weight_covered`). "
        "Read the weighted figure (_wt) next to the median (_med): when they diverge a few "
        f"holdings drive the weighted one. Roll-up method: {', '.join(methods) or 'unknown'}; "
        "never compare multiples across methods."
    )
    if run.facts is not None:
        fund = run.facts[["name", "group"]].join(fund, how="right")
    options = list(fund.columns)
    with st.expander("Choose columns"):
        cols = st.multiselect(
            "Columns",
            options,
            default=["name", "group", *[c for c in FUND_COLS_DEFAULT if c in options]],
            key="fund_cols",
            label_visibility="collapsed",
        )
    if cols:
        _table(fund[cols])
        _legend_for_shown(cols)

    if run.constituents is not None and not run.constituents.empty:
        st.subheader("Holdings behind one fund")
        pick = st.selectbox("Fund", list(fund.index), key="fund_pick")
        rows = run.constituents[run.constituents["etf"] == pick].drop(columns=["etf"])
        _table(rows.reset_index(drop=True), hide_index=True)


def _tab_macro(run: rn.Run) -> None:
    if run.macro is None:
        st.info(f"The {run.date} pack has no macro.csv.")
        return
    st.caption("Levels and changes of the macro proxies; spreads are plain subtraction.")
    st.dataframe(run.macro, width="stretch", hide_index=True)
    if run.macro_ratios:
        with st.expander("macro_ratios.json"):
            st.json(run.macro_ratios)


def _tab_history(run: rn.Run) -> None:
    if run.facts is None:
        st.info(f"The {run.date} pack has no facts.csv.")
        return
    f = run.facts
    metrics = [c for c in f.columns if c not in _IDENTITY and _numeric(f[c])]
    held = [t for t in hd.positions_frame(_holdings_doc()).index if t in f.index]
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
                f"{since} on are charted, and none has it for these ETFs yet."
            )
        else:
            st.info("No run has that metric for these ETFs.")
        return
    tip = column_help(metric)
    st.caption(
        f"`{metric}`: {tip}. One point per run (its last price bar), so it moves only when "
        f"a new pack is made. {len(hist)} point(s)."
        + (" Plotted x100, as percent." if _is_pct(metric) else "")
    )
    plot = hist * 100 if _is_pct(metric) else hist
    st.line_chart(plot, y_label=f"{metric} (%)" if _is_pct(metric) else metric)
    with st.expander("Values"):
        st.dataframe(plot.T, width="stretch")


def _tab_review(run: rn.Run) -> None:
    data = _review_doc()
    decisions = data.get("decisions", {})
    md_text = data.get("md", "")
    if not decisions and not md_text:
        st.info(
            "No review found in data/review_decisions.json or data/review.md. Run `make review` first."
        )
        return

    st.subheader("Portfolio review (target.yaml rules)")
    price_date = decisions.get("price_date", "?")
    pack_date = decisions.get("pack_date", "?")
    st.caption(
        f"Price date: {price_date} | Evidence pack: {pack_date}. "
        "Rule-implied actions from config/target.yaml applied to config/holdings.yaml. "
        "Facts and arithmetic, not advice."
    )

    rows = decisions.get("rows", {})
    if rows:
        df_sheet = pd.DataFrame.from_dict(rows, orient="index")
        df_sheet.index.name = "ticker"
        styled = df_sheet.style.map(
            _action_colour, subset=["action"] if "action" in df_sheet.columns else []
        )
        st.dataframe(styled, width="stretch")
        st.caption(
            "why = rule fired; flip = condition to pass gate; weight = now → after rule trades; "
            "exit = exit_if level; prior = price rank tercile; gate_record = trend gate history vs holding; "
            "if_unfrozen = gate verdict if unfrozen; replace_with = candidates passing replace_* rules."
        )

        tickers = [t for t in df_sheet.index if str(t).upper() != "CASH"]
        pack_dir = _ROOT / "analysis" / "runs" / run.date
        ev = rv.evidence_table(tickers, pack_dir)
        if ev is not None and not ev.empty:
            st.subheader("Pack evidence for reviewed funds")
            st.caption(
                "Facts from the evidence pack for context (no rule uses them directly). "
                "net_flow_3m_pct: net flows / assets from SEC N-PORT (delayed 1-5m); "
                "rec_chg_3m_wt: analyst recommendation rating change; earn_weight_7d: constituent earnings in 7d."
            )
            _table(ev)

    if md_text:
        with st.expander("Full review document (data/review.md)", expanded=not bool(rows)):
            st.markdown(md_text)


def _tab_watch(run: rn.Run) -> None:
    data = _watch_doc()
    df = data.get("df", pd.DataFrame())
    md_text = data.get("md", "")
    cfg = data.get("config", {})

    if df.empty and not md_text and not cfg:
        st.info(
            "No watch conditions found under config/watch.yaml or data/watch.csv. Run `make watch` first."
        )
        return

    st.subheader("Watch conditions & alerts (config/watch.yaml)")
    st.caption(
        "Conditions the owner asked to be told about, checked against recent closes. "
        "met_latest = holds on the latest close; distance = value / level - 1 (decimal). "
        "Facts only, no recommendations."
    )

    if not df.empty:

        def _get_status(r: pd.Series) -> str:
            if bool(r.get("met_latest")):
                return "🔴 Triggered"
            dist = r.get("distance")
            if pd.notna(dist) and abs(float(dist)) <= 0.03:
                return "🟡 Near (<3%)"
            return "⚪ Normal"

        view_df = df.copy()
        view_df.insert(0, "status", view_df.apply(_get_status, axis=1))

        n_total = len(view_df)
        n_triggered = int((view_df["status"] == "🔴 Triggered").sum())
        n_near = int((view_df["status"] == "🟡 Near (<3%)").sum())
        n_normal = n_total - n_triggered - n_near

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total watched", str(n_total))
        c2.metric("Triggered today", str(n_triggered))
        c3.metric("Near level (<3%)", str(n_near))
        c4.metric("Normal / Safe", str(n_normal))

        if n_triggered > 0:
            trig_rows = view_df[view_df["status"] == "🔴 Triggered"]
            items = [f"**{r['ticker']}** ({r['when']})" for _, r in trig_rows.iterrows()]
            st.error(f"🔴 **Triggered alert:** {', '.join(items)}")
        if n_near > 0:
            near_rows = view_df[view_df["status"] == "🟡 Near (<3%)"]
            items = [
                f"**{r['ticker']}** ({r['when']}, distance: {r['distance']:+.1%})"
                for _, r in near_rows.iterrows()
                if pd.notna(r.get("distance"))
            ]
            st.warning(f"🟡 **Approaching trigger (<3%):** {', '.join(items)}")

        left, mid, right = st.columns([1, 1, 2])
        all_statuses = ["All", "🔴 Triggered", "🟡 Near (<3%)", "⚪ Normal"]
        sel_status = left.selectbox("Filter status", all_statuses, index=0)
        when_kinds = sorted(view_df["when"].dropna().unique()) if "when" in view_df.columns else []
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
                hit = hit | filtered["note"].fillna("").str.upper().str.contains(query, regex=False)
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
        styled = _shown(filtered[disp_cols])
        styled_df = styled.style.map(_watch_status_color, subset=["status"])
        if "distance" in styled.columns:
            styled_df = styled_df.map(_sign_colour, subset=["distance"])

        st.dataframe(
            styled_df,
            column_config=_column_config(filtered[disp_cols]),
            width="stretch",
            hide_index=True,
        )

        price_df = view_df.dropna(subset=["distance"]).copy()
        if not price_df.empty:
            st.subheader("Distance to condition level (%)")
            price_df["dist_pct"] = price_df["distance"] * 100
            chart_labels = price_df["ticker"] + ": " + price_df["when"]
            chart_series = pd.Series(price_df["dist_pct"].values, index=chart_labels)
            st.bar_chart(chart_series, y_label="Distance to level (%)", height=240)

    if md_text:
        with st.expander("Watch report markdown (data/watch.md)", expanded=df.empty):
            st.markdown(md_text)


def _tab_edca(run: rn.Run) -> None:
    data = _edca_doc()
    cfg = data.get("config", {})
    plan = data.get("plan")
    ledger = data.get("ledger", pd.DataFrame())
    md_text = data.get("md", "")

    if not cfg and ledger.empty and not md_text:
        st.info(
            "No EDCA data found under config/edca.yaml or analysis/edca/ledger.csv. "
            "Run `make edca` first."
        )
        return

    st.subheader("Enhanced Dollar-Cost Averaging (EDCA)")
    st.caption(
        "Monthly Dunham-Friesen (2012) step rule: invest base each month; add step if the last "
        "completed month was down, subtract it if up. " + edca_policy_text(plan) + " "
        "Take profit sells part of a fund far above its SMA200 into a USD buy-back reserve; "
        "deploy spends part of that reserve when the fund is far below its 252-day high. "
        "Levels are the owner's (config/edca.yaml); figures are what make edca wrote."
    )
    if data.get("plan_error"):
        st.warning(f"config/edca.yaml does not load: {data['plan_error']}")
    summary = edca_summary(plan, ledger)
    _edca_plan_metrics(cfg, summary, plan)
    if summary["month"] is not None:
        _edca_month_block(summary, cfg.get("currency", "USD"), md_text)
        st.subheader("Contribution ledger (analysis/edca/ledger.csv)")
        st.caption(
            "Every buy month, one row per fund and kind (buy / to_reserve / take_profit / "
            "deploy). actual_usd and note are the owner's log; the reserve counts actual_usd first."
        )
        _table(ledger.set_index("buy_month"))

    if md_text:
        with st.expander("Latest EDCA brief (data/edca.md)", expanded=ledger.empty):
            st.markdown(md_text)


def _edca_plan_metrics(cfg: dict, summary: dict, plan: ed.EdcaPlan | None) -> None:
    """The plan in two rows of metrics: amounts and status, then the reserve and the cycle."""
    m_range = cfg.get("monthly_range")
    currency = cfg.get("currency", "USD")
    c1, c2, c3, c4 = st.columns(4)
    if m_range and len(m_range) == 2:
        c1.metric("Monthly range", f"{m_range[0]:,} - {m_range[1]:,} {currency}")
        base = (m_range[0] + m_range[1]) / 2
        step = (m_range[1] - m_range[0]) / 2
        c2.metric("Base ± Step", f"{base:,.0f} ± {step:,.0f} {currency}")
    elif "base" in cfg:
        c1.metric("Base amount", f"{cfg.get('base', 0):,} {currency}")
        c2.metric("Step amount", f"±{cfg.get('step', 0):,} {currency}")
    else:
        c1.metric("Currency", currency)
        c2.metric("Base / Step", "From target.yaml")
    funds = ", ".join(f"{t} {w:g}" for t, w in plan.funds.items()) if plan and plan.funds else ""
    c3.metric(
        "On blocked fund",
        str(cfg.get("on_blocked", "hold")).upper(),
        help="hold = keep cash; buy = invest anyway" + (f" | funds: {funds}" if funds else ""),
    )
    c4.metric(
        "Plan status",
        "Confirmed" if cfg.get("confirmed", False) else "Unconfirmed",
        help="confirmed: true writes to ledger.csv",
    )
    r1, r2, r3 = st.columns(3)
    unconfirmed = summary["unconfirmed"]
    r1.metric(
        "Reserve (USD)",
        f"{summary['reserve_usd']:,.2f}",
        help="reserve_start_usd + take-profit proceeds + buys sent to the reserve − deploys; "
        + (f"{unconfirmed} row(s) counted from the rule's estimate (no actual_usd)" if unconfirmed
           else "every row confirmed by actual_usd"),
    )  # fmt: skip
    for col, (label, value) in zip((r2, r3), edca_cycle_rules(plan).items(), strict=True):
        col.metric(label, value, help="set in config/edca.yaml (fractions, not percent)")


def _edca_month_block(summary: dict, currency: str, md_text: str) -> None:
    """The latest buy month: totals, the dissent line, the cycle lines and the rows."""
    month, this_month = summary["month"], summary["this_month"]
    st.subheader(f"This month ({month})")
    if summary["against_review"]:
        st.warning(
            f"Bought against the review: {', '.join(summary['against_review'])} "
            "(make review does not rate it HOLD/ADD; on_blocked: buy buys it anyway)."
        )
    invest = pd.to_numeric(this_month.get("invest_now"), errors="coerce")
    held = pd.to_numeric(this_month.get("held_back"), errors="coerce")
    flow = pd.to_numeric(this_month.get("reserve_flow_usd"), errors="coerce")
    mc1, mc2, mc3 = st.columns(3)
    mc1.metric(f"Invest now ({currency})", f"{invest.sum():,.2f}")
    mc2.metric(f"Held back as cash ({currency})", f"{held.sum():,.2f}")
    mc3.metric("Into / out of reserve (USD)", f"{flow.sum():+,.2f}")
    section = edca_cycle_section(md_text)
    if section:
        st.markdown(section)
    show_cols = [
        c
        for c in [
            "ticker", "kind", "status", "signal_month", "signal_return", "rule_amount",
            "invest_now", "held_back", "price", "est_shares", "reserve_flow_usd", "reserve_usd",
            "actual_usd",
        ]
        if c in this_month.columns
    ]  # fmt: skip
    _table(this_month[show_cols].set_index("ticker"))


def _tab_outcomes(run: rn.Run) -> None:
    data = _outcomes_doc()
    df = data.get("df", pd.DataFrame())
    md_text = data.get("md", "")

    if df.empty and not md_text:
        st.info(
            "No outcomes found under data/outcomes.csv or data/outcomes.md. Run `make outcomes` first."
        )
        return

    st.subheader("Outcomes of recorded picks")
    st.caption(
        "Measurements of what happened after each recorded pick in analysis/runs/*/picks.json. "
        "Realised returns, benchmark comparison, and level breaches. Facts and measurements, no grades."
    )

    if not df.empty:
        picks_only = df[df["role"] == "pick"] if "role" in df.columns else df

        n_picks = len(picks_only)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Picks recorded", str(n_picks))
        if "ret" in picks_only.columns and not picks_only["ret"].dropna().empty:
            c2.metric("Median return", f"{picks_only['ret'].median():+.1%}")
        if "excess_vs_ref" in picks_only.columns and not picks_only["excess_vs_ref"].dropna().empty:
            c3.metric("vs SPY (median)", f"{picks_only['excess_vs_ref'].median():+.1%}")
        if (
            "reached_upside_low" in picks_only.columns
            and not picks_only["reached_upside_low"].dropna().empty
        ):
            hit_up = picks_only["reached_upside_low"].astype(bool).mean()
            c4.metric("Reached upside low", f"{hit_up:.0%}")
        if "breaches" in picks_only.columns and not picks_only["breaches"].dropna().empty:
            stopped = picks_only["breaches"].notna().mean()
            c5.metric("Hit stop / breach", f"{stopped:.0%}")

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
                "run_date",
                "role",
                "rank",
                "ticker",
                "base_date",
                "trading_days",
                "entry_prior_tercile",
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
                "reached_upside_low",
                "breaches",
                "ret_at_first_breach",
                "ret_since_first_breach",
            ]
            if c in view.columns
        ]

        st.caption(f"Showing {len(view)} of {len(df)} records.")
        if out_cols:
            styled_view = _shown(view[out_cols])
            color_cols = [
                c
                for c in [
                    "ret",
                    "excess_vs_ref",
                    "excess_vs_bench",
                    "excess_vs_universe",
                    "ret_at_first_breach",
                    "ret_since_first_breach",
                ]
                if c in styled_view.columns
            ]
            st.dataframe(
                styled_view.style.map(_sign_colour, subset=color_cols),
                column_config=_column_config(view[out_cols]),
                width="stretch",
                hide_index=True,
            )

        if "excess_vs_ref" in view.columns:
            chart_data = view.dropna(subset=["excess_vs_ref", "ticker"]).copy()
            if not chart_data.empty:
                st.subheader("Excess return vs SPY (%)")
                chart_data["excess_pct"] = chart_data["excess_vs_ref"] * 100
                chart_labels = (
                    chart_data["ticker"] + " (" + chart_data["run_date"].astype(str) + ")"
                )
                chart_df = pd.Series(chart_data["excess_pct"].values, index=chart_labels)
                st.bar_chart(chart_df, y_label="Excess return vs SPY (%)", height=240)

        cal = oc.calibration(df)
        if not cal.empty and cal["n_forecasts"].sum() > 0:
            st.subheader("Forecast calibration (Brier score)")
            st.caption(
                "Stated probabilities against outcomes (Brier = mean (p - outcome)^2, 0 = perfect forecast, "
                "0.25 = equivalent to guessing 50/50 every time)."
            )
            _table(cal.set_index("forecast"))

    if md_text:
        with st.expander("Outcomes markdown report (data/outcomes.md)", expanded=df.empty):
            st.markdown(md_text)


def main() -> None:
    st.set_page_config(page_title="Portfolio facts", page_icon=":bar_chart:", layout="wide")
    st.title("Portfolio facts")
    run_dates = rn.list_runs()
    if not run_dates:
        st.error("No evidence pack found under analysis/runs/. Run `make brief` first.")
        st.stop()
    run = _sidebar(run_dates)
    tabs = st.tabs(
        [
            "Portfolio",
            "Review",
            "Watch",
            "EDCA",
            "Outcomes",
            "ETF facts",
            "Fundamentals",
            "Macro",
            "History",
        ]
    )
    for tab, render in zip(
        tabs,
        (
            _tab_portfolio,
            _tab_review,
            _tab_watch,
            _tab_edca,
            _tab_outcomes,
            _tab_facts,
            _tab_fundamentals,
            _tab_macro,
            _tab_history,
        ),
        strict=True,
    ):
        with tab:
            render(run)


main()
