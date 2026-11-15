"""What happened after each recorded pick: realised returns and level breaches. Measurements.

A REPORT's picks are recorded by the analyst in `analysis/runs/<date>/picks.json`
(schema below). This module measures what prices did afterwards: the return, where
the pick landed among the funds it competed with, what happened after a level broke,
and (when the REPORT stated probabilities) whether they came true. It gives no
grade; reading the table is a job for the conversation, and a dozen overlapping
picks are a small, correlated sample. Rows keep the ledger's order (run date, then
the file's order).

picks.json:
    {
      "run_date": "2026-10-19",            # the pack folder the REPORT lives in
      "base_date": "2026-10-16",           # the close the REPORT quoted prices at
      "source": "REPORT.md",
      "picks": [
        {"ticker": "SMH", "rank": 1,        # the REPORT's own order, recorded as data
         "base_close": 539.79,              # price as quoted in the REPORT
         "upside": [0.10, 0.25],            # the REPORT's range, decimals (optional)
         "horizon_months": [6, 12],         # optional
         "levels": [                        # optional; long picks: breached at or below
           {"label": "stop", "price": 470.55, "basis": "close"},
           {"label": "invalidation", "price": 51.29, "basis": "weekly_close"}],
         "p_beat_ref": 0.55,                # optional, 0-1: return beats the reference fund
                                            #   (SPY) at horizon_months[0]; needs horizon_months
         "p_upside_before_stop": 0.40,      # optional, 0-1: upside[0] is reached before any
                                            #   level breaks, within horizon_months[1];
                                            #   needs upside and levels
         "benchmark": "XLK",                # optional; default = watchlist benchmark
         "note": "..."}],
      "considered": ["SOXX", "DRAM"]        # optional: compared and passed over
    }

Returns use auto-adjusted closes (distributions included); level breaches use raw
closes, because the levels were written as raw prices. A weekly-close level is
checked on each week's last bar; at the data end a week whose last bar is before
Friday is treated as still open and skipped.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import prior  # noqa: E402
import runmeta  # noqa: E402
import signal_test  # noqa: E402
import yfretry  # noqa: E402
from digest import frame_md  # noqa: E402
from etf_universe import RUN_CONFIG, ranking_universe, universe_frame  # noqa: E402

RUNS_DIR = _ROOT / "analysis" / "runs"
PICKS_FILE = "picks.json"
LEVEL_BASES = ("close", "weekly_close")
# calendar days of prices fetched before the earliest base_date (252 bars + a margin)
PRIOR_HISTORY_DAYS = 420
# stated probability -> the outcome column that resolves it
FORECASTS: dict[str, str] = {
    "p_beat_ref": "beat_ref_at_horizon",
    "p_upside_before_stop": "upside_before_stop",
}

OUTCOME_LEGEND: dict[str, str] = {
    "role": "pick = in the REPORT's table; considered = compared and passed over",
    "rank": "the REPORT's own order, as recorded (data, not computed)",
    "base_close": "raw close on base_date in the price data",
    "base_close_recorded": "the price the REPORT quoted; a gap vs base_close means a data or quote mismatch",
    "trading_days": "bars after base_date up to end_date",
    "ret": "total return base_date -> end_date (auto-adjusted closes), decimal",
    "ref_ret": "same window, the reference fund (default SPY), decimal",
    "excess_vs_ref": "ret - ref_ret",
    "bench_ret": "same window, the pick's benchmark (picks.json, else the watchlist tag)",
    "excess_vs_bench": "ret - bench_ret",
    "max_gain": "highest adjusted close after base_date / base - 1, decimal",
    "max_loss": "lowest adjusted close after base_date / base - 1, decimal",
    "reached_upside_low": "max_gain >= the low end of the REPORT's upside range",
    "horizon_elapsed": "end_date is at least horizon_months_min months after base_date",
    "first_breach_date": "first bar a recorded level was breached (raw close <= level)",
    "breaches": "every breached level as label@date",
    "ret_at_first_breach": "return base_date -> the first breach close: what acting on the level "
    "locked in, decimal",
    "ret_since_first_breach": "return first breach close -> end_date: what the fund did after the "
    "level broke (positive = leaving at the level gave that up; negative = it avoided that)",
    "n_universe": "other ranking-universe funds (watchlist minus leveraged rows and hedges) with "
    "prices over the same window",
    "universe_median_ret": "median return of those funds, base_date -> end_date, decimal",
    "excess_vs_universe": "ret - universe_median_ret: selection, with the market's move taken out",
    "universe_pctile": "share of those funds this entry beat over the window "
    "(0 = worst, 0.5 = middle, 1 = best)",
    "ret_at_horizon": "return base_date -> the first bar at or after horizon_months[0], decimal",
    "beat_ref_at_horizon": "ret_at_horizon above the reference fund's over the same window; "
    "blank until that horizon has run",
    "p_beat_ref": "the REPORT's stated probability of beat_ref_at_horizon (data, not computed)",
    "upside_before_stop": "True: upside_low was reached before any level broke; False: a level "
    "broke first, or horizon_months[1] ended with neither; blank: still open",
    "p_upside_before_stop": "the REPORT's stated probability of upside_before_stop",
    "entry_prior_pctile": "the entry's evidence-prior percentile on base_date, from bars up to "
    "that day only (run.yaml prior_signals; 1 = best). Blank: not in the ranking universe, "
    "under a year of history, or too few funds",
    "entry_prior_tercile": "top / middle / bottom third of the ranking universe on base_date",
}


def _number(x: object, what: str) -> float:
    """A JSON number (not a string, bool or NaN), else ValueError naming `what`."""
    if isinstance(x, bool) or not isinstance(x, int | float) or x != x:
        raise ValueError(f"{what}: expected a number, got {x!r}")
    return float(x)


def _low_high(value: object, what: str) -> list:
    """An optional [low, high] pair of numbers with low <= high; [None, None] if absent."""
    if not value:
        return [None, None]
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{what}: expected [low, high], got {value!r}")
    low, high = (_number(x, what) for x in value)
    if low > high:
        raise ValueError(f"{what}: low {low} is above high {high}")
    return list(value)


def _probability(value: object, what: str) -> float | None:
    if value is None:
        return None
    p = _number(value, what)
    if not 0 <= p <= 1:
        raise ValueError(f"{what}: a probability is within [0, 1], got {p}")
    return p


def _entry(doc: dict, item: dict | str, role: str) -> dict:
    item = {"ticker": item} if isinstance(item, str) else dict(item)
    ticker = str(item.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError(f"{doc['run_date']}: a {role} has no ticker")
    where = f"{doc['run_date']} {ticker}"
    rank = item.get("rank")
    if rank is not None and (isinstance(rank, bool) or not isinstance(rank, int)):
        raise ValueError(f"{where}: rank must be an integer, got {rank!r}")
    base_close = item.get("base_close")
    if base_close is not None and _number(base_close, f"{where} base_close") <= 0:
        raise ValueError(f"{where}: base_close must be positive, got {base_close!r}")
    upside = _low_high(item.get("upside"), f"{where} upside")
    horizon = _low_high(item.get("horizon_months"), f"{where} horizon_months")
    levels = []
    for lv in item.get("levels") or []:
        if "label" not in lv:
            raise ValueError(f"{where}: a level has no label: {lv!r}")
        basis = lv.get("basis", "close")
        if basis not in LEVEL_BASES:
            raise ValueError(f"{where}: level basis {basis!r}")
        price = _number(lv.get("price"), f"{where} level {lv['label']!r} price")
        if price <= 0:
            raise ValueError(f"{where}: level {lv['label']!r} price must be positive")
        levels.append({"label": str(lv["label"]), "price": price, "basis": basis})
    p_ref = _probability(item.get("p_beat_ref"), f"{where} p_beat_ref")
    p_up = _probability(item.get("p_upside_before_stop"), f"{where} p_upside_before_stop")
    if p_ref is not None and horizon[0] is None:
        raise ValueError(f"{where}: p_beat_ref needs horizon_months to be judged at")
    if p_up is not None and (upside[0] is None or not levels):
        raise ValueError(f"{where}: p_upside_before_stop needs both upside and levels")
    return {
        "run_date": doc["run_date"],
        "base_date": doc["base_date"],
        "role": role,
        "rank": rank,
        "ticker": ticker,
        "base_close_recorded": base_close,
        "upside_low": upside[0],
        "upside_high": upside[1],
        "horizon_months_min": horizon[0],
        "horizon_months_max": horizon[1],
        "p_beat_ref": p_ref,
        "p_upside_before_stop": p_up,
        "benchmark": item.get("benchmark"),
        "levels": levels,
    }


def load_ledger(runs_dir: Path | str | None = None) -> list[dict]:
    """Every picks.json under `runs_dir`, flattened to one entry per ticker, by run date.

    Raises ValueError on a malformed file: bad JSON or date, a run_date that is not
    the folder it sits in, base_date after run_date, no picks, a ticker listed twice,
    or a field of the wrong type (see the schema in the module docstring).
    `python src/outcomes.py --check` runs only this validation, offline.
    """
    root = Path(runs_dir or RUNS_DIR)
    entries: list[dict] = []
    for path in sorted(root.glob(f"*/{PICKS_FILE}")):
        try:
            doc = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}: invalid JSON: {exc}") from exc
        for key in ("run_date", "base_date"):
            doc[key] = ta.iso_date(str(doc.get(key, "")))
        # adhoc folders are named <date>_<tickers>, dated ones <date>
        if not path.parent.name.startswith(doc["run_date"]):
            raise ValueError(f"{path}: run_date {doc['run_date']} is not the folder it sits in")
        if doc["base_date"] > doc["run_date"]:
            raise ValueError(f"{path}: base_date {doc['base_date']} is after run_date")
        if not doc.get("picks"):
            raise ValueError(f"{path}: no picks")
        found = [_entry(doc, p, "pick") for p in doc["picks"]]
        found += [_entry(doc, c, "considered") for c in doc.get("considered") or []]
        tickers = [e["ticker"] for e in found]
        twice = sorted({t for t in tickers if tickers.count(t) > 1})
        if twice:
            raise ValueError(f"{path}: listed more than once: {twice}")
        entries += found
    return entries


def _first_breach(raw: pd.Series, level: dict) -> pd.Timestamp | None:
    s = raw.dropna()
    if level["basis"] == "weekly_close" and not s.empty:
        s = s.groupby(s.index.to_period("W-FRI")).tail(1)
        if s.index[-1].weekday() < 4:  # week still open at the data end
            s = s.iloc[:-1]
    hit = s[s <= level["price"]]
    return hit.index[0] if not hit.empty else None


def _months_after(base_date: str, months: object) -> pd.Timestamp | None:
    return pd.Timestamp(base_date) + pd.DateOffset(months=int(months)) if months else None  # type: ignore[arg-type]


def _at_horizon(adj: pd.Series, ref: pd.Series | None, b: pd.Timestamp, due: pd.Timestamp) -> dict:
    """Return to the first bar at or after `due`, and whether it beat the reference by then."""
    reached = adj[adj.index >= due]
    if reached.empty:
        return {"ret_at_horizon": None, "beat_ref_at_horizon": None}
    ret = float(reached.iloc[0] / adj.loc[b] - 1)
    beat = None
    if ref is not None and pd.notna(ref.get(b)):
        ref_reached = ref.dropna()[ref.dropna().index >= due]
        if not ref_reached.empty:
            beat = bool(ret > float(ref_reached.iloc[0] / ref.loc[b] - 1))
    return {"ret_at_horizon": ret, "beat_ref_at_horizon": beat}


def _upside_before_stop(
    gain: pd.Series,
    upside_low: float,
    first_breach: pd.Timestamp | None,
    end: pd.Timestamp | None,
) -> bool | None:
    """Did the gain reach `upside_low` before a level broke? Events after `end` do not count."""
    reached = gain[gain >= upside_low]
    first_up = reached.index[0] if len(reached) else None
    if end is not None:
        first_up = first_up if first_up is not None and first_up <= end else None
        first_breach = first_breach if first_breach is not None and first_breach <= end else None
    if first_up is not None and (first_breach is None or first_up < first_breach):
        return True
    if first_breach is not None:
        return False
    if end is not None and len(gain) and gain.index[-1] >= end:
        return False
    return None


def _window_returns(adj_close: pd.DataFrame, tickers: Sequence[str], base: pd.Timestamp):
    """Return of each fund from its last bar on or before `base` to its last bar."""
    cols = [t for t in dict.fromkeys(tickers) if t in adj_close]
    held = adj_close[cols].ffill()
    start = held.loc[held.index <= base]
    if start.empty:
        return pd.Series(dtype=float)
    return (held.iloc[-1] / start.iloc[-1] - 1).dropna()


def _prior_on(
    adj_close: pd.DataFrame,
    universe: Sequence[str],
    base: pd.Timestamp,
    signs: Mapping[str, int],
    min_funds: int,
) -> pd.DataFrame:
    """The evidence prior as it stood on `base`: every signal from bars up to that day."""
    last = {}
    for t in dict.fromkeys(universe):
        c = ta.as_of(adj_close[t].dropna(), base) if t in adj_close else pd.Series(dtype=float)
        if len(c):
            last[t] = signal_test.fund_signals(c).iloc[-1]
    if not last:
        return pd.DataFrame()
    facts = pd.DataFrame(last).T
    return prior.prior_table(facts, signs, universe=universe, min_funds=min_funds)


def pick_outcomes(
    entries: list[dict],
    close: pd.DataFrame,
    adj_close: pd.DataFrame,
    *,
    ref: str = "SPY",
    benchmarks: Mapping[str, str] | None = None,
    universe: Sequence[str] | None = None,
    prior_signs: Mapping[str, int] | None = None,
    prior_min_funds: int = prior.DEFAULT_MIN_FUNDS,
) -> pd.DataFrame:
    """One row per ledger entry: what prices did from its base_date to the data end.

    `close` / `adj_close` are wide daily frames (raw and auto-adjusted) whose last
    row is the end date; truncate them first for a point-in-time view. A ticker
    missing from the prices gets an `error` and no figures. With `universe` (the
    funds a pick competed with), each entry is also placed among the OTHER universe
    funds over its own window: that separates picking the wrong fund from the whole
    group falling. With `prior_signs` as well, each entry gets the evidence prior it
    had on its base date (needs about a year of bars before that date).
    """
    benchmarks = benchmarks or {}
    rows = []
    window_rets: dict[pd.Timestamp, pd.Series] = {}
    priors: dict[pd.Timestamp, pd.DataFrame] = {}
    for e in entries:
        row = {k: e[k] for k in ("run_date", "role", "rank", "ticker", "base_date")}
        t = e["ticker"]
        bench = e["benchmark"] or benchmarks.get(t)
        row["benchmark"] = bench
        if t not in adj_close or adj_close[t].dropna().empty:
            rows.append({**row, "error": "no_price_data"})
            continue
        adj = adj_close[t].dropna()
        if pd.Timestamp(e["base_date"]) > adj.index[-1]:
            rows.append({**row, "error": "base_date_after_end"})
            continue
        base_ts = adj.index[adj.index <= pd.Timestamp(e["base_date"])]
        if base_ts.empty:
            rows.append({**row, "error": "no_bar_on_or_before_base_date"})
            continue
        b = base_ts[-1]
        after = adj[adj.index > b]
        row["base_close"] = float(close[t].loc[b]) if t in close else None
        row["base_close_recorded"] = e["base_close_recorded"]
        row["end_date"] = adj.index[-1].strftime("%Y-%m-%d")
        row["trading_days"] = len(after)
        row["ret"] = float(adj.iloc[-1] / adj.loc[b] - 1)
        for key, other in (("ref", ref), ("bench", bench)):
            if other and other in adj_close and pd.notna(adj_close[other].get(b)):
                o = adj_close[other].dropna()
                row[f"{key}_ret"] = float(o.iloc[-1] / o.loc[b] - 1)
                row[f"excess_vs_{key}"] = row["ret"] - row[f"{key}_ret"]
        row["max_gain"] = float(after.max() / adj.loc[b] - 1) if len(after) else None
        row["max_loss"] = float(after.min() / adj.loc[b] - 1) if len(after) else None
        row["upside_low"] = e["upside_low"]
        row["upside_high"] = e["upside_high"]
        if e["upside_low"] is not None and row["max_gain"] is not None:
            row["reached_upside_low"] = bool(row["max_gain"] >= e["upside_low"])
        row["horizon_months_min"] = e["horizon_months_min"]
        due = _months_after(e["base_date"], e["horizon_months_min"])
        if due is not None:
            row["horizon_elapsed"] = bool(adj.index[-1] >= due)
            row.update(_at_horizon(adj, adj_close.get(ref), b, due))
        row["p_beat_ref"] = e.get("p_beat_ref")
        row["p_upside_before_stop"] = e.get("p_upside_before_stop")
        raw_after = close[t][close[t].index > b] if t in close else pd.Series(dtype=float)
        hits = []
        for lv in e["levels"]:
            when = _first_breach(raw_after, lv)
            if when is not None:
                hits.append((when, lv["label"]))
        hits.sort()
        row["first_breach_date"] = hits[0][0].strftime("%Y-%m-%d") if hits else None
        row["first_breach_label"] = hits[0][1] if hits else None
        row["breaches"] = "; ".join(f"{lab}@{d:%Y-%m-%d}" for d, lab in hits) or None
        row["upside_before_stop"] = None
        if e["upside_low"] is not None and e["levels"]:
            row["upside_before_stop"] = _upside_before_stop(
                after / adj.loc[b] - 1,
                e["upside_low"],
                hits[0][0] if hits else None,
                _months_after(e["base_date"], e.get("horizon_months_max")),
            )
        at_breach = adj.get(hits[0][0]) if hits else None
        row["ret_at_first_breach"] = row["ret_since_first_breach"] = None
        if at_breach is not None and pd.notna(at_breach):
            row["ret_at_first_breach"] = float(at_breach / adj.loc[b] - 1)
            row["ret_since_first_breach"] = float(adj.iloc[-1] / at_breach - 1)
        if universe is not None:
            if b not in window_rets:
                window_rets[b] = _window_returns(adj_close, universe, b)
            others = window_rets[b].drop(t, errors="ignore")
            row["n_universe"] = len(others)
            if len(others):
                row["universe_median_ret"] = float(others.median())
                row["excess_vs_universe"] = row["ret"] - row["universe_median_ret"]
                row["universe_pctile"] = float((others < row["ret"]).mean())
            if prior_signs:
                if b not in priors:
                    priors[b] = _prior_on(adj_close, universe, b, prior_signs, prior_min_funds)
                if t in priors[b].index:
                    row["entry_prior_pctile"] = priors[b].loc[t, "prior_pctile"]
                    row["entry_prior_tercile"] = priors[b].loc[t, "prior_tercile"]
        rows.append(row)
    out = pd.DataFrame(rows)
    if "rank" in out:
        out["rank"] = out["rank"].astype("Int64")
    for col in FORECASTS.values():  # True / False / None, never NaN or 1.0
        if col in out:
            out[col] = out[col].astype(object).where(out[col].notna(), None)
    return out


CALIBRATION_COLS = [
    "forecast", "n_forecasts", "n_resolved", "mean_p", "hit_share", "brier", "brier_at_half",
]  # fmt: skip


def calibration(df: pd.DataFrame) -> pd.DataFrame:
    """Stated probabilities of the picks against what happened. One row per forecast kind.

    n_forecasts    picks that stated this probability
    n_resolved     of those, the ones whose outcome is known
    mean_p         mean stated probability of the resolved ones
    hit_share      share of the resolved ones that came true
    brier          mean (p - outcome)^2 over the resolved ones: 0 = perfect
    brier_at_half  0.25: what always saying 50% scores. A brier above it is worse
                   than stating nothing.
    A forecast kind nobody stated has no row.
    """
    picks = df[df["role"] == "pick"] if "role" in df else df
    rows = []
    for p_col, o_col in FORECASTS.items():
        if p_col not in picks or o_col not in picks:
            continue
        made = picks[picks[p_col].notna()]
        if made.empty:
            continue
        done = made[made[o_col].notna()]
        p = done[p_col].astype(float)
        hit = done[o_col].astype(bool).astype(float)
        rows.append(
            {
                "forecast": p_col,
                "n_forecasts": len(made),
                "n_resolved": len(done),
                "mean_p": float(p.mean()) if len(done) else float("nan"),
                "hit_share": float(hit.mean()) if len(done) else float("nan"),
                "brier": float(((p - hit) ** 2).mean()) if len(done) else float("nan"),
                "brier_at_half": 0.25,
            }
        )
    return pd.DataFrame(rows, columns=CALIBRATION_COLS)


def _download(tickers: list[str], start: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw and adjusted daily closes from `start` (wide). Network."""
    import yfinance as yf

    raw = yfretry.call(
        lambda: yf.download(tickers, start=start, interval="1d", auto_adjust=False, progress=False)
    )
    close, adj = raw["Close"], raw["Adj Close"]
    if isinstance(close, pd.Series):
        close, adj = close.to_frame(tickers[0]), adj.to_frame(tickers[0])
    return close.dropna(how="all"), adj.dropna(how="all")


FORECAST_COLS = (*FORECASTS, *FORECASTS.values())  # shown only once a REPORT states one


def outcomes_md(df: pd.DataFrame) -> str:
    cols = [
        c
        for c in (
            "run_date", "role", "rank", "ticker", "base_date", "end_date", "trading_days",
            "entry_prior_tercile", "ret", "ref_ret", "excess_vs_ref", "bench_ret", "excess_vs_bench",
            "universe_median_ret", "excess_vs_universe", "universe_pctile", "max_gain",
            "max_loss", "upside_low", "reached_upside_low", "horizon_elapsed", "breaches",
            "ret_at_first_breach", "ret_since_first_breach", "p_beat_ref",
            "beat_ref_at_horizon", "p_upside_before_stop", "upside_before_stop",
        )
        if c in df.columns
    ]  # fmt: skip
    cols = [c for c in cols if c not in FORECAST_COLS or df[c].notna().any()]
    legend = "\n".join(f"- `{k}` — {v}" for k, v in OUTCOME_LEGEND.items())
    cal = calibration(df)
    cal_md = ""
    if not cal.empty:
        cal_md = (
            "## Calibration\n\nStated probabilities of the picks against what happened "
            "(`brier` = mean (p - outcome)^2, 0 = perfect; always saying 50% scores 0.25). "
            "Picks made weeks apart in the same market are not independent: a handful of "
            "resolved forecasts says little.\n\n" + frame_md(cal.set_index("forecast")) + "\n\n"
        )
    return (
        "# Outcomes of recorded picks\n\nDecimals: 0.12 = +12%. Measurements, no grade. "
        "A dozen overlapping picks over a few weeks are a small, correlated sample: read a "
        "pattern as a question, not a verdict.\n\n"
        + frame_md(df[cols].set_index("run_date"))
        + "\n\n"
        + cal_md
        + "**Legend**\n"
        + legend
        + "\n"
    )


def write(df: pd.DataFrame, stem: str | Path | None = None, meta: dict | None = None) -> dict:
    stem = Path(stem or _ROOT / "data" / "outcomes")
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = {"csv": stem.with_suffix(".csv"), "md": stem.with_suffix(".md")}
    df.to_csv(paths["csv"], index=False)
    paths["md"].write_text(outcomes_md(df))
    paths["meta"] = runmeta.write_sidecar(paths["csv"], meta or runmeta.run_meta())
    return paths


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Realised outcomes of recorded picks (facts).")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD end of the window")
    p.add_argument("--ref", default="SPY", help="reference fund for excess returns")
    p.add_argument("--runs-dir", default=None, help="folder holding <date>/picks.json")
    p.add_argument("--stem", default=None, help="output path stem (default data/outcomes)")
    p.add_argument(
        "--check", action="store_true", help="only validate every picks.json (offline), then exit"
    )
    args = p.parse_args()

    try:
        ledger = load_ledger(args.runs_dir)
    except ValueError as exc:
        sys.exit(f"invalid ledger: {exc}")
    if not ledger:
        sys.exit(f"no {PICKS_FILE} under {args.runs_dir or RUNS_DIR}")
    if args.check:
        files = len({e["run_date"] for e in ledger})
        print(f"ok: {len(ledger)} entries in {files} {PICKS_FILE} files")
        sys.exit(0)
    meta_wl = universe_frame()
    bench = meta_wl["benchmark"].to_dict()
    universe = ranking_universe()
    tickers = sorted(
        {e["ticker"] for e in ledger}
        | {args.ref}
        | set(universe)
        | {e["benchmark"] or bench.get(e["ticker"]) for e in ledger} - {None}
    )
    start = min(e["base_date"] for e in ledger)
    # the entry prior needs a year of bars (the 12-1 window, the SMA200) before the base date
    close, adj = _download(
        tickers, (pd.Timestamp(start) - pd.Timedelta(days=PRIOR_HISTORY_DAYS)).date().isoformat()
    )
    close, adj = ta.as_of(close, args.as_of), ta.as_of(adj, args.as_of)
    if args.as_of is None:  # during US hours today's bar is a live price, not a close
        from datetime import datetime

        now = datetime.now(ta.NY_TZ)
        close, adj = ta.drop_unfinished_bar(close, now)[0], ta.drop_unfinished_bar(adj, now)[0]
    out = pick_outcomes(
        ledger,
        close,
        adj,
        ref=args.ref,
        benchmarks=bench,
        universe=universe,
        prior_signs=prior.configured_signals(RUN_CONFIG),
        prior_min_funds=int(RUN_CONFIG.get("prior_min_funds", prior.DEFAULT_MIN_FUNDS)),
    )
    paths = write(out, args.stem, runmeta.run_meta(as_of=args.as_of, ref=args.ref, n=len(out)))
    pd.set_option("display.width", 240)
    print(out.drop(columns=["breaches"], errors="ignore").to_string(index=False))
    for k, v in paths.items():
        print(f"  {k:5} -> {v}")
