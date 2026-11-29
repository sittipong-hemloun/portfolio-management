"""Consensus test: does analyst-consensus growth rank funds' forward returns, point in time?

Question: `business_test` found no ranking power in TRAILING revenue growth. Does the
growth analysts EXPECT (the consensus the review gate reads) do better when it is
measured the way it could have been known on each day?

Data: weekly Sunday snapshots of consensus estimates (DoltHub, from 2021-05-02), joined
to each fund's N-PORT holdings known on the day (`business_test.holdings_on`).

Four signals (`SIGNALS`):
  cons_growth_wt      weighted mean of holdings' consensus next-year sales growth
                      (consensus / year-ago - 1, clipped to `business_test.CLIP`) - PRIMARY, at 3m
  cons_growth_med     weighted median of the same
  eps_up_share        weight share of holdings whose EPS consensus rose over `REVISION_DAYS`
  trailing_growth_wt  reported trailing growth over the same holdings, for comparison

Locked verdict for the primary (`verdict`): "evidence" if mean IC > 0, t >= 2 and both
half-sample ICs > 0; "no evidence" if t < 1 or the halves have opposite signs; otherwise
"inconclusive"; fewer than two periods: "not tested".

Limits the report must state: the history is short (about 4.5 years, few independent
3-month periods, and overlapping windows); holdings are the top `TOP_N` names of a
filing one to five months old; snapshots are weekly and a missing Sunday falls back at
most `MAX_BACK_WEEKS` weeks; consensus is per company, not per share class (matched on
`fund_holdings.root`); EPS revisions across a fiscal-year roll are compared on the same
fiscal year where possible (`nearer_share` says how often not); the coverage of
DoltHub is partial; one universe and one regime; a test of the idea, not of the gate.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

import numpy as np
import pandas as pd

import business_test as bt
from fund_holdings import root
from openfigi import yf_symbol

PIT_START = pd.Timestamp("2021-05-02")
FIRST_DAY = pd.Timestamp("2021-06-30")
LAG_DAYS = 2
STALE_DAYS = 35
REVISION_DAYS = 91
MAX_BACK_WEEKS = 3
SALES_PERIODS = ("Next Year",)
EPS_PERIODS = ("Current Year", "Next Year")
PRIMARY = ("cons_growth_wt", "3m")
SIGNALS = ("cons_growth_wt", "cons_growth_med", "eps_up_share", "trailing_growth_wt")


def pick_snapshot(
    day: pd.Timestamp,
    available: Callable[[pd.Timestamp], bool],
    lag_days: int = LAG_DAYS,
    max_back: int = MAX_BACK_WEEKS,
    start: pd.Timestamp = PIT_START,
) -> pd.Timestamp | None:
    """The latest Sunday snapshot usable on `day` (published `lag_days` before it), falling
    back a week at a time up to `max_back` weeks; None when none is available or all are
    before `start`."""
    cutoff = day - pd.Timedelta(days=lag_days)
    sunday = (cutoff - pd.Timedelta(days=(cutoff.weekday() + 1) % 7)).normalize()
    for back in range(max_back + 1):
        s = sunday - pd.Timedelta(weeks=back)
        if s < start:
            return None
        if available(s):
            return s
    return None


def query_symbols(tickers: Iterable[str]) -> dict[str, str]:
    """Every spelling to ask DoltHub for each ticker -> the holding's `root()`."""
    out: dict[str, str] = {}
    for t in tickers:
        y = yf_symbol(t)
        base = root(y)  # root() alone leaves BRK/B whole; yf_symbol makes it BRK-B first
        for spelling in (y, y.replace("-", "."), base):
            out[spelling] = base
    return out


def growth_table(rows: pd.DataFrame, lag_days: int = LAG_DAYS) -> pd.DataFrame:
    """Consensus next-year sales growth per company and snapshot: `key, end, available, growth`."""
    cols = ["key", "end", "available", "growth"]
    sel = rows[rows["period"].isin(SALES_PERIODS)].sort_values("act_symbol")
    if sel.empty:
        return pd.DataFrame(columns=cols)
    cons = sel["consensus"].astype(float)
    ago = sel["year_ago"].astype(float)
    ok = (ago > 0) & cons.notna() & ago.notna()
    sel, cons, ago = sel[ok], cons[ok], ago[ok]
    out = pd.DataFrame(
        {
            "key": sel["act_symbol"].map(root),
            "end": pd.to_datetime(sel["date"]),
            "growth": cons / ago - 1,
        }
    )
    out["available"] = out["end"] + pd.Timedelta(days=lag_days)
    out = out.drop_duplicates(["key", "end"], keep="first")
    return out[cols].reset_index(drop=True)


_EPS_COLS = ["act_symbol", "period", "period_end_date", "consensus"]


def _clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with a usable consensus, sorted by symbol; empty (with columns) when none."""
    if frame is None or not set(_EPS_COLS) <= set(frame.columns):
        return pd.DataFrame(columns=_EPS_COLS)
    out = frame[_EPS_COLS].copy()
    out["consensus"] = pd.to_numeric(out["consensus"], errors="coerce")
    out = out[np.isfinite(out["consensus"])]
    return out.sort_values("act_symbol", kind="stable")


def eps_up(now: pd.DataFrame, then: pd.DataFrame) -> pd.DataFrame:
    """Did each company's EPS consensus rise between two snapshots? `key, up, nearer`.

    Compares like with like: the same share class (`act_symbol`) and the same fiscal
    year (`period_end_date`). If "Next Year" of `now` is not in `then` (a fiscal roll),
    "Current Year" of `now` is compared instead and `nearer` is True. When several
    classes of one root qualify, the first by symbol wins. Nothing comparable: no row.
    Rows without a consensus are skipped. Equal is not up.
    """
    now, then = _clean(now), _clean(then)
    before = {
        (s, pd.Timestamp(e)): float(c)
        for s, e, c in zip(
            then["act_symbol"], then["period_end_date"], then["consensus"], strict=True
        )
    }
    by_sym: dict[str, dict[str, tuple[pd.Timestamp, float]]] = {}
    for s, p, e, c in zip(
        now["act_symbol"], now["period"], now["period_end_date"], now["consensus"], strict=True
    ):
        by_sym.setdefault(s, {}).setdefault(p, (pd.Timestamp(e), float(c)))
    done: dict[str, dict] = {}
    for sym, periods in by_sym.items():
        key = root(sym)
        if key in done:
            continue
        for period, nearer in (("Next Year", False), ("Current Year", True)):
            if period in periods:
                end, value = periods[period]
                prior = before.get((sym, end))
                if prior is not None:
                    done[key] = {"key": key, "up": bool(value > prior), "nearer": nearer}
                    break
    return pd.DataFrame(
        sorted(done.values(), key=lambda r: r["key"]), columns=["key", "up", "nearer"]
    )


def share_up(
    holdings: list[dict],
    sym_of: Mapping[str, str | None],
    up: Mapping[str, bool],
    min_cov: float,
) -> dict:
    """Weight share of holdings flagged up, over holdings with an answer.

    `cov` is the weight with an answer over the weight of `holdings`; `share` is NaN
    when `cov` < `min_cov` (unknown, not zero).
    """
    total = sum(float(h["weight"]) for h in holdings)
    seen = []
    for h in holdings:
        sym = sym_of.get(h.get("cusip") or "")
        if sym is not None and sym in up:
            seen.append((float(h["weight"]), bool(up[sym])))
    covered = sum(w for w, _ in seen)
    cov = covered / total if total else 0.0
    share = float("nan")
    if seen and covered > 0 and cov >= min_cov:
        share = sum(w for w, u in seen if u) / covered
    return {"share": share, "cov": cov, "n": len(seen)}


def eps_panel(
    histories: Mapping[str, list[dict]],
    sym_of: Mapping[str, str | None],
    revisions: Mapping[pd.Timestamp, pd.DataFrame],
    dates: pd.DatetimeIndex,
    top_n: int = bt.TOP_N,
    min_cov: float = 0.5,
) -> dict[str, pd.DataFrame]:
    """EPS-revision panels (dates x funds): `eps_up_share`, `eps_cov`, `nearer_share`.

    `revisions[day]` is `eps_up(...)` for that month-end; a month-end missing from it,
    or a fund with no holdings known that day, is NaN.
    """
    names = ("eps_up_share", "eps_cov", "nearer_share")
    out = {k: pd.DataFrame(np.nan, index=dates, columns=list(histories)) for k in names}
    for day in dates:
        rev = revisions.get(day)
        if rev is None:
            continue
        up = dict(zip(rev["key"], rev["up"], strict=True))
        near = dict(zip(rev["key"], rev["nearer"], strict=True))
        for fund, history in histories.items():
            held = bt.holdings_on(history, day)
            if not held:
                continue
            held = held[:top_n]
            a = share_up(held, sym_of, up, min_cov)
            b = share_up(held, sym_of, near, 0.0)
            out["eps_up_share"].loc[day, fund] = a["share"]
            out["eps_cov"].loc[day, fund] = a["cov"]
            out["nearer_share"].loc[day, fund] = b["share"]
    return out


def verdict(row: Mapping | None) -> str:
    """The locked rule for the primary signal: evidence / no evidence / inconclusive / not tested."""
    if not row or (row.get("n_periods") or 0) < 2:
        return "not tested"
    mean_ic, t_ic = row.get("mean_ic", np.nan), row.get("t_ic", np.nan)
    h1, h2 = row.get("ic_first_half", np.nan), row.get("ic_second_half", np.nan)
    if not np.isfinite(mean_ic):
        return "not tested"
    if mean_ic > 0 and t_ic >= 2 and h1 > 0 and h2 > 0:
        return "evidence"
    opposite = np.isfinite(h1) and np.isfinite(h2) and h1 * h2 < 0
    if t_ic < 1 or opposite:
        return "no evidence"
    return "inconclusive"
