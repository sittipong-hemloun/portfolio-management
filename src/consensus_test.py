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

Limits the report must state: the history is short (about 5.5 years, few independent
3-month periods, and overlapping windows); holdings are the top `TOP_N` names of a
filing one to five months old; snapshots are weekly and a missing Sunday falls back at
most `MAX_BACK_WEEKS` weeks; consensus is per company, not per share class (matched on
`fund_holdings.root`); EPS revisions across a fiscal-year roll are compared on the same
fiscal year where possible (`nearer_share` says how often not); the coverage of
DoltHub is partial; one universe and one regime; a test of the idea, not of the gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

import business_test as bt
from digest import frame_md
from fund_holdings import root
from openfigi import yf_symbol

_ROOT = Path(__file__).resolve().parent.parent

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


def matched(a: pd.DataFrame, b: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both frames masked to the cells where both have a figure (same index and columns)."""
    b = b.reindex(index=a.index, columns=a.columns)
    both = a.notna() & b.notna()
    return a.where(both), b.where(both)


_RULE = (
    "Locked rule (primary: cons_growth_wt at 3m): evidence = mean_ic > 0, t_ic >= 2 and both "
    "half-sample ICs > 0; no evidence = t_ic < 1 or the halves have opposite signs; "
    "otherwise inconclusive; fewer than two periods = not tested."
)


def _row(summary: pd.DataFrame, signal: str, horizon: str) -> dict | None:
    if summary is None or not len(summary):
        return None
    hit = summary[(summary["signal"] == signal) & (summary["horizon"] == horizon)]
    return hit.iloc[0].to_dict() if len(hit) else None


def _table(frame: pd.DataFrame, key: str, empty: str) -> list[str]:
    if frame is None or not len(frame):
        return [empty, ""]
    return [frame_md(frame.set_index(key), digits=3), ""]


def _verdict_lines(res: dict, info: Mapping) -> list[str]:
    row = _row(res["summary"], *PRIMARY)
    lines = ["## Verdict", "", f"**{verdict(row)}** for `{PRIMARY[0]}` at {PRIMARY[1]}."]
    if info.get("probe_failed") or info.get("failed_symbols"):
        lines += ["", "Partial data \u2014 re-run before quoting."]
    if row:
        nums = [
            f"{k} {row[k]:.3f}" if np.isfinite(row.get(k, np.nan)) else f"{k} n/a"
            for k in ("mean_ic", "t_ic", "ic_first_half", "ic_second_half")
        ]
        lines += ["", "Numbers used: " + ", ".join(nums) + f" ({row.get('n_periods', 0)} periods)."]
    return lines + ["", _RULE, ""]


def _coverage_lines(info: Mapping) -> list[str]:
    def pct(key: str) -> str:
        v = info.get(key)
        return "n/a" if v is None or not np.isfinite(v) else f"{v:.0%}"

    def dates(key: str) -> str:
        v = info.get(key) or []
        return ", ".join(f"{d:%Y-%m-%d}" for d in v) if v else "none"

    failed = info.get("failed_symbols") or {}
    failed_txt = (
        "; ".join(f"{d:%Y-%m-%d}: {len(s)}" for d, s in sorted(failed.items()))
        if failed
        else "none"
    )
    return [
        "## Coverage",
        "",
        f"- holdings with a consensus growth figure: {pct('with_figure')}",
        f"- median weight covered where a fund is scored: {pct('cov_median')}",
        f"- median, over scored fund-days, of the weight share of EPS answers that used the nearer fiscal year: {pct('nearer_median')}",
        f"- snapshots used: {info.get('snapshots_used', 0)}",
        f"- month-ends with no snapshot of their own (may carry an older one within {STALE_DAYS} days): {dates('no_snapshot')}",
        f"- month-ends with no EPS comparison (no snapshot a quarter earlier): {dates('no_eps')}",
        f"- snapshot checks that failed after retries (counted as missing): {dates('probe_failed')}",
        f"- symbols that failed, by snapshot date (count): {failed_txt}",
        "",
    ]


_LIMITS = [
    "## What this does not show",
    "",
    "- The history starts 2021-05 (about 5.5 years): few independent 3-month periods, "
    "overlapping windows, one universe and one regime.",
    "- 12 months cannot be tested: a 12-month forward return leaves too few independent "
    "periods, so only 1, 3 and 6 months are read.",
    '- "inconclusive" is not "does not work": with this few periods a real but modest '
    "effect would often land there.",
    "- Holdings are the top 25 names of a filing one to five months old; consensus is per "
    "company (matched on `fund_holdings.root`), not per share class.",
    "- A close cousin of the gate's input, not the gate: another consensus source (DoltHub), "
    "a plain weighted mean, N-PORT top 25 instead of the pack's look-through.",
    "- Snapshots are weekly Sundays; a missing one falls back up to "
    f"{MAX_BACK_WEEKS} weeks; DoltHub coverage of companies is partial.",
    "- EPS revisions across a fiscal-year roll compare the nearer year (`nearer_share`).",
    "- Survivorship: the funds are today's universe; funds closed or merged are absent.",
    "- Symbol renames: DoltHub keys a company by the symbol of the time, OpenFIGI gives "
    "today's, so a renamed company loses its earlier history.",
    "- Foreign or non-US-ticker holdings drop out of the look-through; a fund is scored "
    "only when enough of its weight has a figure.",
    "- The DoltHub upstream is undisclosed (CC BY-SA; source and analyst set not "
    "disclosed); quality was not audited beyond an 8-company spot check.",
    "- Values are read from today's DoltHub master; the point-in-time claim rests on each "
    "weekly snapshot being committed about a day after its date and not edited later "
    "(checked for commit timing, not for later edits).",
    "- Several signals and horizons were tried: a result, not a law.",
]


def consensus_test_md(res: dict, matched_res: dict, info: Mapping) -> str:
    """The report. `info`: funds, first, last, with_figure, cov_median, nearer_median,
    snapshots_used, no_snapshot, probe_failed, failed_symbols (all optional)."""
    lines = [
        "# Consensus test: analysts' expected growth of the holdings against the fund's next return",
        "",
        f"{info.get('funds')} funds, {info.get('first')} to {info.get('last')}. Each fund is "
        "described on each day by its latest SEC N-PORT already filed, each holding by the "
        "latest weekly consensus snapshot already published (DoltHub). Decimals: 0.12 = 12%.",
        "",
        "- `cons_growth_wt` / `cons_growth_med` - weighted mean / median of consensus "
        "next-year sales over the year before, minus 1; `eps_up_share` - weight share of "
        f"holdings whose EPS consensus rose over {REVISION_DAYS} days; `trailing_growth_wt` "
        "- reported growth, for comparison",
        "- `mean_ic` - average rank correlation of signal and forward return across funds; "
        "`t_ic` above about 2 is unlikely to be chance; the two halves should agree",
        "",
    ]
    lines += _verdict_lines(res, info)
    lines += [
        "## 1. Does it rank funds?",
        "",
        f"Only the primary row (`{PRIMARY[0]}`, {PRIMARY[1]}) is judged by the locked rule; "
        "the other rows are several tests at once - exploratory.",
        "",
    ]
    lines += _table(res["summary"], "signal", "No day had enough funds with a figure.")
    lines += [
        "## 1b. Matched fund-days",
        "",
        "Only fund-days where both `cons_growth_wt` and `trailing_growth_wt` exist: the one "
        "table that says which ranked better on the same cells.",
        "",
    ]
    lines += _table(matched_res["summary"], "signal", "No fund-day had both signals.")
    lines += [
        "## 2. As a gate",
        "",
        "`mean_diff` = mean forward return of funds above the threshold minus the rest "
        "(`cons_growth_wt`).",
        "",
    ]
    lines += _table(res["gate"], "rule", "No day had enough funds on both sides of a threshold.")
    return "\n".join(lines + _coverage_lines(info) + _LIMITS) + "\n"


# ---- CLI steps (network) -------------------------------------------------------------


def _load_holdings(tickers: list[str] | None) -> tuple[dict[str, list[dict]], list[str]]:
    """(histories of funds that have one, CUSIPs of the top holdings of recent filings)."""
    import edgar
    from etf_universe import ranking_universe

    ticks = tickers or ranking_universe()
    histories = {t: edgar.holdings_history(t) for t in ticks}
    used = {t: h for t, h in histories.items() if h}
    if not used:
        sys.exit("no filing history: set SEC_EDGAR_CONTACT in .env (see .env.example)")
    since = PIT_START - pd.Timedelta(days=bt.HOLDINGS_STALE_DAYS)
    cusips = sorted(
        {
            x["cusip"]
            for h in used.values()
            for f in h
            if pd.Timestamp(f["filed"]) >= since
            for x in f["holdings"][: bt.TOP_N]
            if x["cusip"]
        }
    )
    return used, cusips


class _Prober:
    """`dolthub.has_snapshot` with pacing; a probe that fails after its retries counts as
    missing (recorded in `failed`, nothing cached, so a re-run asks again)."""

    def __init__(self, pause: float) -> None:
        self.pause = pause
        self.failed: list[pd.Timestamp] = []
        self.first_error: str | None = None
        self.memo: dict[pd.Timestamp, bool] = {}

    @staticmethod
    def _cached(day: pd.Timestamp) -> bool:
        import dolthub

        try:
            known = json.loads((dolthub.CACHE_DIR / "has_snapshot.json").read_text())
        except (OSError, ValueError):
            return False
        return day.strftime("%Y-%m-%d") in known

    def __call__(self, day: pd.Timestamp) -> bool:
        import dolthub

        if day in self.memo:
            return self.memo[day]
        if self.pause and not self._cached(day):
            time.sleep(self.pause)
        try:
            ok = dolthub.has_snapshot(day, pause=self.pause)
        except dolthub.DoltError as exc:
            self.failed.append(day)
            self.first_error = self.first_error or str(exc)
            ok = False
        self.memo[day] = ok
        return ok


def _plan_snapshots(
    dates: pd.DatetimeIndex, available: Callable[[pd.Timestamp], bool]
) -> dict[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp | None]]:
    """month-end -> (snapshot now, snapshot a quarter earlier or None).

    A month with a "now" snapshot is kept for the growth signals; a missing "then" only
    leaves its EPS revision unknown. A month with no "now" is left out."""
    plan = {}
    for day in dates:
        now = pick_snapshot(day, available)
        if now is None:
            continue
        plan[day] = (now, pick_snapshot(day - pd.Timedelta(days=REVISION_DAYS), available))
    return plan


def _require_snapshots(plan: Mapping, prober: _Prober) -> None:
    """Exit when no snapshot could be used, quoting the first probe error."""
    if plan:
        return
    why = prober.first_error or "none of the probed Sundays holds a snapshot"
    sys.exit(f"no DoltHub snapshot could be read (first error: {why})")


def _require_data(sales_rows: pd.DataFrame, failed: Mapping) -> None:
    """Exit when the snapshots gave no consensus rows at all (every fetch failed)."""
    if len(sales_rows):
        return
    first = f"{min(failed):%Y-%m-%d}" if failed else "none recorded"
    sys.exit(
        f"no consensus rows loaded: {len(failed)} snapshot date(s) had failed symbols "
        f"(first: {first}); re-run to retry"
    )


def _held_spellings(
    histories: Mapping[str, list[dict]],
    sym_of: Mapping[str, str | None],
    spelling_root: Mapping[str, str],
    day: pd.Timestamp,
) -> list[str]:
    """The query spellings of every holding (top `TOP_N`) held by any fund on `day`."""
    roots = {
        sym_of[x["cusip"]]
        for h in histories.values()
        for x in (bt.holdings_on(h, day) or [])[: bt.TOP_N]
        if sym_of.get(x["cusip"])
    }
    return [sp for sp, r in spelling_root.items() if r in roots]


def _fetch_snapshots(
    histories: Mapping[str, list[dict]],
    sym_of: Mapping[str, str | None],
    spelling_root: Mapping[str, str],
    plan: Mapping[pd.Timestamp, tuple[pd.Timestamp, pd.Timestamp | None]],
    pause: float,
) -> tuple[pd.DataFrame, dict[pd.Timestamp, pd.DataFrame], dict[pd.Timestamp, list[str]]]:
    """(all sales rows, EPS revisions per month-end, failed symbols per snapshot date)."""
    import dolthub

    sales: list[pd.DataFrame] = []
    revisions: dict[pd.Timestamp, pd.DataFrame] = {}
    failed: dict[pd.Timestamp, list[str]] = {}
    for day, (now, then) in plan.items():
        want = _held_spellings(histories, sym_of, spelling_root, day)
        then_s = f"{then:%Y-%m-%d}" if then is not None else "none"
        print(f"snapshot {now:%Y-%m-%d} / {then_s} for {day:%Y-%m-%d}", file=sys.stderr)
        kw = {"pause": pause}
        s_rows, bad = dolthub.fetch_snapshot("sales_estimate", now, want, SALES_PERIODS, **kw)
        sales.append(s_rows)
        if then is not None:
            e_now, bad2 = dolthub.fetch_snapshot("eps_estimate", now, want, EPS_PERIODS, **kw)
            e_then, bad3 = dolthub.fetch_snapshot("eps_estimate", then, want, EPS_PERIODS, **kw)
            revisions[day] = eps_up(e_now, e_then)
            if bad3:
                failed.setdefault(then, []).extend(bad3)
            bad = bad + bad2
        if bad:
            failed.setdefault(now, []).extend(bad)
    frames = [f for f in sales if len(f)]
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return rows, revisions, {d: sorted(set(v)) for d, v in failed.items()}


def _panels(
    histories: Mapping[str, list[dict]],
    sym_of: Mapping[str, str | None],
    cik_of: Mapping[str, int | None],
    trailing: pd.DataFrame,
    sales_rows: pd.DataFrame,
    revisions: Mapping[pd.Timestamp, pd.DataFrame],
    dates: pd.DatetimeIndex,
    min_cov: float,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(signal panels plus `cov` and `nearer_share`, the consensus growth table)."""
    empty = pd.DataFrame(columns=["act_symbol", "period", "date", "consensus", "year_ago"])
    table = growth_table(sales_rows if len(sales_rows) else empty)
    cons = bt.metric_panel(
        histories, sym_of, table, dates, min_cov=min_cov, stale_days=STALE_DAYS, key="key"
    )
    eps = eps_panel(histories, sym_of, revisions, dates, min_cov=min_cov)
    trail = bt.metric_panel(histories, cik_of, trailing, dates, min_cov=min_cov)
    panel = {
        "cons_growth_wt": cons["growth_wt"],
        "cons_growth_med": cons["growth_med"],
        "eps_up_share": eps["eps_up_share"],
        "trailing_growth_wt": trail["growth_wt"],
        "cov": cons["cov"],
        "nearer_share": eps["nearer_share"],
    }
    return panel, table


def _closes(funds: list[str], dates: pd.DatetimeIndex, as_of: str | None) -> pd.DataFrame:
    import collect

    px = collect._download(sorted(funds), "max")
    done = collect.completed_closes(px, as_of)
    return pd.DataFrame({t: done[t] for t in funds if t in done}).sort_index().loc[dates[0] :]


def _median_where(frame: pd.DataFrame, scored: pd.DataFrame) -> float | None:
    vals = frame.where(scored.notna()).stack()
    return float(vals.median()) if len(vals) else None


def _info(
    histories: Mapping, closes: pd.DataFrame, dates: pd.DatetimeIndex, panel: dict, **extra
) -> dict:
    return {
        "funds": len(histories),
        "first": f"{dates[0]:%Y-%m-%d}",
        "last": f"{closes.index[-1]:%Y-%m-%d}",
        "cov_median": _median_where(panel["cov"], panel["cons_growth_wt"]),
        "nearer_median": _median_where(panel["nearer_share"], panel["eps_up_share"]),
        **extra,
    }


def _write(stem: Path, res: dict, matched_res: dict, panel: dict, md: str, meta: dict) -> None:
    import runmeta

    stem.parent.mkdir(parents=True, exist_ok=True)

    def side(suffix: str) -> Path:
        return stem.with_name(stem.name + suffix)

    res["summary"].to_csv(stem.with_suffix(".csv"), index=False)
    res["gate"].to_csv(side("_gate.csv"), index=False)
    matched_res["summary"].to_csv(side("_matched.csv"), index=False)
    res["periods"].to_csv(side("_periods.csv"), index=False)
    panel["cons_growth_wt"].to_csv(side("_cons_growth_wt.csv"))
    panel["cov"].to_csv(side("_cov.csv"))
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(stem.with_suffix(".csv"), meta)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    import analytics as ta

    p = argparse.ArgumentParser(description="Point-in-time test of consensus growth (DoltHub).")
    p.add_argument("--tickers", nargs="*", default=None, help="default = ranking universe")
    p.add_argument("--min-funds", type=int, default=15, help="funds needed to score a day")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/consensus_test)")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between DoltHub requests")
    args = p.parse_args(argv)
    if args.as_of and pd.Timestamp(args.as_of) < FIRST_DAY:
        sys.exit(f"--as-of must be {FIRST_DAY:%Y-%m-%d} or later: no snapshot exists before that")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    import openfigi
    import review
    import runmeta

    rules = review.load_target().rules
    histories, cusips = _load_holdings(args.tickers)
    tickers, cik_of, trailing = bt.trailing_inputs(cusips)
    sym_of = {c: root(openfigi.yf_symbol(t)) for c, t in tickers.items() if t}
    spelling_root = query_symbols(t for t in tickers.values() if t)

    last = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    dates = pd.date_range(FIRST_DAY, last, freq="ME")
    prober = _Prober(args.pause)
    plan = _plan_snapshots(dates, prober)
    _require_snapshots(plan, prober)
    sales, revisions, failed = _fetch_snapshots(histories, sym_of, spelling_root, plan, args.pause)
    _require_data(sales, failed)
    panel, table = _panels(
        histories, sym_of, cik_of, trailing, sales, revisions, dates, rules.min_coverage
    )
    closes = _closes(list(histories), dates, args.as_of)
    res = bt.business_test(
        panel,
        closes,
        min_funds=args.min_funds,
        thresholds={"min_growth": rules.min_growth, "slow_growth": rules.slow_growth},
        signals=SIGNALS,
        gate_signal="cons_growth_wt",
    )
    ca, cb = matched(panel["cons_growth_wt"], panel["trailing_growth_wt"])
    matched_res = bt.business_test(
        {"cons_growth_wt": ca, "trailing_growth_wt": cb},
        closes,
        min_funds=args.min_funds,
        signals=("cons_growth_wt", "trailing_growth_wt"),
    )
    keys = set(table["key"])
    with_figure = sum(1 for c in cusips if sym_of.get(c) in keys) / len(cusips) if cusips else None
    info = _info(
        histories,
        closes,
        dates,
        panel,
        with_figure=with_figure,
        snapshots_used=len({s for pair in plan.values() for s in pair if s is not None}),
        no_snapshot=[d for d in dates if d not in plan],
        no_eps=[d for d, (_, then) in plan.items() if then is None],
        probe_failed=sorted(set(prober.failed)),
        failed_symbols=failed,
    )
    md = consensus_test_md(res, matched_res, info)
    meta = runmeta.run_meta(as_of=args.as_of, n_funds=len(histories))
    _write(Path(args.stem or _ROOT / "data" / "consensus_test"), res, matched_res, panel, md, meta)
    print(md)


if __name__ == "__main__":
    main()
