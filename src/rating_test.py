"""Rating test: does the change in analysts' ratings of a fund's holdings rank its next return?

Question: two point-in-time tests of the business layer found no ranking power, trailing
revenue growth (`business_test`) and consensus sales growth (`consensus_test`). The
research says the LEVEL of analysts' ratings does not predict returns but the CHANGE does
(Womack 1996; Jegadeesh, Kim, Krische & Lee 2004). This tests the pack's
`fmp_rec_chg_3m_wt` the way it could have been known on each day.

Data: FMP's monthly rating counts per US company since 2019-01 (`fmp.grades_historical`),
joined to each fund's N-PORT holdings known on the day (`business_test.holdings_on`).

On each test day D (the first of every month from `FIRST_DAY`), for each company:
  - only months that ended before D are read (`period < D`), as `fmp.pack_ratings(as_of=D)`;
  - the newest month read must be the one just ended, or the company is unknown that day:
    a history that stopped, or a month FMP lacks, never lends an older figure;
  - the change is the score of that month minus the score `analyst_trends.LOOKBACK_DAYS`
    to `MAX_LOOKBACK_DAYS` days earlier; nothing in that window = unknown, not zero.
    Not clipped (a score runs 1 to 5, so a change stays within +-4).
Each fund: its top `TOP_N` holdings rolled up by `analyst_trends.fund_trends` (the pack's
arithmetic), NaN when less than `min_cov` of that weight has a figure.

Four signals (`SIGNALS`):
  fmp_rec_chg_3m_wt   weighted change in mean rating over about three months - PRIMARY, at 3m
  fmp_rec_up_share    weight share upgraded by more than `analyst_trends.MIN_MOVE`
  fmp_rec_down_share  weight share downgraded by more than that (expected IC NEGATIVE)
  fmp_rec_score_wt    the weighted LEVEL, which the research expects to rank nothing

Verdict: `consensus_test.verdict`, the rule locked in
docs/superpowers/specs/2026-12-03-rating-test-design.md before the first run.

Limits the report must state: FMP's history as it stands today, not a vintage; a month
behind the live pack (which also reads the month in progress); US listings only; today's
funds; the top 25 names of a filing one to five months old; months FMP lacks (2020-08 to
2020-11 in most histories) leave those days partly or wholly unknown; several signals and
horizons; one universe and one regime.
"""

from __future__ import annotations

import argparse
import bisect
import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

import analyst_trends as at
import business_test as bt
import consensus_test as ct
import fmp
import signal_test as st

_ROOT = Path(__file__).resolve().parent.parent

FIRST_DAY = pd.Timestamp(
    "2019-05-01"
)  # FMP's history starts 2019-01: a 3-month change exists from here
MAX_LOOKBACK_DAYS = (
    120  # the comparison month is 75 (analyst_trends.LOOKBACK_DAYS) to 120 days back
)
TOP_N = bt.TOP_N
MIN_COV = bt.MIN_COV
PRIMARY = ("fmp_rec_chg_3m_wt", "3m")
SIGNALS = ("fmp_rec_chg_3m_wt", "fmp_rec_up_share", "fmp_rec_down_share", "fmp_rec_score_wt")
SPLIT = {"net_upgraded": 0.0}  # funds with fmp_rec_chg_3m_wt above 0 next to the rest
HORIZONS = st.DEFAULT_HORIZONS  # 1m, 3m, 6m, 12m
_WINDOW_MONTHS = 6  # rows older than this can be neither the newest nor the comparison
_CHG_COLS = ("rec_chg_3m_wt", "rec_up_share", "rec_down_share")

Prepared = dict[str, tuple[list[str], list[dict]]]


def _month(day: pd.Timestamp, back: int = 0) -> str:
    """The first of `day`'s month, `back` months earlier, as FMP dates a row."""
    return (pd.Timestamp(day).to_period("M") - back).strftime("%Y-%m-01")


def prepare(ratings: Mapping[str, list[dict] | None]) -> Prepared:
    """Each company's rows sorted oldest first, with their periods, keyed by `analyst_trends.root`
    (the pack's key). When two symbols share a root, the first by symbol is kept."""
    out: Prepared = {}
    for sym in sorted(ratings):
        rows = [r for r in ratings[sym] or [] if isinstance(r, dict) and r.get("period")]
        if not rows or at.root(sym) in out:
            continue
        rows = sorted(rows, key=lambda r: r["period"])
        out[at.root(sym)] = ([r["period"] for r in rows], rows)
    return out


def trend_on(periods: list[str], rows: list[dict], day: pd.Timestamp) -> dict | None:
    """One company's `analyst_trends.symbol_trend` as it could be known on `day`, or None.

    Reads the months that ended before `day`; None unless the newest of them is the month
    just ended. `chg_3m` is None when no month lies 75 to `MAX_LOOKBACK_DAYS` days before
    it. `periods` / `rows` as `prepare` gives them (sorted, oldest first).
    """
    hi = bisect.bisect_left(periods, _month(day))
    lo = bisect.bisect_left(periods, _month(day, _WINDOW_MONTHS))
    trend = at.symbol_trend(rows[lo:hi], max_days=MAX_LOOKBACK_DAYS)
    if trend is None or str(trend["period"])[:7] != _month(day, 1)[:7]:
        return None
    return trend


def trends_on(
    prepared: Prepared, day: pd.Timestamp, keys: Iterable[str] | None = None
) -> dict[str, dict | None]:
    """{root: trend or None} on `day` for `keys` (default: every company)."""
    wanted = prepared if keys is None else [k for k in keys if k in prepared]
    return {k: trend_on(*prepared[k], day) for k in wanted}


def fund_day(
    held: list[dict],
    sym_of: Mapping[str, str | None],
    trends: Mapping[str, dict | None],
    min_cov: float = MIN_COV,
) -> dict:
    """One fund on one day: the pack's `fmp_rec_*` figures over `held`, and what they describe.

    `held` are N-PORT positions ({"cusip", "weight"}); `sym_of` maps a CUSIP to its US
    symbol (None: no US listing). `cov` is the weight with a change over the weight of
    `held`. Below `min_cov` the change-based figures are NaN; `fmp_rec_score_wt` is NaN
    when the weight with a score is below it. NaN means unknown, never zero.
    """
    out: dict = {k: float("nan") for k in SIGNALS}
    weights = [float(h["weight"]) for h in held]
    symbols = [sym_of.get(h.get("cusip") or "") or "" for h in held]
    total = sum(weights)
    known = [trends.get(at.root(s)) if s else None for s in symbols]
    with_chg = sum(w for w, t in zip(weights, known, strict=True) if t and t["chg_3m"] is not None)
    with_score = sum(w for w, t in zip(weights, known, strict=True) if t)
    out["cov"] = with_chg / total if total > 0 else 0.0
    out["n"] = sum(1 for t in known if t and t["chg_3m"] is not None)
    if total <= 0 or with_score <= 0:
        return out
    frame = pd.DataFrame({"etf": "fund", "symbol": symbols, "weight": weights})
    row = at.fund_trends(frame, trends).loc["fund"]
    if with_chg > 0 and out["cov"] >= min_cov:
        for col in _CHG_COLS:
            out[f"fmp_{col}"] = float(row[col])
    if with_score / total >= min_cov:
        out["fmp_rec_score_wt"] = float(row["rec_score_wt"])
    return out


def rating_panel(
    histories: Mapping[str, list[dict] | None],
    sym_of: Mapping[str, str | None],
    prepared: Prepared,
    dates: pd.DatetimeIndex,
    top_n: int = TOP_N,
    min_cov: float = MIN_COV,
) -> dict[str, pd.DataFrame]:
    """`SIGNALS` plus `cov` as frames of dates x funds, point in time.

    On each date a fund is described by the top `top_n` holdings of its latest filing
    already made, each holding by `trend_on`. No usable filing that day: NaN.
    """
    funds = list(histories)
    out = {k: pd.DataFrame(np.nan, index=dates, columns=funds) for k in (*SIGNALS, "cov")}
    for day in dates:
        held_by = {f: (bt.holdings_on(histories[f], day) or [])[:top_n] for f in funds}
        keys = {
            at.root(s)
            for held in held_by.values()
            for h in held
            if (s := sym_of.get(h.get("cusip") or ""))
        }
        trends = trends_on(prepared, day, keys)
        for fund, held in held_by.items():
            if not held:
                continue
            res = fund_day(held, sym_of, trends, min_cov)
            for k, frame in out.items():
                frame.at[day, fund] = res[k]
    return out


def us_symbols(tickers: Mapping[str, str | None]) -> dict[str, str | None]:
    """CUSIP -> the symbol FMP knows its US listing by (`fmp.fmp_symbol`), or None."""
    return {c: fmp.fmp_symbol(t) if t else None for c, t in tickers.items()}


OUTCOMES = ("rows", "empty", "gated", "failed")


def gather_ratings(
    symbols: Iterable[str],
    *,
    fetch: fmp.Fetch | None = None,
    cache_dir: Path | str | None = None,
    progress: bool = False,
) -> tuple[dict[str, list[dict]], dict[str, list[str]]]:
    """FMP's monthly rows per US symbol, and what each ask came to (`OUTCOMES`).

    "rows": an answer with months; "empty": FMP knows nothing of the symbol; "gated": a
    402, from this run or one kept from an earlier run; "failed": no answer for any other
    reason (network, error body, calls stopped). Symbols are asked one by one through
    `fmp.grades_historical` (cached a week, paced)."""
    symbols = list(dict.fromkeys(symbols))
    outcome: dict[str, list[str]] = {k: [] for k in OUTCOMES}
    if not os.environ.get(fmp.KEY_ENV):
        outcome["failed"] = symbols
        return {}, outcome
    status: dict[str, int] = {}

    def spy(endpoint: str, params: dict, key: str) -> tuple[int, object]:
        status[params["symbol"]] = 0  # stays 0 when the call raises (a network error)
        code, body = (fetch or fmp._fetch_http)(endpoint, params, key)
        status[params["symbol"]] = code
        return code, body

    ratings: dict[str, list[dict]] = {}
    for i, sym in enumerate(symbols, 1):
        rows = fmp.grades_historical(sym, cache_dir=cache_dir, fetch=spy)
        if rows:
            ratings[sym] = rows
            outcome["rows"].append(sym)
        elif rows is not None:
            outcome["empty"].append(sym)
        elif status.get(sym) == 402 or (sym not in status and not fmp._STATE["disabled"]):
            outcome["gated"].append(sym)
        else:
            outcome["failed"].append(sym)
        if progress and i % 200 == 0:
            print(f"FMP ratings: {i}/{len(symbols)}", file=sys.stderr)
    return ratings, outcome


def require_answers(outcome: Mapping[str, list[str]]) -> None:
    """Exit when FMP answered no symbol with months (no key, an outage, a lapsed plan)."""
    if outcome.get("rows"):
        return
    counts = ", ".join(f"{k} {len(outcome.get(k) or [])}" for k in OUTCOMES)
    sys.exit(f"no FMP rating history loaded ({counts}): check {fmp.KEY_ENV} in .env, re-run")


# ---- report --------------------------------------------------------------------------

_RULE = (
    f"Locked rule (primary: {PRIMARY[0]} at {PRIMARY[1]}; "
    "docs/superpowers/specs/2026-12-03-rating-test-design.md): evidence = mean_ic > 0, "
    "t_ic >= 2 and both half-sample ICs > 0; no evidence = t_ic < 1 or the halves have "
    "opposite signs; otherwise inconclusive; fewer than two periods = not tested."
)


def _verdict_lines(summary: pd.DataFrame, info: Mapping) -> list[str]:
    row = ct._row(summary, *PRIMARY)
    lines = ["## Verdict", "", f"**{ct.verdict(row)}** for `{PRIMARY[0]}` at {PRIMARY[1]}."]
    if info.get("partial"):
        lines += ["", "Partial data — re-run before quoting."]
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

    calls = info.get("outcome") or {}
    counts = ", ".join(f"{k} {len(calls.get(k) or [])}" for k in OUTCOMES)
    unscored = info.get("unscored_days") or []
    days = ", ".join(f"{d:%Y-%m-%d}" for d in unscored) if unscored else "none"
    return [
        "## Coverage",
        "",
        f"- top-{TOP_N} holdings (filings used) with a US listing: {pct('us_share')}",
        f"- of those, with an FMP rating history: {pct('with_history')}",
        f"- FMP answers by symbol: {counts}",
        f"- median weight with a change, where a fund is scored: {pct('cov_median')}",
        f"- test days with no fund scored: {days}",
        "",
    ]


_LIMITS = [
    "## What this does not show",
    "",
    "- Not a vintage: FMP's monthly counts as they stand today. Whether past months were "
    "ever revised is unknown; the point-in-time claim rests on them not being.",
    "- A month behind the live pack: the pack also reads the month in progress, this test "
    "only months that ended before each test day, so the signal is 0 to 1 month old when "
    "used. An effect that comes and goes within a month (Womack: upgrades) can be missed.",
    "- US listings only: foreign holdings drop out, and a fund is scored only when half "
    f"the weight of its top {TOP_N} has a figure.",
    "- Survivorship: the funds are today's universe; a holding since delisted may have no "
    "FMP history or map to no ticker, so the early years are covered less.",
    "- Symbols are today's (OpenFIGI); whether FMP keeps a renamed company's history "
    "under its new symbol was not checked.",
    f"- Holdings are the top {TOP_N} names of a filing one to five months old; a plain "
    "weighted mean.",
    "- Months FMP lacks (2020-08 to 2020-11 in most histories, other gaps in a few) leave "
    "the test days after them partly or wholly unknown: a company counts only when its "
    "newest month is the one just ended and a month 75 to "
    f"{MAX_LOOKBACK_DAYS} days before it exists.",
    "- FMP's measure (`fmp_rec_*`), not Finnhub's (`rec_*`): the two count analysts differently.",
    '- 12 months: about six independent periods, reported but not judged. "inconclusive" '
    'is not "does not work": with this few periods a real but modest effect would often '
    "land there.",
    "- One universe and one regime (2019-2026); several signals and horizons were tried: "
    "a result, not a law.",
]


def rating_test_md(res: dict, info: Mapping) -> str:
    """The report. `info`: funds, first, last, partial, outcome, us_share, with_history,
    cov_median, unscored_days (all optional)."""
    lines = [
        "# Rating test: the change in analysts' ratings of the holdings against the fund's next return",
        "",
        f"{info.get('funds')} funds, {info.get('first')} to {info.get('last')}. Each fund is "
        "described on the first of each month by its latest SEC N-PORT already filed, each "
        "holding by FMP's monthly analyst counts for the months that had ended (score 5 = "
        "strong buy to 1 = strong sell). Decimals: 0.12 = 12%.",
        "",
        "- `fmp_rec_chg_3m_wt` - weighted change in mean rating over about three months "
        "(positive = upgrades); `fmp_rec_up_share` / `fmp_rec_down_share` - weight share "
        f"upgraded / downgraded by more than {at.MIN_MOVE} (the down share should rank "
        "NEGATIVELY if downgrades hurt); `fmp_rec_score_wt` - the level, which research "
        "expects to rank nothing",
        "- `mean_ic` - average rank correlation of signal and forward return across funds; "
        "`t_ic` above about 2 is unlikely to be chance; the two halves should agree",
        "",
    ]
    lines += _verdict_lines(res["summary"], info)
    lines += [
        "## 1. Does it rank funds?",
        "",
        f"Only the primary row (`{PRIMARY[0]}`, {PRIMARY[1]}) is judged by the locked rule; "
        "the other rows are several tests at once - exploratory.",
        "",
    ]
    lines += ct._table(res["summary"], "signal", "No day had enough funds with a figure.")
    lines += [
        "## 2. Net upgraded next to the rest",
        "",
        f"`mean_diff` = mean forward return of funds with `{PRIMARY[0]}` above 0 minus the "
        "rest. Context, not part of the verdict.",
        "",
    ]
    lines += ct._table(res["gate"], "rule", "No day had enough funds on both sides.")
    return "\n".join(lines + _coverage_lines(info) + _LIMITS) + "\n"


# ---- CLI steps (network) -------------------------------------------------------------


def _load_holdings(tickers: list[str] | None) -> tuple[dict[str, list[dict]], list[str]]:
    """(histories of funds that have one, CUSIPs of the top holdings of the filings used)."""
    import edgar
    from etf_universe import ranking_universe

    ticks = tickers or ranking_universe()
    histories = {t: edgar.holdings_history(t) for t in ticks}
    used = {t: h for t, h in histories.items() if h}
    if not used:
        sys.exit("no filing history: set SEC_EDGAR_CONTACT in .env (see .env.example)")
    since = FIRST_DAY - pd.Timedelta(days=bt.HOLDINGS_STALE_DAYS)
    cusips = sorted(
        {
            x["cusip"]
            for h in used.values()
            for f in h
            if pd.Timestamp(f["filed"]) >= since
            for x in f["holdings"][:TOP_N]
            if x["cusip"]
        }
    )
    return used, cusips


def _info(
    histories: Mapping,
    closes: pd.DataFrame,
    dates: pd.DatetimeIndex,
    panel: Mapping[str, pd.DataFrame],
    sym_of: Mapping[str, str | None],
    outcome: Mapping[str, list[str]],
) -> dict:
    us = [s for s in sym_of.values() if s]
    answered = set(outcome.get("rows") or [])
    primary = panel[PRIMARY[0]]
    return {
        "funds": len(histories),
        "first": f"{dates[0]:%Y-%m-%d}",
        "last": f"{closes.index[-1]:%Y-%m-%d}",
        "partial": bool(outcome.get("failed")) or bool(fmp._STATE["disabled"]),
        "outcome": outcome,
        "us_share": len(us) / len(sym_of) if sym_of else None,
        "with_history": sum(1 for s in us if s in answered) / len(us) if us else None,
        "cov_median": ct._median_where(panel["cov"], primary),
        "unscored_days": [d for d in dates if not primary.loc[d].notna().any()],
    }


def _write(stem: Path, res: dict, panel: Mapping[str, pd.DataFrame], md: str, meta: dict) -> None:
    import runmeta

    stem.parent.mkdir(parents=True, exist_ok=True)

    def side(suffix: str) -> Path:
        return stem.with_name(stem.name + suffix)

    res["summary"].to_csv(stem.with_suffix(".csv"), index=False)
    res["gate"].to_csv(side("_split.csv"), index=False)
    res["periods"].to_csv(side("_periods.csv"), index=False)
    panel[PRIMARY[0]].to_csv(side("_chg.csv"))
    panel["cov"].to_csv(side("_cov.csv"))
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(stem.with_suffix(".csv"), meta)


def _parse(argv: list[str] | None) -> argparse.Namespace:
    import analytics as ta

    p = argparse.ArgumentParser(description="Point-in-time test of analyst rating changes (FMP).")
    p.add_argument("--tickers", nargs="*", default=None, help="default = ranking universe")
    p.add_argument("--min-funds", type=int, default=15, help="funds needed to score a day")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    p.add_argument("--stem", default=None, help="output path stem (default data/rating_test)")
    args = p.parse_args(argv)
    if args.as_of and pd.Timestamp(args.as_of) < FIRST_DAY:
        sys.exit(f"--as-of must be {FIRST_DAY:%Y-%m-%d} or later: no 3-month change exists before")
    if not os.environ.get(fmp.KEY_ENV):
        sys.exit(f"no FMP key: set {fmp.KEY_ENV} in .env (see .env.example)")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _parse(argv)
    import openfigi
    import review
    import runmeta

    rules = review.load_target().rules
    histories, cusips = _load_holdings(args.tickers)
    sym_of = us_symbols(openfigi.lookup([("cusip", c) for c in cusips]))
    symbols = sorted({s for s in sym_of.values() if s})
    print(f"FMP ratings for {len(symbols)} US symbols", file=sys.stderr)
    ratings, outcome = gather_ratings(symbols, progress=True)
    require_answers(outcome)

    last = pd.Timestamp(args.as_of) if args.as_of else pd.Timestamp.today().normalize()
    dates = pd.date_range(FIRST_DAY, last, freq="MS")
    panel = rating_panel(histories, sym_of, prepare(ratings), dates, min_cov=rules.min_coverage)
    closes = ct._closes(list(histories), dates, args.as_of)
    res = bt.business_test(
        panel,
        closes,
        horizons=HORIZONS,
        min_funds=args.min_funds,
        thresholds=SPLIT,
        signals=SIGNALS,
        gate_signal=PRIMARY[0],
    )
    info = _info(histories, closes, dates, panel, sym_of, outcome)
    md = rating_test_md(res, info)
    meta = runmeta.run_meta(as_of=args.as_of, n_funds=len(histories))
    _write(Path(args.stem or _ROOT / "data" / "rating_test"), res, panel, md, meta)
    print(md)


if __name__ == "__main__":
    main()
