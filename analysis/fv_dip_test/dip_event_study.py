"""Test B of PREREG.md: dip state x fundamental state -> forward return minus QQQ, all funds.

EXPLORATORY (2026-12-08). Run from the repo root:
    .venv/bin/python analysis/fv_dip_test/dip_event_study.py [cached collect parquet]
(the 2026-12-08 run read data/.cache/ohlcv_max_ac5aef9f7583ee3d.parquet, closes to 2026-12-05,
because Yahoo was rate-limiting while the brief ran)
Writes analysis/fv_dip_test/dip_event_cells.csv and dip_event_contrasts.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "config")]

import collect  # noqa: E402

HERE = Path(__file__).parent
PANELS = {
    "trailing": ROOT / "data" / "business_test_growth_wt.csv",
    "consensus": ROOT / "data" / "consensus_test_cons_growth_wt.csv",
}
HORIZONS = (6, 12)
D_BINS = [(-np.inf, -0.40, "D3 <-40%"), (-0.40, -0.20, "D2 -20..-40%"),
          (-0.20, -0.10, "D1 -10..-20%"), (-0.10, np.inf, "D0 >-10%")]
F_BINS = [(-np.inf, 0.0, "F- <0"), (0.0, 0.10, "F0 0..10%"), (0.10, np.inf, "F+ >10%")]


def d_bin(x: float) -> str | None:
    if not np.isfinite(x):
        return None
    for lo, hi, name in D_BINS:
        if lo < x <= hi or (hi == np.inf and x > lo):
            return name
    return None


def f_bin(x: float) -> str | None:
    if not np.isfinite(x):
        return None
    for lo, hi, name in F_BINS:
        if lo <= x < hi or (lo == -np.inf and x < hi):
            return name
    return None


def newey_west_t(x: np.ndarray, lag: int) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    e = x - x.mean()
    s = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1.0)
        s += 2.0 * w * float(e[k:] @ e[:-k]) / n
    se = np.sqrt(max(s, 1e-18) / n)
    return float(x.mean() / se)


def _closes_from_cache(path: Path) -> dict[str, pd.Series]:
    """Read a collect._download parquet cache directly (the format collect writes)."""
    raw = pd.read_parquet(path)
    raw.columns = pd.MultiIndex.from_tuples([tuple(c.split("\x1f")) for c in raw.columns])
    return {t: raw[t]["Close"].dropna() for t in raw.columns.get_level_values(0).unique()}


def month_end_states(
    tickers: list[str], prices: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if prices is not None:
        closes = _closes_from_cache(prices)
    else:
        px = collect._download(sorted({*tickers, "QQQ"}), "10y")
        closes = collect.completed_closes(px, None)
    daily = pd.DataFrame(closes).sort_index()
    # US trading days only: the cache also holds Korean listings and KRW=X, whose extra dates
    # (US holidays) would become "month-ends" with no US price (fixed 2026-12-09 after review).
    us_days = closes["SPY"].index if "SPY" in closes else closes["QQQ"].index
    daily = daily.loc[daily.index.isin(us_days)]
    dd = daily / daily.rolling(252, min_periods=200).max() - 1.0
    me_idx = daily.index.to_series().groupby(daily.index.to_period("M")).max()
    me_idx = me_idx.iloc[:-1]  # drop the current, unfinished month
    me_px = daily.loc[me_idx.to_numpy()]
    me_dd = dd.loc[me_idx.to_numpy()]
    me_px.index = me_px.index.to_period("M")
    me_dd.index = me_dd.index.to_period("M")
    return me_px, me_dd


def run(prices: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    fund_panels = {k: pd.read_csv(p, index_col=0, parse_dates=True) for k, p in PANELS.items()}
    tickers = sorted(set().union(*(set(p.columns) for p in fund_panels.values())))
    me_px, me_dd = month_end_states(tickers, prices)
    cell_rows, con_rows = [], []
    for pname, fp in fund_panels.items():
        fp.index = fp.index.to_period("M")
        funds = [t for t in fp.columns if t in me_px.columns]
        for h in HORIZONS:
            fwd = me_px.shift(-h) / me_px - 1.0
            rel = fwd[funds].sub(fwd["QQQ"], axis=0)
            recs = []
            for per in fp.index:
                if per not in me_dd.index:
                    continue
                for t in funds:
                    g = fp.at[per, t]
                    r = rel.at[per, t] if per in rel.index else np.nan
                    db = d_bin(float(me_dd.at[per, t]))
                    fb = f_bin(float(g)) if pd.notna(g) else None
                    if db and fb and np.isfinite(r):
                        recs.append((per, t, db, fb, float(r)))
            df = pd.DataFrame(recs, columns=["per", "fund", "d", "f", "rel"])
            # PREREG episode: a fund's run of consecutive months at dd <= -20% (D2 or D3), whatever
            # the fundamental state; fixed 2026-12-09 (was: runs inside each cell).
            deep = (me_dd[funds] <= -0.20)
            ep_id = deep.ne(deep.shift()).cumsum().where(deep)
            df["episode"] = [ep_id.at[pr, fd] if pr in ep_id.index else np.nan
                             for pr, fd in zip(df["per"], df["fund"], strict=True)]
            by_date = df.groupby(["d", "f", "per"])["rel"].mean()
            for (d, f), s in by_date.groupby(level=[0, 1]):
                n_fm = int(((df["d"] == d) & (df["f"] == f)).sum())
                sub = df[(df["d"] == d) & (df["f"] == f)]
                if d.startswith(("D2", "D3")):
                    spells = int(sub.dropna(subset=["episode"]).groupby(["fund", "episode"]).ngroups)
                else:
                    spells = int(sub.sort_values(["fund", "per"]).groupby("fund")["per"].apply(
                        lambda p: int((p.astype(int).diff() != 1).sum())).sum())
                pers = s.index.get_level_values("per")
                span = int(pers.max().ordinal - pers.min().ordinal + 1) if len(s) else 0
                eff_n = span / h
                cell_rows.append(
                    {"panel": pname, "h": h, "dip": d, "fund_state": f, "fund_months": n_fm,
                     "dates": int(len(s)), "episodes": spells, "span_months": span,
                     "eff_n_horizons": eff_n, "mean_rel": float(s.mean()),
                     "t_nw": newey_west_t(s.to_numpy(), h - 1) if eff_n >= 3 else np.nan,
                     "share_dates_pos": float((s > 0).mean())}
                )
            wide = by_date.unstack(["d", "f"])
            for name, a, b in (
                ("C1 D2F+ - D0F+", ("D2 -20..-40%", "F+ >10%"), ("D0 >-10%", "F+ >10%")),
                ("C2 D2F+ - D2F-", ("D2 -20..-40%", "F+ >10%"), ("D2 -20..-40%", "F- <0")),
                ("C3 D3F+ - D2F+", ("D3 <-40%", "F+ >10%"), ("D2 -20..-40%", "F+ >10%")),
                ("C4 D2F- - D0F+", ("D2 -20..-40%", "F- <0"), ("D0 >-10%", "F+ >10%")),
            ):
                if a not in wide.columns or b not in wide.columns:
                    con_rows.append({"panel": pname, "h": h, "contrast": name, "dates": 0})
                    continue
                diff = (wide[a] - wide[b]).dropna()
                span = int(diff.index.max().ordinal - diff.index.min().ordinal + 1) if len(diff) else 0
                con_rows.append(
                    {"panel": pname, "h": h, "contrast": name, "dates": int(len(diff)),
                     "span_months": span, "eff_n_horizons": span / h,
                     "first": str(diff.index.min()) if len(diff) else "",
                     "last": str(diff.index.max()) if len(diff) else "",
                     "mean_diff": float(diff.mean()) if len(diff) else np.nan,
                     "t_nw": newey_west_t(diff.to_numpy(), h - 1) if span / h >= 3 else np.nan,
                     "share_pos": float((diff > 0).mean()) if len(diff) else np.nan}
                )
    return pd.DataFrame(cell_rows), pd.DataFrame(con_rows)


if __name__ == "__main__":
    cells, cons = run(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    cells.to_csv(HERE / "dip_event_cells.csv", index=False)
    cons.to_csv(HERE / "dip_event_contrasts.csv", index=False)
    pd.set_option("display.width", 220)
    print(cells.round(3).to_string(index=False))
    print(cons.round(3).to_string(index=False))
