"""Conditions the owner asked to be told about, checked against recent closes. Facts.

`config/watch.yaml` lists the conditions (pure data: a ticker, a comparison and a
level). This module only reports whether each one holds on the latest close and
whether it held on any close in the last `lookback` bars. It never decides what to
do about it, and it never adds a condition of its own.

Kinds:
  close_above / close_below            close vs a fixed price `level`
  close_above_sma200 / close_below_sma200  close vs that day's SMA (`sma_window`)
  close_below_chandelier               close vs that day's trailing level: highest high
                                       of the last 22 bars - 3 x ATR(22) (`chandelier` in
                                       run.yaml). No `level`: it moves up with the price,
                                       so it never needs retyping. Needs high / low bars
  breadth_above / breadth_below        a fund's `est_eps_up90_1y_share` in the latest
                                       evidence pack vs `level` (0-1); pack-dated,
                                       so it has no daily window
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import runmeta  # noqa: E402
import runs  # noqa: E402
from digest import frame_md  # noqa: E402
from etf_universe import RUN_CONFIG  # noqa: E402

WATCH_PATH = _ROOT / "config" / "watch.yaml"
PRICE_KINDS = ("close_above", "close_below")
SMA_KINDS = ("close_above_sma200", "close_below_sma200")
CHANDELIER_KINDS = ("close_below_chandelier",)
COMPUTED_KINDS = SMA_KINDS + CHANDELIER_KINDS  # the level comes from prices, not the file
BREADTH_KINDS = ("breadth_above", "breadth_below")
KINDS = PRICE_KINDS + COMPUTED_KINDS + BREADTH_KINDS


def load_conditions(path: Path | str | None = None) -> list[dict]:
    """Parse watch.yaml. Raises ValueError on an unknown kind or a missing level."""
    doc = yaml.safe_load(Path(path or WATCH_PATH).read_text()) or {}
    out = []
    for i, c in enumerate(doc.get("conditions") or []):
        ticker = str(c.get("ticker", "")).strip().upper()
        kind = c.get("when")
        if not ticker or kind not in KINDS:
            raise ValueError(f"condition {i}: need a ticker and `when` in {KINDS}, got {c}")
        level = c.get("level")
        if kind not in COMPUTED_KINDS:
            if level is None:
                raise ValueError(f"condition {i} ({ticker} {kind}) needs a `level`")
            level = float(level)
        out.append({"ticker": ticker, "when": kind, "level": level, "note": c.get("note", "")})
    if not out:
        raise ValueError("watch.yaml has no conditions")
    return out


def _holds(kind: str, value: pd.Series | float, level: pd.Series | float):
    return value > level if kind.endswith(("above", "above_sma200")) else value < level


def check(
    conditions: list[dict],
    closes: pd.DataFrame,
    breadth: Mapping[str, float] | None = None,
    *,
    breadth_date: str | None = None,
    lookback: int = 5,
    sma_window: int = 200,
    highs: pd.DataFrame | None = None,
    lows: pd.DataFrame | None = None,
    chandelier_window: int | None = None,
    chandelier_mult: float | None = None,
) -> pd.DataFrame:
    """One row per condition, in the file's order. Facts.

    `closes` is wide daily closes whose last row is the date to report on (truncate
    first for a point-in-time view). `met_latest` compares the last close;
    `first_met_in_window` is the first of the last `lookback` closes that met it.
    A ticker without prices, or without enough bars for the SMA, gets an `error`.
    A chandelier condition also needs `highs` / `lows` (same shape as `closes`); its
    window and multiple default to `chandelier` in run.yaml, as the pack fact does.
    """
    breadth = breadth or {}
    trail_cfg = RUN_CONFIG.get("chandelier", {})
    window = int(chandelier_window or trail_cfg.get("window", 22))
    mult = float(chandelier_mult or trail_cfg.get("mult", 3))
    rows = []
    for c in conditions:
        t, kind = c["ticker"], c["when"]
        row = {"ticker": t, "when": kind, "note": c["note"]}
        if kind in BREADTH_KINDS:
            value = breadth.get(t)
            row.update(level=c["level"], as_of=breadth_date)
            if value is None or pd.isna(value):
                rows.append({**row, "error": "no_breadth_in_pack"})
                continue
            row.update(value=float(value), met_latest=bool(_holds(kind, value, c["level"])))
            rows.append(row)
            continue
        px = closes[t].dropna() if t in closes else pd.Series(dtype=float)
        if px.empty:
            rows.append({**row, "error": "no_price_data"})
            continue
        if kind in SMA_KINDS:
            level = ta.sma(px, sma_window)
            if pd.isna(level.iloc[-1]):
                rows.append({**row, "error": f"fewer_than_{sma_window}_bars"})
                continue
        elif kind in CHANDELIER_KINDS:
            if highs is None or lows is None or t not in highs or t not in lows:
                rows.append({**row, "error": "no_high_low_data"})
                continue
            if len(px) < window:
                rows.append({**row, "error": f"fewer_than_{window}_bars"})
                continue
            level = ta.chandelier_series(
                highs[t].reindex(px.index), lows[t].reindex(px.index), px, window, mult
            )
            if pd.isna(level.iloc[-1]):
                rows.append({**row, "error": "no_high_low_data"})
                continue
        else:
            level = pd.Series(c["level"], index=px.index)
        hits = _holds(kind, px, level).tail(lookback)
        row.update(
            level=round(float(level.iloc[-1]), 4),
            as_of=px.index[-1].strftime("%Y-%m-%d"),
            value=round(float(px.iloc[-1]), 4),
            distance=round(float(px.iloc[-1] / level.iloc[-1] - 1), 6),
            met_latest=bool(hits.iloc[-1]),
            first_met_in_window=hits[hits].index[0].strftime("%Y-%m-%d") if hits.any() else None,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def watch_md(df: pd.DataFrame, lookback: int) -> str:
    cols = [
        c
        for c in (
            "ticker", "when", "level", "value", "distance", "as_of", "met_latest",
            "first_met_in_window", "error", "note",
        )
        if c in df.columns
    ]  # fmt: skip
    return (
        "# Watch: conditions from config/watch.yaml\n\n"
        f"`met_latest` = holds on the latest close; `first_met_in_window` = first of the "
        f"last {lookback} closes that met it; `distance` = value / level - 1 (decimal). "
        "Breadth rows come from the latest evidence pack, dated in `as_of`. Facts only: "
        "the conditions are yours, and nothing here says what to do about them.\n\n"
        + frame_md(df[cols].set_index("ticker"))
        + "\n"
    )


def _breadth(as_of: str | None) -> tuple[dict, str | None]:
    dates = [d for d in runs.list_runs() if as_of is None or d <= as_of]
    for d in reversed(dates):
        run = runs.load_run(d)
        if run.fundamentals is not None and "est_eps_up90_1y_share" in run.fundamentals:
            return run.fundamentals["est_eps_up90_1y_share"].to_dict(), d
    return {}, None


if __name__ == "__main__":
    import argparse

    import yfinance as yf

    p = argparse.ArgumentParser(description="Check config/watch.yaml against recent closes.")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD last close to use")
    p.add_argument("--lookback", type=int, default=5, help="recent closes to scan")
    p.add_argument("--stem", default=None, help="output path stem (default data/watch)")
    args = p.parse_args()

    conds = load_conditions()
    tickers = sorted({c["ticker"] for c in conds if c["when"] not in BREADTH_KINDS})
    raw = yf.download(tickers, period="2y", interval="1d", auto_adjust=False, progress=False)

    def wide(field: str) -> pd.DataFrame:
        frame = raw[field]
        frame = frame.to_frame(tickers[0]) if isinstance(frame, pd.Series) else frame
        return ta.as_of(frame.dropna(how="all"), args.as_of)

    closes = wide("Close")
    if args.as_of is None:  # during US hours today's bar is a live price, not a close
        from datetime import datetime

        closes, _ = ta.drop_unfinished_bar(closes, datetime.now(ta.NY_TZ))
    breadth, bdate = _breadth(args.as_of)
    out = check(
        conds,
        closes,
        breadth,
        breadth_date=bdate,
        lookback=args.lookback,
        highs=wide("High").reindex(closes.index),
        lows=wide("Low").reindex(closes.index),
    )

    stem = Path(args.stem or _ROOT / "data" / "watch")
    stem.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(stem.with_suffix(".csv"), index=False)
    md = watch_md(out, args.lookback)
    stem.with_suffix(".md").write_text(md)
    runmeta.write_sidecar(stem.with_suffix(".csv"), runmeta.run_meta(as_of=args.as_of))
    print(md)
