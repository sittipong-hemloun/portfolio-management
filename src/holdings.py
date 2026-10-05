"""The owner's broker positions (config/holdings.yaml) and arithmetic on them.

Everything here is a fact: the broker's own record, or shares x price. No scoring,
no ranking, no advice. The YAML is hand-recorded from the broker app and dated, so
its price / value / P&L columns describe one moment — `mark_to_prices` recomputes
them from a fresh price instead of overwriting the broker's figures.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd
import yaml

HOLDINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "holdings.yaml"

# What the broker app reports per position (the YAML keys, in display order).
POSITION_COLS = [
    "name",
    "shares",
    "avg_cost_usd",
    "cost_usd",
    "last_price_usd",
    "value_usd",
    "pnl_usd",
    "pnl_pct",
    "weight_pct",
]


def load_holdings(path: Path | str | None = None) -> dict:
    """Parse holdings.yaml. Raises ValueError on an empty or duplicate-ticker file."""
    with open(path or HOLDINGS_PATH) as f:
        doc = yaml.safe_load(f) or {}
    rows = doc.get("holdings") or []
    if not rows:
        raise ValueError("holdings.yaml has no 'holdings' entries")
    tickers = [str(r["ticker"]).upper() for r in rows]
    if len(tickers) != len(set(tickers)):
        raise ValueError(f"duplicate tickers in holdings.yaml: {tickers}")
    for r, tk in zip(rows, tickers, strict=True):
        r["ticker"] = tk
    return doc


def positions_frame(doc: Mapping) -> pd.DataFrame:
    """Broker positions as a ticker-indexed frame, in the file's order."""
    df = pd.DataFrame(doc["holdings"]).set_index("ticker")
    return df.reindex(columns=POSITION_COLS)


def mark_to_prices(frame: pd.DataFrame, prices: Mapping[str, float]) -> pd.DataFrame:
    """Recompute value / P&L / weight as shares x `prices`, cost basis unchanged.

    A ticker without a price gets NaN value and P&L. `weight_pct` is NaN for every row
    unless all positions are priced, because a weight over a partial total is wrong.
    """
    out = pd.DataFrame(index=frame.index)
    out["price_usd"] = [prices.get(tk) for tk in frame.index]
    out["price_usd"] = pd.to_numeric(out["price_usd"], errors="coerce")
    out["cost_usd"] = frame["cost_usd"]
    out["value_usd"] = frame["shares"] * out["price_usd"]
    out["pnl_usd"] = out["value_usd"] - out["cost_usd"]
    out["pnl_pct"] = out["pnl_usd"] / out["cost_usd"] * 100
    complete = out["value_usd"].notna().all()
    out["weight_pct"] = (
        out["value_usd"] / out["value_usd"].sum() * 100 if complete else float("nan")
    )
    return out


def totals(frame: pd.DataFrame) -> dict[str, float]:
    """Sum of cost and value across positions plus the P&L between them.

    `pnl_pct` is the P&L over total cost. Values come from the frame passed in, so call
    it on the broker frame or on a `mark_to_prices` result.
    """
    cost = float(frame["cost_usd"].sum())
    value = float(frame["value_usd"].sum())
    return {
        "cost_usd": cost,
        "value_usd": value,
        "pnl_usd": value - cost,
        "pnl_pct": (value - cost) / cost * 100 if cost else float("nan"),
    }


def account_total_gaps(doc: Mapping) -> dict[str, float]:
    """Declared account_totals minus the sum of positions, per key (0 = they agree).

    The broker rounds each position, so expect gaps of a cent or two, not more.
    """
    declared = doc.get("account_totals") or {}
    summed = totals(positions_frame(doc))
    return {
        k: round(float(declared[k]) - summed[k], 4)
        for k in ("cost_usd", "value_usd")
        if k in declared
    }


def missing_from_watchlist(tickers: Iterable[str], watchlist: Iterable[str]) -> list[str]:
    """Held tickers that config/watchlist.yaml does not cover (so they have no facts row)."""
    covered = {t.upper() for t in watchlist}
    return [t for t in tickers if t.upper() not in covered]


def last_close(history: pd.DataFrame) -> tuple[str, float] | None:
    """(YYYY-MM-DD, close) of the last row with a real Close, or None if there is none.

    yfinance sometimes appends a trailing row with NaN Close; it is skipped here.
    """
    if history is None or history.empty or "Close" not in history.columns:
        return None
    closes = history["Close"].dropna()
    if closes.empty:
        return None
    return closes.index[-1].strftime("%Y-%m-%d"), float(closes.iloc[-1])
