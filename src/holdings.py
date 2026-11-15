"""The owner's broker positions (config/holdings.yaml) and arithmetic on them.

Everything here is a fact: the broker's own record, or shares x price. No scoring,
no ranking, no advice. The YAML is hand-recorded from the broker app and dated, so
its price / value / P&L columns describe one moment — `mark_to_prices` recomputes
them from a fresh price instead of overwriting the broker's figures.

`portfolio_risk` measures the CURRENT mix replayed over past daily returns
(volatility, each position's share of the risk, drawdown). It describes the mix,
not the owner's realised history, and says nothing about what the mix should be.
`compare_mixes` does the same for weight sets the OWNER types in (`--mix`); the
code never proposes one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analytics import TRADING_DAYS
from digest import frame_md

HOLDINGS_PATH = Path(__file__).resolve().parent.parent / "config" / "holdings.yaml"
# Pseudo-ticker for an uninvested slice in a what-if mix: zero return, zero volatility.
CASH = "CASH"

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


def load_holdings(path: Path | str | None = None, allow_empty: bool = False) -> dict:
    """Parse holdings.yaml. Raises ValueError on an empty or duplicate-ticker file.

    `allow_empty` accepts a missing or empty `holdings:` list (an all-cash account), which
    is returned as `[]`. Duplicates are still an error.
    """
    with open(path or HOLDINGS_PATH) as f:
        doc = yaml.safe_load(f) or {}
    rows = doc.get("holdings") or []
    if not rows and not allow_empty:
        raise ValueError("holdings.yaml has no 'holdings' entries")
    doc["holdings"] = rows
    tickers = [str(r["ticker"]).upper() for r in rows]
    if len(tickers) != len(set(tickers)):
        raise ValueError(f"duplicate tickers in holdings.yaml: {tickers}")
    for r, tk in zip(rows, tickers, strict=True):
        r["ticker"] = tk
    return doc


def cash_usd(doc: Mapping) -> float | None:
    """Uninvested cash declared at the top of holdings.yaml, or None when it is absent.

    Raises ValueError when the value is not a finite number or is negative.
    """
    raw = doc.get("cash_usd")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"cash_usd must be a number, got {raw!r}")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"cash_usd must be a finite non-negative number, got {raw!r}")
    return value


def positions_frame(doc: Mapping) -> pd.DataFrame:
    """Broker positions as a ticker-indexed frame, in the file's order.

    An all-cash account (no holdings) gives an empty frame with the same columns.
    """
    if not doc.get("holdings"):
        return pd.DataFrame(columns=POSITION_COLS, index=pd.Index([], name="ticker"))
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


def aligned_returns(closes: pd.DataFrame, window: int = TRADING_DAYS) -> pd.DataFrame:
    """Daily simple returns on the dates every column traded, the last `window` of them.

    `closes` is wide (rows = dates, columns = tickers). The youngest ticker sets how far
    back the common history reaches, so check the row count. Fact.
    """
    px = closes.sort_index().dropna(how="any")
    return px.pct_change().dropna(how="any").tail(window)


def portfolio_risk(
    returns: pd.DataFrame,
    weights: Mapping[str, float],
    trading_days: int = TRADING_DAYS,
    worst_window: int = 21,
) -> tuple[pd.DataFrame, dict]:
    """Risk of holding `weights`, rebalanced to them daily, over `returns`. Facts.

    Weights are rescaled to sum to 1. Per position (file order):
      weight             the rescaled weight
      ann_vol            annualised volatility of the position's daily returns
      risk_share         share of the portfolio's variance it contributes,
                         w_i (Cov w)_i / (w' Cov w); the column sums to 1, and a
                         negative value means it offsets the rest
      corr_to_portfolio  correlation of its daily returns with the portfolio's
    Summary: ann_vol, max_drawdown and worst_day of the replayed mix, the worst
    compounded `worst_window`-day return, and the window's dates and length.
    """
    tickers = list(weights)
    missing = [t for t in tickers if t not in returns.columns]
    if missing:
        raise KeyError(f"no returns for {missing}")
    w = pd.Series(weights, dtype=float)
    if w.sum() == 0:
        raise ValueError("weights sum to zero")
    w = w / w.sum()
    r = returns[tickers].dropna(how="any")
    cov = r.cov().to_numpy() * trading_days
    wv = w.to_numpy()
    port_var = float(wv @ cov @ wv)
    port = r @ w
    per = pd.DataFrame(index=pd.Index(tickers, name="ticker"))
    per["weight"] = w
    per["ann_vol"] = r.std() * np.sqrt(trading_days)
    per["risk_share"] = wv * (cov @ wv) / port_var if port_var > 0 else np.nan
    # a constant series (cash) has no correlation; skip it instead of dividing by zero
    per["corr_to_portfolio"] = [
        r[t].corr(port) if r[t].std() > 0 and port.std() > 0 else np.nan for t in tickers
    ]

    wealth = (1 + port).cumprod()
    rolling = (1 + port).rolling(worst_window).apply(np.prod, raw=True) - 1
    summary = {
        "start": r.index[0].strftime("%Y-%m-%d") if len(r) else None,
        "end": r.index[-1].strftime("%Y-%m-%d") if len(r) else None,
        "n_days": len(r),
        "ann_vol": float(np.sqrt(port_var)),
        "max_drawdown": float((wealth / wealth.cummax() - 1).min()) if len(r) else float("nan"),
        "worst_day": float(port.min()) if len(r) else float("nan"),
        f"worst_{worst_window}d": float(rolling.min()) if len(r) >= worst_window else float("nan"),
    }
    return per, summary


def parse_mix(text: str) -> dict[str, float]:
    """Weights from "SMH=30, SKYY=35%, IBB=0.35"-style text, keyed by upper-case ticker.

    A trailing % divides by 100; other numbers are taken as written and only their
    proportions matter (portfolio_risk rescales). `CASH` is a ticker like any other.
    Raises ValueError on a malformed pair, a duplicate, a non-positive weight, or a
    mix of fractions below 1 with numbers above 1 (decimals and percents mixed up).
    """
    out: dict[str, float] = {}
    for part in filter(None, (x.strip() for x in text.split(","))):
        ticker, sep, value = part.partition("=")
        ticker = ticker.strip().upper()
        if not sep or not ticker:
            raise ValueError(f"expected TICKER=WEIGHT, got {part!r}")
        value = value.strip()
        pct = value.endswith("%")
        try:
            w = float(value.rstrip("%")) / (100 if pct else 1)
        except ValueError:
            raise ValueError(f"weight of {ticker} is not a number: {value!r}") from None
        if w <= 0:
            raise ValueError(f"weight of {ticker} must be positive, got {value!r}")
        if ticker in out:
            raise ValueError(f"{ticker} appears twice")
        out[ticker] = w
    if not out:
        raise ValueError("empty mix")
    if any(w < 1 for w in out.values()) and any(w > 1 for w in out.values()):
        raise ValueError(f"mix blends fractions and whole numbers: {out}; use one unit")
    return out


def compare_mixes(
    returns: pd.DataFrame,
    mixes: Mapping[str, Mapping[str, float]],
    trading_days: int = TRADING_DAYS,
    worst_window: int = 21,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """`portfolio_risk` for several weight sets over the SAME returns window. Facts.

    `CASH` in a mix is a zero-return, zero-volatility position (no interest assumed).
    Returns a summary frame (one row per mix, in the order given) and each mix's
    per-position frame. `top_risk_ticker` / `top_risk_share` name the position with
    the largest share of that mix's variance — a measurement, not a verdict.
    """
    r = returns.copy()
    if any(CASH in m for m in mixes.values()):
        r[CASH] = 0.0
    rows, per_mix = [], {}
    for name, weights in mixes.items():
        per, summ = portfolio_risk(r, weights, trading_days, worst_window)
        top = per["risk_share"].idxmax() if per["risk_share"].notna().any() else None
        summ["top_risk_ticker"] = top
        summ["top_risk_share"] = float(per.loc[top, "risk_share"]) if top else float("nan")
        rows.append({"mix": name, **summ})
        per_mix[name] = per
    return pd.DataFrame(rows).set_index("mix"), per_mix


def _download_closes(tickers: list[str], period: str) -> pd.DataFrame:
    from datetime import datetime

    import yfinance as yf

    import analytics as ta

    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False)
    closes = raw["Close"]
    closes = closes.to_frame(tickers[0]) if isinstance(closes, pd.Series) else closes
    # during US hours today's bar is a live price, not a close
    return ta.drop_unfinished_bar(closes.dropna(how="all"), datetime.now(ta.NY_TZ))[0]


def _mix_report(mix_texts: list[str], include_current: bool, window: int, period: str) -> str:
    """Markdown comparing the user's weight sets (and, optionally, holdings.yaml's mix)."""
    mixes = {text: parse_mix(text) for text in mix_texts}
    doc = load_holdings() if include_current else None
    held = list(positions_frame(doc).index) if doc else []
    tickers = sorted({t for m in mixes.values() for t in m if t != CASH} | set(held))
    closes = _download_closes(tickers, period)
    missing = [t for t in tickers if t not in closes or closes[t].dropna().empty]
    if missing:
        raise SystemExit(f"no price history for {missing}")
    if doc:
        last = {t: float(closes[t].dropna().iloc[-1]) for t in held}
        marked = mark_to_prices(positions_frame(doc), last)
        current = (marked["weight_pct"] / 100).to_dict()
        mixes = {f"current (holdings.yaml {doc.get('as_of', '?')})": current, **mixes}
    rets = aligned_returns(closes[tickers], window)
    summary, per_mix = compare_mixes(rets, mixes)
    lines = [
        "# What-if: risk facts of weight sets you chose",
        "",
        f"Each mix replayed over the same {len(rets)} common trading days "
        f"({rets.index[0]:%Y-%m-%d} to {rets.index[-1]:%Y-%m-%d}), rebalanced daily. "
        "yfinance auto-adjusted closes; CASH earns nothing. The youngest fund sets the "
        "start. A replay of past returns, not a forecast; correlations rise in crises.",
        "",
        frame_md(summary),
        "",
    ]
    for name, per in per_mix.items():
        lines += [f"## {name}", "", frame_md(per), ""]
    lines += [
        "## Correlation of daily returns (same window)",
        "",
        frame_md(rets.corr(), digits=2),
        "",
        "Decimals: 0.12 = 12%. risk_share sums to 1. The weights are yours; nothing here "
        "suggests one.",
    ]
    return "\n".join(lines)


def _risk_report(window: int, period: str) -> str:
    """Markdown: positions at the last daily close, risk of the mix, correlations."""
    import yfinance as yf

    doc = load_holdings()
    broker = positions_frame(doc)
    raw = yf.download(
        list(broker.index), period=period, interval="1d", auto_adjust=True, progress=False
    )["Close"]
    closes = raw.to_frame(broker.index[0]) if isinstance(raw, pd.Series) else raw
    last = {t: float(closes[t].dropna().iloc[-1]) for t in broker.index}
    bar = {t: closes[t].dropna().index[-1].strftime("%Y-%m-%d") for t in broker.index}
    marked = mark_to_prices(broker, last)
    marked.insert(0, "bar_date", [bar[t] for t in marked.index])
    rets = aligned_returns(closes[list(broker.index)], window)
    per, summ = portfolio_risk(rets, (marked["weight_pct"] / 100).to_dict())
    t = totals(marked)
    lines = [
        f"# Holdings risk facts (holdings.yaml as_of {doc.get('as_of', '?')})",
        "",
        "Shares from config/holdings.yaml x the last yfinance daily close (auto-adjusted).",
        "Not the broker's figures; one source, not cross-checked.",
        "",
        frame_md(marked),
        "",
        f"Total {t['value_usd']:,.2f} USD vs cost {t['cost_usd']:,.2f} ({t['pnl_pct']:+.2f}%).",
        "",
        f"## Current mix replayed over {summ['n_days']} common trading days "
        f"({summ['start']} to {summ['end']}), rebalanced daily",
        "",
        frame_md(per),
        "",
        *(f"- {k}: {v:.4f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in summ.items()),
        "",
        "## Correlation of daily returns (same window)",
        "",
        frame_md(rets.corr(), digits=2),
        "",
        "Decimals: 0.12 = 12%. risk_share sums to 1. Facts only; no weights are suggested.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Risk facts for config/holdings.yaml, or for weight sets you give (network)."
    )
    p.add_argument("--window", type=int, default=TRADING_DAYS, help="trading days of returns")
    p.add_argument("--period", default="2y", help="yfinance history to download")
    p.add_argument(
        "--mix",
        action="append",
        default=[],
        help='weights to replay, e.g. "SMH=30,SKYY=35,IBB=35" (CASH allowed); repeat to compare',
    )
    p.add_argument(
        "--no-current", action="store_true", help="leave holdings.yaml out of a --mix comparison"
    )
    args = p.parse_args()
    if args.mix:
        print(_mix_report(args.mix, not args.no_current, args.window, args.period))
    else:
        print(_risk_report(args.window, args.period))
