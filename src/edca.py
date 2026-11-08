"""Enhanced dollar-cost averaging (EDCA): this month's amounts under the OWNER's rule,
and a DCA-vs-EDCA replay over history.

The rule (Dunham & Friesen 2012, "Building a Better Mousetrap", J. Wealth Mgmt):
each month invest `base`; if the asset's return over the PREVIOUS calendar month
was negative add `step`, if it was positive subtract `step` (never below `floor`,
never above `cap`). Base, step and the plan's weights are the owner's inputs —
nothing here picks them.

Replay conventions: an investment is made at the last close of each month, after
that month's return is known, so the amount for month t+1 uses month t's return.
`money_weighted_return` is the annualised IRR of the monthly contributions plus
the ending value. Backtests are not forecasts; thematic funds have short histories.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
from digest import frame_md  # noqa: E402


def month_end_closes(close: pd.Series) -> pd.Series:
    """Last close of each calendar month, indexed by that last trading day."""
    c = close.dropna()
    return c.groupby(c.index.to_period("M")).tail(1)


def monthly_returns(close: pd.Series) -> pd.Series:
    """Calendar-month returns from month-end closes, indexed by the month's last trading day."""
    return month_end_closes(close).pct_change().dropna()


def edca_amount(
    prev_return: float, base: float, step: float, floor: float = 0.0, cap: float | None = None
) -> float:
    """Dunham-Friesen step rule: base + step after a down month, base - step after an up one."""
    if base < 0 or step < 0:
        raise ValueError("base and step must be non-negative")
    if prev_return < 0:
        amount = base + step
    elif prev_return > 0:
        amount = base - step
    else:
        amount = base
    amount = max(amount, floor)
    return min(amount, cap) if cap is not None else amount


def plan_amounts(
    closes: Mapping[str, pd.Series],
    weights: Mapping[str, float],
    base_total: float,
    step_total: float,
    floor: float = 0.0,
    cap_multiple: float | None = None,
) -> pd.DataFrame:
    """This month's amount per ticker, from each one's last COMPLETED calendar month.

    Weights are rescaled to sum to 1; each ticker gets weight x base_total and
    weight x step_total. A month counts as completed when a later month has a bar,
    so a month still in progress is never used. `cap_multiple` caps each amount at
    that multiple of its base share. Facts from the owner's inputs.
    """
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    rows = []
    for t, wt in w.items():
        me = month_end_closes(closes[t])
        last_bar = closes[t].dropna().index[-1]
        if me.index[-1].to_period("M") == last_bar.to_period("M"):
            me = me.iloc[:-1]  # the current month has not finished
        if len(me) < 2:
            rows.append({"ticker": t, "error": "fewer_than_two_completed_months"})
            continue
        r = float(me.iloc[-1] / me.iloc[-2] - 1)
        base, step = wt * base_total, wt * step_total
        cap = base * cap_multiple if cap_multiple is not None else None
        rows.append(
            {
                "ticker": t,
                "weight": float(wt),
                "month": str(me.index[-1].to_period("M")),
                "month_return": r,
                "base": base,
                "amount": edca_amount(r, base, step, floor, cap),
            }
        )
    return pd.DataFrame(rows).set_index("ticker")


def _irr_annual(flows: np.ndarray) -> float:
    """Annualised IRR of monthly cash flows (negative = money in), by bisection."""

    def npv(rate: float) -> float:
        t = np.arange(len(flows))
        return float(np.sum(flows / (1 + rate) ** t))

    lo, hi = -0.99, 1.0
    if npv(lo) * npv(hi) > 0:
        return float("nan")
    for _ in range(200):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (1 + (lo + hi) / 2) ** 12 - 1


def replay(
    close: pd.Series, base: float, step: float, floor: float = 0.0, cap: float | None = None
) -> pd.DataFrame:
    """DCA vs EDCA over a close series: invested, ending value, money-weighted return.

    Both buy at each month-end close from the second month on (the first month has
    no prior return for EDCA, so DCA starts with it for a like-for-like window).
    """
    me = month_end_closes(close)
    if len(me) < 3:
        raise ValueError("need at least three month-ends")
    rets = me.pct_change()
    last = float(close.dropna().iloc[-1])
    out = {}
    for name in ("dca", "edca"):
        amounts = []
        for i in range(1, len(me)):
            if name == "dca":
                amounts.append(base)
            else:
                amounts.append(edca_amount(float(rets.iloc[i]), base, step, floor, cap))
        amounts = np.asarray(amounts)
        units = amounts / me.iloc[1:].to_numpy()
        value = float(units.sum() * last)
        flows = np.append(-amounts, 0.0)
        flows[-1] += value
        out[name] = {
            "months": len(amounts),
            "invested": float(amounts.sum()),
            "ending_value": value,
            "value_per_dollar": value / amounts.sum() if amounts.sum() else float("nan"),
            "money_weighted_return": _irr_annual(flows),
            "start": me.index[1].strftime("%Y-%m-%d"),
            "end": close.dropna().index[-1].strftime("%Y-%m-%d"),
        }
    return pd.DataFrame(out).T


if __name__ == "__main__":
    import argparse

    import collect
    import holdings

    p = argparse.ArgumentParser(description="EDCA amounts for this month under YOUR rule.")
    p.add_argument("--plan", required=True, help='your weights, e.g. "IBB=35,SKYY=35,SMH=30"')
    p.add_argument("--base", type=float, required=True, help="total monthly base amount")
    p.add_argument("--step", type=float, required=True, help="total monthly step (+/-)")
    p.add_argument("--floor", type=float, default=0.0, help="per-ticker minimum amount")
    p.add_argument("--cap-multiple", type=float, default=None, help="per-ticker cap, x its base")
    p.add_argument("--replay", action="store_true", help="also replay DCA vs EDCA per ticker")
    p.add_argument("--period", default="10y", help="history for --replay")
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    args = p.parse_args()

    weights = holdings.parse_mix(args.plan)
    weights.pop(holdings.CASH, None)
    px = collect._download(sorted(weights), args.period if args.replay else "1y")
    closes = {t: ta.as_of(px[t]["Close"].dropna(), args.as_of) for t in weights}
    amounts = plan_amounts(closes, weights, args.base, args.step, args.floor, args.cap_multiple)
    lines = [
        f"# EDCA amounts (your rule: base {args.base:g}, step {args.step:g}, plan {args.plan})",
        "",
        "Each ticker's last COMPLETED calendar month decides its amount: down month -> "
        "base + step, up month -> base - step (floor/cap applied). Returns are decimals.",
        "",
        frame_md(amounts),
        "",
        f"Total this month: {amounts['amount'].sum():,.2f} (base total {args.base:,.2f}).",
    ]
    if args.replay:
        w = pd.Series(weights) / sum(weights.values())
        for t in weights:
            rp = replay(closes[t], w[t] * args.base, w[t] * args.step, args.floor)
            lines += ["", f"## Replay {t}: DCA vs EDCA (month-end buys)", "", frame_md(rp)]
        lines += [
            "",
            "A replay of the past under fixed rules, not a forecast. EDCA invests a different "
            "total than DCA, so compare money_weighted_return and value_per_dollar, not value.",
        ]
    print("\n".join(lines))
