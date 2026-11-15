"""Multi-start replay of the owner's EDCA cycle: DCA vs EDCA vs EDCA + take profit + deploy.

Evidence about the owner's levels, never a tuner: the levels come from config/edca.yaml
and nothing here searches for better ones.

Cash model (the design of 2026-11-15): every variant receives the same `base` each month
into one cash pool. DCA buys `base`; EDCA buys base +/- step from the cash it has (never
below zero: a base + step month with too little cash buys what is there); the cycle adds,
on the month-end signal of `edca_rules`, a take-profit sale (and no buy that month) or a
deploy of part of the pool. The pool earns 0%, or the fed funds rate (DFF) when given.
Decisions use the month-end close; trades fill at the next trading day's close, less a
cost per side. Every variant starts with no cash: the owner's `reserve_start_usd` is left
out, because the replay compares rules, not a lump sum. The past under fixed rules, not a
forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import edca
import edca_rules
from digest import frame_md

VARIANTS = ("dca", "edca", "cycle")


def episodes(mask: pd.Series, gap: int = 21) -> int:
    """How many separate runs of True: runs whose positions are at most `gap` rows apart
    count as one, so a condition that flickers inside one episode is counted once."""
    pos = np.flatnonzero(mask.to_numpy(dtype=bool))
    if len(pos) == 0:
        return 0
    return int(1 + np.sum(np.diff(pos) > gap))


def month_table(close: pd.Series, sma_window: int = 200, high_window: int = 252) -> pd.DataFrame:
    """One row per completed month-end with a next trading day and `sma_window` bars:
    the fill (next trading day's close), the month's return, and the same `ext` and
    `drawdown` that `edca_rules.month_end_signal` gives on data cut at that day."""
    c = close.dropna()
    sma = c.rolling(sma_window).mean()
    high = c.rolling(high_window, min_periods=1).max()
    me = edca_rules.month_end_closes(c)
    me = me[me.index.to_period("M") < c.index[-1].to_period("M")]  # last month unfinished
    pos = c.index.get_indexer(me.index)
    nxt = c.index[pos + 1]
    table = pd.DataFrame(
        {
            "exec_date": nxt,
            "exec_price": c.loc[nxt].to_numpy(),
            "month_return": me.pct_change().to_numpy(),
            "ext": (me / sma.loc[me.index] - 1).to_numpy(),
            "drawdown": (me / high.loc[me.index] - 1).to_numpy(),
        },
        index=me.index,
    )
    return table.dropna(subset=["month_return", "ext"])


def simulate(
    table: pd.DataFrame,
    variant: str,
    base: float,
    step: float,
    tp: edca.TakeProfit | None,
    deploy: edca.Deploy | None,
    cost: float,
    cash_rate: pd.Series | None,
) -> tuple[float, float]:
    """(terminal wealth, share of it in cash) of one variant over the table's months."""
    shares, cash = 0.0, 0.0
    for d, r in zip(table.index, table.itertuples(index=False), strict=True):
        rate = 0.0 if cash_rate is None else float(np.nan_to_num(cash_rate.asof(d)))
        cash = cash * (1 + rate / 12) + base
        price = float(r.exec_price)
        buy = base if variant == "dca" else edca.edca_amount(float(r.month_return), base, step)
        if variant == "cycle":
            if tp is not None and r.ext > tp.level and shares > 0:
                sold = shares * tp.sell_fraction
                shares -= sold
                cash += sold * price * (1 - cost)
                buy = 0.0
            elif deploy is not None and r.drawdown <= -deploy.level:
                buy += deploy.fraction * max(cash - buy, 0.0)
        buy = min(buy, cash)
        shares += buy * (1 - cost) / price
        cash -= buy
    wealth = shares * float(table["exec_price"].iloc[-1]) + cash
    return wealth, (cash / wealth if wealth else 0.0)


def _window_stats(rel: list[float], cash_share: list[float]) -> dict:
    a = np.asarray(rel)
    return {
        "starts": len(a),
        "median_vs_dca": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p90": float(np.percentile(a, 90)),
        "win_rate": float(np.mean(a > 0)),
        "cash_share_end": float(np.median(cash_share)),
        "status": "ok",
    }


def cycle_replay(
    close: pd.Series,
    base: float,
    step: float,
    tp: edca.TakeProfit | None,
    deploy: edca.Deploy | None,
    horizons: tuple[int, ...] = (36, 60),
    cost: float = edca.FEE_PER_SIDE,
    cash_rate: pd.Series | None = None,
) -> pd.DataFrame:
    """Every start month, every horizon: each variant's terminal wealth against DCA's
    (`wealth / dca_wealth - 1`). A horizon longer than the history is 'insufficient'."""
    table = month_table(close)
    variants = [v for v in VARIANTS if v != "cycle" or tp is not None or deploy is not None]
    rates = [("0%", None)] + ([("DFF", cash_rate)] if cash_rate is not None else [])
    out = []
    for label, rate in rates:
        for h in horizons:
            if len(table) < h:
                for v in variants:
                    out.append({"variant": v, "horizon": h, "cash": label, "starts": 0,
                                "median_vs_dca": np.nan, "p10": np.nan, "p90": np.nan,
                                "win_rate": np.nan, "cash_share_end": np.nan,
                                "status": "insufficient"})  # fmt: skip
                continue
            rel: dict[str, list[float]] = {v: [] for v in variants}
            share: dict[str, list[float]] = {v: [] for v in variants}
            for s in range(len(table) - h + 1):
                sub = table.iloc[s : s + h]
                dca_wealth = simulate(sub, "dca", base, step, tp, deploy, cost, rate)[0]
                for v in variants:
                    w, cs = simulate(sub, v, base, step, tp, deploy, cost, rate)
                    rel[v].append(w / dca_wealth - 1)
                    share[v].append(cs)
            for v in variants:
                out.append({"variant": v, "horizon": h, "cash": label,
                            **_window_stats(rel[v], share[v])})  # fmt: skip
    return pd.DataFrame(out)


def cycle_replay_md(
    name: str,
    close: pd.Series,
    table: pd.DataFrame,
    tp: edca.TakeProfit | None,
    deploy: edca.Deploy | None,
) -> str:
    """The replay table with how often each of the owner's conditions has happened."""
    c = close.dropna()
    span = f"{c.index[0]:%Y-%m-%d}–{c.index[-1]:%Y-%m-%d}"
    L = [f"## Replay รอบซื้อ-ขาย {name}", "", frame_md(table, digits=3), ""]
    counts = []
    if tp is not None:
        ext = c / c.rolling(200).mean() - 1
        n = episodes(ext > tp.level)
        counts.append(n)
        L.append(f"- take_profit เกิด {n} ครั้ง (episode) ใน {span}")
    if deploy is not None:
        dd = c / c.rolling(252, min_periods=1).max() - 1
        n = episodes(dd <= -deploy.level)
        counts.append(n)
        L.append(f"- deploy เกิด {n} ครั้ง (episode) ใน {span}")
    if any(n < 3 for n in counts):
        L.append("- หลักฐานไม่พอ: เงื่อนไขเกิดน้อยกว่า 3 ครั้ง")
    L.append(
        "- replay เริ่มเงินสด 0 ทุกแบบ (ไม่รวม reserve_start_usd) และเป็นอดีต ไม่ใช่การพยากรณ์; ไม่ใช้ปรับระดับ"
    )
    return "\n".join(L)
