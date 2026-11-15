"""Enhanced dollar-cost averaging (EDCA): the owner's monthly plan, recomputed every month.

The rule (Dunham & Friesen 2012, "Building a Better Mousetrap", J. Wealth Mgmt):
each month invest `base`; if the asset's return over the PREVIOUS calendar month
was negative add `step`, if it was positive subtract `step` (never below `floor`,
never above `cap`). Base, step and the plan's weights are the owner's inputs —
nothing here picks them.

The monthly system (`make edca`, no arguments):
  config/edca.yaml       the owner's plan: `monthly_range: [least, most]` (or base and
                         step) in their own `currency`, the funds and weights (or
                         none: follow config/target.yaml), what to do with a fund the
                         review blocks, and `confirmed` (false = not the owner's yet)
  --budget N             what the owner has this month: a rule total above it is
                         scaled down, every fund by the same factor
  the review             `make review` runs first; a fund is bought this month only
                         when its row there is HOLD or ADD. WAIT / SELL / FROZEN /
                         TRIM / not in the review -> its amount is held back as cash
                         (`on_blocked: hold`) or bought anyway (`on_blocked: buy`)
  take_profit / deploy   optional, the owner's numbers (`edca_rules.py` decides, on the
                         last completed month-end close): a fund more than `level`
                         above its SMA200 sells `sell_fraction` of the shares held
                         (holdings.yaml) and buys nothing that month, both going to a
                         USD buy-back reserve; a fund `level` below its 252-day high
                         spends `fraction` of what is left of the reserve
  data/edca.md           this month's amounts, what was held back and why, the closes
                         that would trigger the cycle, and the reserve before / after
  analysis/edca/ledger.csv  one block per buy month, one row per fund and `kind`
                         (buy / take_profit / deploy) with `reserve_flow_usd` and
                         `reserve_usd`. A rerun in the same month rewrites the block,
                         keeps what the owner typed in `actual_usd` and `note`, and
                         keeps any row they filled; a new month is appended. The
                         reserve counts `actual_usd` first (`reserve_balance`).
                         Written only once the plan is `confirmed: true`.

Each month is computed afresh from that month's data: the last COMPLETED calendar
month's return and signal of each fund, and that day's review. Nothing is carried
over except the ledger, which records the reserve.

`--plan A=1,B=1 --base 300 --step 150` is the one-off calculator (no config, no
review, no ledger); `--replay` adds a DCA-vs-EDCA replay per fund and the multi-start
replay of the owner's take-profit / deploy levels (`edca_replay.py`, also on
`replay_proxy`; `--cost` per side).

Replay conventions: an investment is made at the last close of each month, after
that month's return is known, so the amount for month t+1 uses month t's return.
`money_weighted_return` is the annualised IRR of the monthly contributions plus
the ending value. Backtests are not forecasts; thematic funds have short histories.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import edca_rules  # noqa: E402
from digest import frame_md  # noqa: E402
from edca_rules import month_end_closes  # noqa: E402

PLAN_PATH = _ROOT / "config" / "edca.yaml"
LEDGER_PATH = _ROOT / "analysis" / "edca" / "ledger.csv"
BLOCKED_POLICIES = ("hold", "buy")
BUY_ACTIONS = ("HOLD", "ADD")  # review actions under which this month's amount is invested
_PLAN_KEYS = {
    "confirmed", "currency", "monthly_range", "base", "step", "floor", "base_usd", "step_usd",
    "floor_usd", "cap_multiple", "on_blocked", "funds", "note",
    "reserve_start_usd", "take_profit", "deploy", "replay_proxy",
}  # fmt: skip
# computed each run, then the two columns only the owner fills in
LEDGER_COLS = [
    "buy_month", "computed_on", "ticker", "kind", "weight", "signal_month", "signal_return",
    "currency", "base", "rule_amount", "status", "invest_now", "held_back", "fx_per_usd", "price",
    "est_shares", "reserve_flow_usd", "reserve_usd", "actual_usd", "note",
]  # fmt: skip
OWNER_COLS = ["actual_usd", "note"]
KINDS = ("buy", "to_reserve", "take_profit", "deploy")  # one ledger row per fund, month, kind
# which way each kind moves the buy-back reserve: the direction lives in the kind, so a
# row the owner filled keeps counting even when a rerun recomputes its flow to 0
RESERVE_SIGN = {"to_reserve": 1.0, "take_profit": 1.0, "deploy": -1.0}
CYCLE_KINDS = tuple(RESERVE_SIGN)
FEE_PER_SIDE = 0.0015  # estimated broker cost per trade, as a share of the amount
LEDGER_DIGITS = {
    "weight": 4, "signal_return": 6, "base": 2, "rule_amount": 2, "invest_now": 2,
    "held_back": 2, "fx_per_usd": 4, "price": 4, "est_shares": 4, "reserve_flow_usd": 2,
    "reserve_usd": 2,
}  # fmt: skip
_KEY = ["buy_month", "ticker", "kind"]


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
    month_in_progress: pd.Period | None = None,
) -> pd.DataFrame:
    """This month's amount per ticker, from each one's last COMPLETED calendar month.

    Weights are rescaled to sum to 1; each ticker gets weight x base_total and
    weight x step_total. A month counts as completed when a later month has a bar,
    so a month still in progress is never used; `month_in_progress` (the calendar
    month of the run) also completes a month that has ended before the next one has
    traded. `cap_multiple` caps each amount at that multiple of its base share.
    Facts from the owner's inputs.
    """
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    rows = []
    for t, wt in w.items():
        me = month_end_closes(closes[t])
        current = closes[t].dropna().index[-1].to_period("M")
        if month_in_progress is not None:
            current = max(current, month_in_progress)
        me = me[me.index.to_period("M") < current]  # the current month has not finished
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


@dataclass(frozen=True)
class TakeProfit:
    """Sell `sell_fraction` of the shares held when the month-end close is more than
    `level` above its SMA200 (0.5 = 50%). The owner's numbers."""

    level: float
    sell_fraction: float
    when: str = "close_above_sma200_pct"


@dataclass(frozen=True)
class Deploy:
    """Spend `fraction` of what is left in the reserve when the month-end close is
    `level` or more below its 252-day high (0.35 = 35%). The owner's numbers."""

    level: float
    fraction: float
    when: str = "drawdown_from_high_pct"


@dataclass(frozen=True)
class EdcaPlan:
    base: float
    step: float
    floor: float = 0.0
    currency: str = "USD"  # the currency the owner's amounts are in
    cap_multiple: float | None = None
    on_blocked: str = "hold"
    confirmed: bool = False
    funds: dict[str, float] | None = None  # None = follow config/target.yaml
    reserve_start_usd: float | None = None  # the owner's starting buy-back reserve
    take_profit: TakeProfit | None = None  # None = never sell
    deploy: Deploy | None = None  # None = never spend the reserve
    replay_proxy: str | None = None  # a longer-history fund for --replay


def _amount(v: object, key: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or v < 0:
        raise ValueError(f"{key} must be a number >= 0, got {v!r}")
    return float(v)


def _plan_amounts(doc: dict) -> tuple[float, float, float]:
    """(base, step, floor) from `monthly_range: [least, most]` or from base / step.

    The range is the same rule said the way the owner thinks of it: an all-up month
    invests the least, an all-down month the most, so base is the middle and step
    half the width. `base_usd` / `step_usd` / `floor_usd` are the older spellings.
    """
    values = {}
    for name in ("base", "step", "floor"):
        new, old = doc.get(name), doc.get(f"{name}_usd")
        if new is not None and old is not None:
            raise ValueError(f"give {name} or {name}_usd, not both")
        values[name] = new if new is not None else old
    rng = doc.get("monthly_range")
    if rng is not None:
        if values["base"] is not None or values["step"] is not None:
            raise ValueError("give monthly_range or base / step, not both")
        if not isinstance(rng, list) or len(rng) != 2:
            raise ValueError(f"monthly_range must be [least, most], got {rng!r}")
        low, high = (_amount(x, "monthly_range") for x in rng)
        if low > high:
            raise ValueError(f"monthly_range: least {low} is above most {high}")
        values["base"], values["step"] = (low + high) / 2, (high - low) / 2
    if values["base"] is None or values["step"] is None:
        raise ValueError("the plan needs monthly_range, or base and step")
    base, step = _amount(values["base"], "base"), _amount(values["step"], "step")
    if step > base:
        raise ValueError(f"step {step} is above base {base}: an up month would go below zero")
    floor = 0.0 if values["floor"] is None else _amount(values["floor"], "floor")
    return base, step, floor


def _block_numbers(doc: dict, name: str, keys: tuple[str, ...], when: str) -> dict | None:
    """A cycle block's numbers, or None when it is absent or every number is blank.

    Some numbers and not others is an error naming what is missing: a half-set rule
    must not run on a guess."""
    block = doc.get(name)
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f"{name} must be a mapping, got {block!r}")
    unknown = set(block) - {"when", *keys}
    if unknown:
        raise ValueError(f"unknown key(s) in {name}: {sorted(unknown)}")
    if block.get("when", when) != when:
        raise ValueError(f"{name}.when must be {when!r}, got {block.get('when')!r}")
    given = {k: block.get(k) for k in keys if block.get(k) is not None}
    if not given:
        return None
    missing = [k for k in keys if k not in given]
    if missing:
        raise ValueError(f"{name} is missing {missing}: fill in every number or none")
    for k, v in given.items():
        if isinstance(v, bool) or not isinstance(v, int | float) or v <= 0:
            raise ValueError(f"{name}.{k} must be a number > 0, got {v!r}")
    return {k: float(v) for k, v in given.items()}


def _fraction(name: str, key: str, value: float) -> float:
    if value > 1:
        raise ValueError(f"{name}.{key} is a fraction in (0, 1] (0.5 = 50%), got {value:g}")
    return value


def _take_profit(doc: dict) -> TakeProfit | None:
    n = _block_numbers(doc, "take_profit", ("level", "sell_fraction"), "close_above_sma200_pct")
    if n is None:
        return None
    return TakeProfit(n["level"], _fraction("take_profit", "sell_fraction", n["sell_fraction"]))


def _deploy(doc: dict) -> Deploy | None:
    n = _block_numbers(doc, "deploy", ("level", "fraction"), "drawdown_from_high_pct")
    if n is None:
        return None
    return Deploy(
        _fraction("deploy", "level", n["level"]), _fraction("deploy", "fraction", n["fraction"])
    )


def _cycle_fields(doc: dict) -> dict:
    """The take-profit / reserve part of the plan (all optional)."""
    start = doc.get("reserve_start_usd")
    proxy = doc.get("replay_proxy")
    return {
        "reserve_start_usd": None if start is None else _amount(start, "reserve_start_usd"),
        "take_profit": _take_profit(doc),
        "deploy": _deploy(doc),
        "replay_proxy": None if proxy in (None, "") else str(proxy).strip().upper(),
    }


def load_plan(path: Path | str | None = None) -> EdcaPlan:
    """Parse the owner's EDCA plan. Raises ValueError on anything malformed."""
    doc = yaml.safe_load(Path(path or PLAN_PATH).read_text()) or {}
    if not isinstance(doc, dict):
        raise ValueError("the EDCA plan must be a mapping")
    unknown = set(doc) - _PLAN_KEYS
    if unknown:
        raise ValueError(f"unknown key(s) in the EDCA plan: {sorted(unknown)}")
    policy = doc.get("on_blocked", "hold")
    if policy not in BLOCKED_POLICIES:
        raise ValueError(f"on_blocked must be one of {BLOCKED_POLICIES}, got {policy!r}")
    cap = doc.get("cap_multiple")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int | float) or cap <= 0):
        raise ValueError(f"cap_multiple must be a number > 0, got {cap!r}")
    funds = None
    if doc.get("funds") is not None:
        funds = {}
        for row in doc["funds"]:
            ticker = str(row.get("ticker", "")).strip().upper()
            weight = row.get("weight")
            if not ticker or ticker == "CASH":
                raise ValueError(f"a fund needs a ticker other than CASH, got {row!r}")
            if isinstance(weight, bool) or not isinstance(weight, int | float) or weight <= 0:
                raise ValueError(f"{ticker}: weight must be a number > 0, got {weight!r}")
            if ticker in funds:
                raise ValueError(f"{ticker} is listed twice")
            funds[ticker] = float(weight)
    currency = str(doc.get("currency", "USD")).strip().upper()
    if len(currency) != 3 or not currency.isalpha():
        raise ValueError(f"currency must be a 3-letter code such as USD or THB, got {currency!r}")
    base, step, floor = _plan_amounts(doc)
    return EdcaPlan(
        base=base,
        step=step,
        floor=floor,
        currency=currency,
        cap_multiple=None if cap is None else float(cap),
        on_blocked=policy,
        confirmed=doc.get("confirmed") is True,
        funds=funds,
        **_cycle_fields(doc),
    )


def plan_weights(plan: EdcaPlan, target_weights: Mapping[str, float]) -> dict[str, float]:
    """The plan's own funds, or the non-frozen targets of target.yaml when it lists none."""
    weights = dict(plan.funds) if plan.funds is not None else dict(target_weights)
    if not weights:
        raise ValueError("the EDCA plan has no funds and target.yaml has no weighted targets")
    return weights


def buy_status(review_rows: Mapping[str, Mapping] | None, ticker: str) -> tuple[bool, str]:
    """(buy this month?, why) from the review's decision sheet: only HOLD and ADD buy.

    The review already applied the owner's gates, wait_for and exit_if; EDCA follows
    it rather than judging again. No review, or no row for the fund, never buys.
    """
    if review_rows is None:
        return False, "no review to follow"
    row = review_rows.get(ticker)
    if row is None:
        return False, "not in the review: neither held nor targeted"
    action = str(row.get("action", ""))
    if action in BUY_ACTIONS:
        return True, "ok"
    why = str(row.get("why") or "") or ("above its target" if action == "TRIM" else "")
    return False, f"{action}: {why}" if why else action


def monthly_plan(
    plan: EdcaPlan,
    weights: Mapping[str, float],
    closes: Mapping[str, pd.Series],
    review_rows: Mapping[str, Mapping] | None,
    today: str | None = None,
    fx_per_usd: float | None = 1.0,
    budget: float | None = None,
    shares: Mapping[str, float] | None = None,
    reserve_before_usd: float = 0.0,
    recorded: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """This month's EDCA table: per fund a `buy` row, then `take_profit` / `deploy` rows
    when the owner's cycle blocks are set and their month-end condition holds.

    `today` (YYYY-MM-DD) names the month being bought for; without it the month of
    the last bar is used. Amounts are in the plan's currency; `fx_per_usd` (units of
    it per 1 USD) only turns `invest_now` into `est_shares`; None (no rate) leaves
    `est_shares` blank rather than guessing one. `budget` is what the owner has this
    month: when the rule asks for more, every fund's buy is scaled down by the same
    factor (a budget of 0 invests nothing); it never adds money and never cuts a deploy.
    `shares` are the shares held per fund (missing = 0: nothing to sell);
    `reserve_before_usd` is the buy-back reserve before this month.

    rule_amount   base +/- step from the fund's last completed calendar month
    status        "ok", or why the review keeps the fund from being bought, or the cycle
    invest_now    rule_amount when bought, else 0 (deploy: the reserve spent, in currency)
    held_back     rule_amount kept as cash because the review blocks the fund
    price / est_shares   the last close and shares bought (sold: negative)
    reserve_flow_usd / reserve_usd   the row's change to the reserve and the balance after
    The index is the ticker, repeated when a fund has cycle rows (its buy row first).
    """
    buy_month = max(closes[t].dropna().index[-1] for t in weights).to_period("M")
    if today is not None:
        buy_month = max(buy_month, pd.Period(today, "M"))
    amounts = plan_amounts(
        closes, weights, plan.base, plan.step, plan.floor, plan.cap_multiple, buy_month
    )
    w = pd.Series(weights, dtype=float)
    w = w / w.sum()
    asked = float(amounts["amount"].sum()) if "amount" in amounts else 0.0
    scale = budget / asked if budget is not None and asked > budget >= 0 else 1.0
    fx = float("nan") if fx_per_usd is None else float(fx_per_usd)
    done = _recorded_kinds(recorded)
    # what the owner already recorded this month is in the reserve before any new row
    reserve = float(reserve_before_usd) + _recorded_flow(recorded)
    rows: list[dict] = []
    for t in weights:
        price = float(closes[t].dropna().iloc[-1])
        reviewed = buy_status(review_rows, t)
        row = _buy_row(plan, t, amounts.loc[t], float(w[t]), str(buy_month), fx, price, scale)
        _apply_review(plan, row, amounts.loc[t], reviewed)
        signal = edca_rules.month_end_signal(closes[t], buy_month)
        held = float((shares or {}).get(t, 0.0))
        fund_rows, reserve = _cycle_rows(
            plan, row, signal, held, reserve, reviewed, done.get(t, frozenset())
        )
        rows += fund_rows
    cols = [c for c in LEDGER_COLS if c not in ("computed_on", *OWNER_COLS)]
    return pd.DataFrame(rows)[cols].set_index("ticker")


def _recorded_kinds(recorded: pd.DataFrame | None) -> dict[str, frozenset[str]]:
    """Per fund, the cycle kinds the owner filled this month."""
    if recorded is None or recorded.empty:
        return {}
    rec = recorded[recorded["kind"].isin(CYCLE_KINDS)]
    return {str(t): frozenset(g["kind"]) for t, g in rec.groupby("ticker")}


def _recorded_flow(recorded: pd.DataFrame | None) -> float:
    """This month's owner-filled reserve moves, signed by kind."""
    if recorded is None or recorded.empty:
        return 0.0
    rec = recorded[recorded["kind"].isin(CYCLE_KINDS)]
    actual, _ = usd_values(rec["actual_usd"])
    return float((rec["kind"].map(RESERVE_SIGN) * actual.abs()).fillna(0.0).sum())


def recorded_this_month(ledger: pd.DataFrame, month: str) -> pd.DataFrame:
    """The cycle rows of `month` the owner has filled (a readable `actual_usd`)."""
    if ledger.empty:
        return ledger
    actual, _ = usd_values(ledger["actual_usd"])
    keep = (ledger["buy_month"].astype(str) == month) & ledger["kind"].isin(CYCLE_KINDS)
    return ledger[keep & actual.notna()]


def _est_shares(amount: float, fx: float, price: float) -> float:
    known = fx > 0 and price > 0  # False for a missing rate (NaN): no guess
    return amount / fx / price if known else float("nan")


def _buy_row(
    plan: EdcaPlan, t: str, r: pd.Series, weight: float, month: str, fx: float, price: float,
    scale: float,
) -> dict:  # fmt: skip
    """The fund's Dunham-Friesen row before the review and the cycle touch it."""
    error = r.get("error")
    return {
        "ticker": t,
        "buy_month": month,
        "kind": "buy",
        "signal_month": r.get("month"),
        "signal_return": r.get("month_return"),
        "weight": weight,
        "currency": plan.currency,
        "base": weight * plan.base,
        "rule_amount": 0.0 if isinstance(error, str) else float(r["amount"]) * scale,
        "status": f"no signal: {error}" if isinstance(error, str) else "ok",
        "invest_now": 0.0,
        "held_back": 0.0,
        "fx_per_usd": fx,
        "price": price,
        "est_shares": 0.0,
        "reserve_flow_usd": 0.0,
        "reserve_usd": float("nan"),
    }


def _apply_review(plan: EdcaPlan, row: dict, r: pd.Series, reviewed: tuple[bool, str]) -> None:
    """The review decides whether the rule's amount is bought or held back."""
    if not isinstance(r.get("error"), str):
        buy, why = reviewed
        if buy:
            row.update(status="ok", invest_now=row["rule_amount"])
        elif plan.on_blocked == "buy":
            row.update(status=f"review ignored ({why})", invest_now=row["rule_amount"])
        else:
            row.update(status=why, held_back=row["rule_amount"])
    row["est_shares"] = _est_shares(row["invest_now"], row["fx_per_usd"], row["price"])


def _cycle_row(buy: dict, kind: str, status: str, **values: float) -> dict:
    row = {**buy, "kind": kind, "status": status, "rule_amount": 0.0, "invest_now": 0.0}
    row.update({"held_back": 0.0, "est_shares": 0.0, "reserve_flow_usd": 0.0})
    row.update(values)
    return row


def _cycle_rows(
    plan: EdcaPlan,
    buy: dict,
    signal: edca_rules.MonthEndSignal,
    shares: float,
    reserve: float,
    reviewed: tuple[bool, str],
    recorded: frozenset[str] = frozenset(),
) -> tuple[list[dict], float]:
    """The buy row plus this month's take-profit or deploy row, and the reserve after.

    Take profit sells part of the holding and sends the month's buy to the reserve
    (nothing is bought while it is being sold); deploy, only in a month that sold
    nothing, spends part of the reserve. A fund without a signal keeps its buy alone.
    `recorded` are the cycle kinds the owner already filled for this fund this month:
    that month's decision is taken, so nothing is sold or spent again."""
    tp, dep = plan.take_profit, plan.deploy
    if recorded:
        return _recorded_month(buy, reserve, recorded)
    if tp is None and dep is None:
        buy["reserve_usd"] = reserve
        return [buy], reserve
    if signal.error is not None:
        buy.update(status=f"{buy['status']} (cycle skipped: {signal.error})", reserve_usd=reserve)
        return [buy], reserve
    rows = [buy]
    if tp is not None and edca_rules.take_profit_fires(signal, tp.level):
        if shares > 0:
            reserve = _pause_buy_to_reserve(buy, reserve)
            sold = tp.sell_fraction * shares
            proceeds = sold * buy["price"] * (1 - FEE_PER_SIDE)
            reserve += proceeds
            why = f"take profit: close/SMA200 − 1 = {signal.ext:.1%} > {tp.level:.0%}"
            row = _cycle_row(buy, "take_profit", why, est_shares=-sold, reserve_usd=reserve)
            return [*rows, {**row, "reserve_flow_usd": proceeds}], reserve
        why = "take-profit signal, 0 shares held: nothing sold"
        rows.append(_cycle_row(buy, "take_profit", why, reserve_usd=reserve))
    buy["reserve_usd"] = reserve
    if dep is not None and edca_rules.deploy_fires(signal, dep.level):
        row, reserve = _deploy_row(plan, buy, signal, dep, reserve, reviewed)
        rows.append(row)
    return rows, reserve


def _recorded_month(
    buy: dict, reserve: float, recorded: frozenset[str]
) -> tuple[list[dict], float]:
    """A rerun after the owner acted: a recorded sale keeps the month's buy paused (sent
    to the reserve unless that is recorded too); a recorded deploy leaves the buy as is."""
    if "take_profit" in recorded or "to_reserve" in recorded:
        if "to_reserve" in recorded:
            status = "recorded: take-profit month, buy already sent to the reserve"
            buy.update(invest_now=0.0, held_back=0.0, est_shares=0.0, status=status)
            buy["reserve_usd"] = reserve
            return [buy], reserve
        reserve = _pause_buy_to_reserve(buy, reserve)
        return [buy], reserve
    buy["reserve_usd"] = reserve
    return [buy], reserve


def _pause_buy_to_reserve(buy: dict, reserve: float) -> float:
    """A take-profit month buys nothing: the month's amount goes to the reserve in USD,
    or stays held back as cash when there is no exchange rate to convert it."""
    amount, fx = buy["rule_amount"], buy["fx_per_usd"]
    buy.update(kind="to_reserve", invest_now=0.0, held_back=0.0, est_shares=0.0)
    if fx > 0:
        buy.update(status="to reserve: take-profit month", reserve_flow_usd=amount / fx)
        reserve += amount / fx
    else:
        buy.update(status="take-profit month; no exchange rate: held back", held_back=amount)
    buy["reserve_usd"] = reserve
    return reserve


def _deploy_row(
    plan: EdcaPlan,
    buy: dict,
    signal: edca_rules.MonthEndSignal,
    dep: Deploy,
    reserve: float,
    reviewed: tuple[bool, str],
) -> tuple[dict, float]:
    """Spend `dep.fraction` of the reserve, unless the review blocks the fund under
    `on_blocked: hold` (a deploy is a buy and follows the same policy)."""
    buyable, why = reviewed
    if not buyable and plan.on_blocked != "buy":
        status = f"deploy signal; review blocks: {why}"
        return _cycle_row(buy, "deploy", status, reserve_usd=reserve), reserve
    usd = edca_rules.deploy_amount_usd(reserve, dep.fraction)
    if usd <= 0:
        return _cycle_row(
            buy, "deploy", "deploy signal, reserve empty", reserve_usd=reserve
        ), reserve
    reserve -= usd
    fx, price = buy["fx_per_usd"], buy["price"]
    status = f"deploy: drawdown {signal.drawdown:.1%} ≤ −{dep.level:.0%}"
    if not buyable:  # on_blocked: buy spends the reserve against the review
        status += f" — review ignored ({why})"
    row = _cycle_row(
        buy, "deploy", status, invest_now=usd * fx if fx > 0 else float("nan"),
        est_shares=usd / price if price > 0 else float("nan"), reserve_flow_usd=-usd,
        reserve_usd=reserve,
    )  # fmt: skip
    return row, reserve


def upsert_ledger(path: Path | str, rows: pd.DataFrame, computed_on: str) -> pd.DataFrame:
    """Write this run's rows into the ledger under their buy month.

    The same (buy_month, ticker) is recomputed in place and keeps `actual_usd` and
    `note`, which only the owner fills in; other months are left as they are.
    """
    path = Path(path)
    new = _with_kind(rows.reset_index().assign(computed_on=computed_on)).round(LEDGER_DIGITS)
    for col in OWNER_COLS:
        new[col] = np.nan if col == "actual_usd" else ""
    new = new[LEDGER_COLS]
    if path.exists():
        old = read_ledger(path)
        kept = old.set_index(_KEY)[OWNER_COLS]
        keys = list(zip(new["buy_month"], new["ticker"], new["kind"], strict=True))
        for col in OWNER_COLS:
            new[col] = [kept[col].get(k, v) for k, v in zip(keys, new[col], strict=True)]
        # this run's months are rewritten whole; a row the owner acted on always stays
        months, written = set(new["buy_month"]), set(keys)
        old_keys = zip(old["buy_month"], old["ticker"], old["kind"], strict=True)
        stays = [
            m not in months or (k not in written and pd.notna(a))
            for m, k, a in zip(old["buy_month"], old_keys, old["actual_usd"], strict=True)
        ]
        new = pd.concat([old.loc[stays, LEDGER_COLS], new], ignore_index=True)
    rank = new["kind"].map({k: i for i, k in enumerate(KINDS)}).fillna(len(KINDS))
    order = new.assign(_rank=rank).sort_values(["buy_month", "ticker", "_rank"], kind="stable")
    new = order.drop(columns="_rank").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def _with_kind(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows written before the take-profit cycle had no kind and no reserve columns:
    they are ordinary buys that moved nothing into or out of the reserve."""
    frame = frame.copy()
    if "kind" not in frame:
        frame["kind"] = "buy"
    frame["kind"] = frame["kind"].fillna("buy")
    if "reserve_flow_usd" not in frame:
        frame["reserve_flow_usd"] = 0.0
    frame["reserve_flow_usd"] = frame["reserve_flow_usd"].fillna(0.0)
    if "reserve_usd" not in frame:
        frame["reserve_usd"] = np.nan
    return frame


def read_ledger(path: Path | str) -> pd.DataFrame:
    """The ledger as written by any version of this module, in `LEDGER_COLS`."""
    old = pd.read_csv(path, dtype={"note": "string", "buy_month": "string"})
    old["note"] = old["note"].fillna("")
    return _with_kind(old)[LEDGER_COLS]


def reserve_balance(
    ledger: pd.DataFrame, start_usd: float | None, before_month: str | None = None
) -> tuple[float, int]:
    """(USD in the buy-back reserve, rows counted from the rule's estimate).

    The owner's starting reserve, plus take-profit proceeds and buys sent to the reserve,
    minus what deploy spent: each row's `actual_usd` when the owner typed it (the sign
    comes from the row's flow), else the computed `reserve_flow_usd`. `before_month`
    counts only earlier buy months."""
    balance = float(start_usd or 0.0)
    if ledger.empty or "kind" not in ledger:
        return balance, 0
    led = ledger[ledger["kind"].isin(RESERVE_SIGN)]
    if before_month is not None:
        led = led[led["buy_month"].astype(str) < before_month]
    raw = led["actual_usd"] if "actual_usd" in led else pd.Series(np.nan, index=led.index)
    actual, _ = usd_values(raw)
    flow = led["reserve_flow_usd"].astype(float).fillna(0.0)
    sign = led["kind"].map(RESERVE_SIGN).astype(float)
    counted = np.where(actual.notna(), sign * actual.abs(), sign * flow.abs())
    # a row the rule moved money with but the owner has not confirmed (or typed unreadably)
    unconfirmed = int(((flow != 0) & actual.isna()).sum())
    return balance + float(np.sum(counted)), unconfirmed


def usd_values(raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(`actual_usd` as numbers, mask of cells typed but unreadable). The owner may type
    `$295.40`, `1,500` or `250 USD`; the file keeps their text, only arithmetic parses it."""
    text = raw.astype("string").str.strip()
    cleaned = text.str.replace(r"(?i)^\$|\s*usd$|,", "", regex=True).str.strip()
    nums = pd.to_numeric(cleaned, errors="coerce").astype(float)
    typed = text.notna() & (text != "")
    return nums, typed & nums.isna()


def actual_usd_warnings(ledger: pd.DataFrame) -> list[str]:
    """One line naming every `actual_usd` cell the reserve could not read."""
    if ledger.empty or "actual_usd" not in ledger:
        return []
    _, bad = usd_values(ledger["actual_usd"])
    if not bad.any():
        return []
    cells = "; ".join(
        f"{r.buy_month} {r.ticker} {r.kind}: {str(r.actual_usd)!r}"
        for r in ledger[bad].itertuples(index=False)
    )
    return [f"actual_usd อ่านไม่ได้ {int(bad.sum())} แถว ({cells}): นับตามค่าที่คำนวณแทน"]


def reserve(ledger: pd.DataFrame) -> dict[str, float]:
    """What the rule has held back so far, per fund, over every month in the ledger."""
    if ledger.empty:
        return {}
    held = ledger.groupby("ticker")["held_back"].sum()
    return {str(t): float(v) for t, v in held.items() if v > 0}


def edca_md(
    rows: pd.DataFrame,
    plan: EdcaPlan,
    reserve_by_fund: Mapping[str, float],
    review_date: str | None,
    replays: Mapping[str, pd.DataFrame] | None = None,
    price_date: str | None = None,
    budget: float | None = None,
    point_in_time: str | None = None,
    signals: Mapping[str, edca_rules.MonthEndSignal] | None = None,
    reserve_before_usd: float | None = None,
    unconfirmed: int = 0,
    warnings: Sequence[str] = (),
    cycle_replays: Mapping[str, str] | None = None,
) -> str:
    month = rows["buy_month"].iloc[0]
    cur = plan.currency
    fx = float(rows["fx_per_usd"].iloc[0])
    L = [f"# EDCA เดือน {month}", ""]
    if price_date:
        L += [f"ราคาปิด ณ {price_date} (yfinance; แท่งของวันที่ตลาดยังไม่ปิดไม่ถูกใช้)", ""]
    if not plan.confirmed:
        L += [
            "- **แผนใน config/edca.yaml ยังไม่ได้ยืนยัน (confirmed: false): ตรวจสกุลเงินและจำนวนเงิน "
            "ต่อเดือนในไฟล์ แล้วตั้ง confirmed: true; ระหว่างนี้ไม่บันทึกลง ledger**",
            "",
        ]
    L += [
        f"กฎของคุณ: base {plan.base:,.2f} {cur} ต่อเดือน, step {plan.step:,.2f} "
        f"(รวมทั้งเดือนอยู่ระหว่าง {plan.base - plan.step:,.2f} ถึง {plan.base + plan.step:,.2f} {cur}); "
        "เดือนล่าสุดที่จบแล้วของกองติดลบ → base + step, เป็นบวก → base − step "
        "(แบ่งตามน้ำหนัก). ไม่ใช่คำแนะนำ: จำนวนเงินและกองเป็นของคุณ",
        "",
        f"- review ณ ราคา {review_date}: ซื้อเฉพาะกองที่ review ให้ HOLD หรือ ADD"
        if review_date
        else "- ไม่มีผล review ให้ตาม (no review to follow): ทุกกองถูกพักไว้",
        f"- on_blocked: {plan.on_blocked} "
        "(hold = พักเงินของกองที่ถูกกันไว้เป็นเงินสด, buy = ซื้อตามกฎโดยไม่ดู review)",
    ]
    if cur != "USD" and fx > 0:
        L.append(f"- อัตราแลกเปลี่ยนที่ใช้ประมาณจำนวนหุ้น: {fx:,.2f} {cur} ต่อ 1 USD (yfinance)")
    elif cur != "USD":
        L.append(f"- ไม่มีอัตราแลกเปลี่ยน {cur}/USD ในรอบนี้: est_shares เว้นว่าง จำนวนเงินไม่ได้รับผล")
    if point_in_time:
        L.append(
            f"- point-in-time ({point_in_time}): การรันย้อนหลัง ไม่บันทึกลง ledger "
            "และใช้ผล review ก็ต่อเมื่อ review นั้นทำไม่ช้ากว่าวันที่นี้"
        )
    if budget is not None:
        L.append(
            f"- งบเดือนนี้ {budget:,.2f} {cur}: ถ้ากฎขอมากกว่านี้ ทุกกองถูกย่อด้วยสัดส่วนเดียวกัน (งบไม่เพิ่มเงินให้กฎ)"
        )
    ignored = sorted({str(t) for t, s in rows["status"].items() if "review ignored" in str(s)})
    if ignored:
        L.append(
            f"- **แผนนี้ซื้อสวนผลของ review**: review ไม่ให้ซื้อ {', '.join(ignored)} "
            "แต่ on_blocked: buy สั่งซื้อตามกฎ EDCA"
        )
    L += [
        "",
        frame_md(rows.drop(columns=["buy_month", "currency", "fx_per_usd"]), digits=4),
        "",
        f"- ลงทุนเดือนนี้ตามกฎ: {rows['invest_now'].sum():,.2f} {cur} "
        f"(base รวม {plan.base:,.2f}; กฎให้ {rows['rule_amount'].sum():,.2f})",
        f"- พักไว้เดือนนี้: {rows['held_back'].sum():,.2f} {cur}",
    ]
    if reserve_by_fund:
        total = sum(reserve_by_fund.values())
        parts = ", ".join(f"{t} {v:,.2f}" for t, v in reserve_by_fund.items())
        L.append(f"- พักไว้สะสมใน ledger: {total:,.2f} {cur} ({parts})")
    L += _cycle_lines(rows, plan, signals or {}, reserve_before_usd, fx, unconfirmed, warnings)
    L += [
        "",
        "`signal_return` = ผลตอบแทนของเดือน `signal_month` (ทศนิยม: -0.10 = −10%); "
        "`est_shares` = invest_now แปลงเป็น USD / ราคาปิดล่าสุด (ประมาณ ไม่ใช่คำสั่งซื้อ). "
        "บันทึกสิ่งที่ซื้อจริงในคอลัมน์ `actual_usd` ของ analysis/edca/ledger.csv; "
        "การรันซ้ำในเดือนเดียวกันไม่ลบสิ่งที่คุณพิมพ์",
    ]
    for t, rp in (replays or {}).items():
        L += ["", f"## Replay {t}: DCA เทียบ EDCA (ซื้อปิดสิ้นเดือน)", "", frame_md(rp)]
    if replays:
        L += [
            "",
            "Replay คืออดีตภายใต้กฎคงที่ ไม่ใช่การพยากรณ์ และไม่ได้ใช้ gate ของ review. "
            "EDCA ลงเงินรวมไม่เท่า DCA: เทียบ money_weighted_return กับ value_per_dollar",
        ]
    for block in (cycle_replays or {}).values():
        L += ["", block]
    return "\n".join(L) + "\n"


def _cycle_lines(
    rows: pd.DataFrame,
    plan: EdcaPlan,
    signals: Mapping[str, edca_rules.MonthEndSignal],
    reserve_before_usd: float | None,
    fx: float,
    unconfirmed: int,
    warnings: Sequence[str],
) -> list[str]:
    """The take-profit / reserve part of the report: which rules are set, the closes
    that would trigger them, the reserve before and after, and what to distrust."""
    tp, dep = plan.take_profit, plan.deploy
    L = ["", "### รอบขายทำกำไร / เงินสำรอง", ""]
    if tp is None:
        L.append("- take_profit: ยังไม่ได้ตั้ง")
    if dep is None:
        L.append("- deploy: ยังไม่ได้ตั้ง")
    for t, sig in signals.items():
        if sig.error is not None:
            L.append(f"- {t}: ไม่มีสัญญาณสิ้นเดือน ({sig.error})")
            continue
        if tp is not None:
            L.append(
                f"- {t}: ขายทำกำไรเมื่อปิดสิ้นเดือนเหนือ {sig.sma200 * (1 + tp.level):,.2f} "
                f"(ตอนนี้ close/SMA200 − 1 = {sig.ext:.1%})"
            )
        if dep is not None:
            L.append(
                f"- {t}: ใช้เงินสำรองเมื่อปิดสิ้นเดือนต่ำกว่า {sig.high252 * (1 - dep.level):,.2f} "
                f"(ตอนนี้ต่ำกว่าจุดสูงสุด {-sig.drawdown:.1%})"
            )
    if reserve_before_usd is not None:
        after = float(rows["reserve_usd"].iloc[-1])
        line = f"- เงินสำรอง: {reserve_before_usd:,.2f} → {after:,.2f} USD"
        if plan.currency != "USD" and fx > 0:
            line += f" ({reserve_before_usd * fx:,.2f} → {after * fx:,.2f} {plan.currency})"
        L.append(line)
    if unconfirmed > 0:
        L.append(f"- ยังไม่ยืนยัน {unconfirmed} แถว (ไม่มี actual_usd): ยอดสำรองใช้ค่าที่คำนวณแทน")
    L += [f"- เตือน: {w}" for w in warnings]
    if tp is not None and tp.level >= 2:
        L.append(
            f"- เตือน: take_profit level {tp.level:g} = {tp.level:.0%} เหนือ SMA200; "
            "ถ้าตั้งใจ 50% ให้ใส่ 0.5"
        )
    if tp is not None or dep is not None:
        L.append(
            "- กฎขายทำกำไรเป็นเครื่องมือคุม drawdown ไม่ใช่ตัวเพิ่มผลตอบแทน: "
            "ดูต้นทุนของระดับของคุณใน make edca ARGS=--replay"
        )
    return L


def completed(closes: Mapping[str, pd.Series], now: datetime) -> dict[str, pd.Series]:
    """The same closes without today's bar while the New York session is still open:
    during US hours yfinance carries the live price as a daily bar, and it is not a close."""
    import review

    wide = pd.DataFrame({t: c.dropna() for t, c in closes.items()}).sort_index()
    wide, _ = review.drop_unfinished_bar(wide, now)
    return {t: wide[t].dropna() for t in wide.columns}


def _closes(tickers: list[str], period: str, as_of: str | None) -> dict[str, pd.Series]:
    """Auto-adjusted daily closes per ticker, completed sessions only. Network (cached)."""
    import collect
    import review

    px = collect._download(sorted(tickers), period)
    closes = {t: ta.as_of(px[t]["Close"].dropna(), as_of) for t in tickers if t in px}
    return completed(closes, review._now()) if as_of is None and closes else closes


def _today() -> str:
    """Today's date in New York (the month being bought for). Tests monkeypatch it."""
    import review

    return review._now().date().isoformat()


def _fx_per_usd(currency: str, as_of: str | None) -> float | None:
    """Units of `currency` per 1 USD at the last close on or before `as_of` (1.0 for
    USD), or None when no rate can be had. Network. Never a made-up rate."""
    if currency == "USD":
        return 1.0
    import yfinance as yf

    try:
        if as_of is None:
            raw = yf.download(f"{currency}=X", period="1mo", interval="1d", progress=False)
        else:  # a past date needs bars around it, not the latest month
            end = pd.Timestamp(as_of) + pd.Timedelta(days=1)
            start = end - pd.Timedelta(days=40)
            raw = yf.download(f"{currency}=X", start=start, end=end, progress=False)
        rate = ta.as_of(raw["Close"].squeeze().dropna(), as_of)
        return float(rate.iloc[-1]) if len(rate) and rate.iloc[-1] > 0 else None
    except Exception:
        return None


def _one_off(args) -> int:
    """`--plan/--base/--step`: amounts for a plan typed on the command line. No files."""
    import holdings

    weights = holdings.parse_mix(args.plan)
    weights.pop(holdings.CASH, None)
    closes = _closes(list(weights), args.period if args.replay else "1y", args.as_of)
    # the same month rule as the monthly run: a month that has ended counts as completed
    month = pd.Period(args.as_of or _today(), "M")
    amounts = plan_amounts(
        closes, weights, args.base, args.step, args.floor, args.cap_multiple, month
    )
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
    return 0


def _holdings() -> dict:
    """config/holdings.yaml (the owner's broker positions), or {} when there is none."""
    import holdings

    try:
        return holdings.load_holdings(allow_empty=True)
    except FileNotFoundError:
        return {}


def held_shares(doc: Mapping, ticker: str) -> float:
    """Shares of `ticker` in a holdings.yaml document; 0 when it is not there."""
    for row in doc.get("holdings") or []:
        if str(row.get("ticker", "")).upper() == ticker.upper():
            v = row.get("shares")
            return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else 0.0
    return 0.0


def holdings_warnings(
    doc: Mapping, price_date: str, ledger: pd.DataFrame, max_age_days: int
) -> list[str]:
    """Why the shares a take-profit sale is sized from may be wrong."""
    if not doc:
        return ["ไม่มี config/holdings.yaml: ถือว่าไม่มีหุ้น ขายทำกำไรไม่ได้"]
    out = []
    as_of = str(doc.get("as_of") or "")
    if as_of:
        age = (pd.Timestamp(price_date) - pd.Timestamp(as_of)).days
        if age > max_age_days:
            out.append(
                f"holdings.yaml (as_of {as_of}) เก่ากว่า {max_age_days} วันเทียบราคา "
                f"{price_date} ({age} วัน)"
            )
        # a fill in a later buy month than the holdings snapshot; computed_on cannot tell,
        # since every rerun rewrites it
        if {"actual_usd", "buy_month"} <= set(ledger.columns):
            filled = ledger[ledger["actual_usd"].notna()]
            if (filled["buy_month"].astype(str) > as_of[:7]).any():
                out.append(
                    f"มีรายการที่ทำจริงหลัง holdings.yaml as_of {as_of}: อัปเดต shares ก่อนเชื่อจำนวนขาย"
                )
    return out


def _max_holdings_age_days() -> int:
    """The owner's `max_holdings_age_days` from target.yaml (its default if unreadable)."""
    import review

    try:
        return int(review.load_target().rules.max_holdings_age_days)
    except (OSError, ValueError):
        return int(review.Rules().max_holdings_age_days)


def _ledger_or_empty(path: Path) -> pd.DataFrame:
    return read_ledger(path) if path.exists() else pd.DataFrame(columns=LEDGER_COLS)


def _cycle_inputs(
    plan: EdcaPlan, tickers: list[str], ledger_path: Path, today: str, price_date: str
) -> dict:
    """What the take-profit cycle needs before this month: shares held, the reserve
    from earlier months, how many reserve rows are estimates, and holdings warnings.
    Holdings are read only when a take-profit rule could sell from them."""
    old = _ledger_or_empty(ledger_path)
    month = str(pd.Period(today, "M"))
    before, unconfirmed = reserve_balance(old, plan.reserve_start_usd, before_month=month)
    doc = _holdings() if plan.take_profit is not None else {}
    warnings = actual_usd_warnings(old)
    if plan.take_profit is not None:
        warnings += holdings_warnings(doc, price_date, old, _max_holdings_age_days())
    return {
        "shares": {t: held_shares(doc, t) for t in tickers},
        "reserve_before_usd": before,
        "unconfirmed": unconfirmed,
        "warnings": warnings,
        "recorded": recorded_this_month(old, month),
    }


def _cash_rate() -> pd.Series | None:
    """The fed funds rate (FRED DFF) as a fraction, for cash in the replay; None when
    FRED cannot be reached (the replay then shows the 0% rows only). Network (cached)."""
    import fred

    try:
        return fred.fetch_fred_series("DFF") / 100
    except Exception:  # noqa: BLE001 - any failure means "no rate", never a guess
        return None


def _cycle_replays(
    plan: EdcaPlan, weights: Mapping[str, float], closes: Mapping[str, pd.Series], cost: float
) -> dict[str, str]:
    """The multi-start replay of each fund and of `replay_proxy`, as report blocks."""
    import edca_replay

    share = pd.Series(weights) / sum(weights.values())
    rate = _cash_rate()
    blocks = {}
    for t in [*weights, *([plan.replay_proxy] if plan.replay_proxy else [])]:
        if t not in closes or t in blocks:
            continue
        w = float(share.get(t, 1.0))
        table = edca_replay.cycle_replay(
            closes[t], w * plan.base, w * plan.step, plan.take_profit, plan.deploy,
            cost=cost, cash_rate=rate,
        )  # fmt: skip
        name = t if t in weights else f"{t} (ตัวแทนของ {', '.join(weights)})"
        blocks[t] = edca_replay.cycle_replay_md(
            name, closes[t], table, plan.take_profit, plan.deploy
        )
    return blocks


def _target_weights() -> dict[str, float]:
    import review

    return {r.ticker: float(r.weight) for r in review.load_target().rows if r.weight is not None}


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="EDCA: this month's amounts under YOUR plan.")
    p.add_argument("--config", default=None, help="plan yaml (default config/edca.yaml)")
    p.add_argument("--decisions", default=None, help="review_decisions.json (default: run review)")
    p.add_argument("--ledger", default=None, help="ledger csv (default analysis/edca/ledger.csv)")
    p.add_argument("--stem", default=None, help="output path stem (default data/edca)")
    p.add_argument("--replay", action="store_true", help="also replay DCA vs EDCA per fund")
    p.add_argument(
        "--budget", type=float, default=None, help="what you have this month, in the plan currency"
    )
    p.add_argument("--period", default="10y", help="history for --replay")
    p.add_argument(
        "--cost", type=float, default=FEE_PER_SIDE, help="replay cost per trade side (0.0015)"
    )
    p.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later bars")
    one = p.add_argument_group("one-off calculator (no config, no review, no ledger)")
    one.add_argument("--plan", default=None, help='weights, e.g. "IBB=35,SKYY=35,SMH=30"')
    one.add_argument("--base", type=float, default=None, help="total monthly base amount")
    one.add_argument("--step", type=float, default=None, help="total monthly step (+/-)")
    one.add_argument("--floor", type=float, default=0.0, help="per-ticker minimum amount")
    one.add_argument("--cap-multiple", type=float, default=None, help="per-ticker cap, x its base")
    args = p.parse_args(argv)

    if args.plan is not None:
        if args.base is None or args.step is None:
            p.error("--plan needs --base and --step")
        return _one_off(args)

    try:
        plan = load_plan(args.config)
        weights = plan_weights(plan, {} if plan.funds is not None else _target_weights())
    except ValueError as exc:
        print(f"invalid EDCA plan: {exc}", file=sys.stderr)
        return 1
    if args.budget is not None and args.budget < 0:
        print(f"--budget must be 0 or more, got {args.budget}", file=sys.stderr)
        return 1
    # a point-in-time run is a replay: its own output file, never the ledger
    default_stem = _ROOT / "data" / ("edca" if args.as_of is None else f"edca_asof_{args.as_of}")
    stem = Path(args.stem or default_stem)
    decisions = Path(args.decisions or _ROOT / "data" / "review_decisions.json")
    if args.decisions is None and args.as_of is None:
        import review

        if review.main([]) != 0:  # EDCA follows this month's review, so make one first
            print("make review failed: fix it, or pass --decisions", file=sys.stderr)
            return 1
        if plan.funds is None:  # review's auto_select may have rewritten target.yaml
            try:
                weights = plan_weights(plan, _target_weights())
            except ValueError as exc:
                print(f"invalid EDCA plan: {exc}", file=sys.stderr)
                return 1
    review_rows, review_date = None, None
    if decisions.exists():
        doc = json.loads(decisions.read_text())
        review_rows, review_date = doc.get("rows"), doc.get("price_date")
        if args.as_of is not None and not (review_date and review_date <= args.as_of):
            review_rows, review_date = None, None  # a later review is not evidence for that date

    # two years: the SMA200 and the 252-day high at last month's end need them
    tickers = list(weights)
    if args.replay and plan.replay_proxy and plan.replay_proxy not in weights:
        tickers.append(plan.replay_proxy)
    closes = _closes(tickers, args.period if args.replay else "2y", args.as_of)
    missing = [t for t in weights if t not in closes]
    if missing:
        print(f"no price history for {missing}", file=sys.stderr)
        return 1
    today = args.as_of or _today()  # New York's calendar month
    fx = _fx_per_usd(plan.currency, args.as_of)  # None: est_shares stays blank
    ledger_path = Path(args.ledger or LEDGER_PATH)
    price_date = max(closes[t].index[-1] for t in weights).strftime("%Y-%m-%d")
    cycle = _cycle_inputs(plan, list(weights), ledger_path, today, price_date)
    rows = monthly_plan(
        plan, weights, closes, review_rows, today, fx, args.budget,
        shares=cycle["shares"], reserve_before_usd=cycle["reserve_before_usd"],
        recorded=cycle["recorded"],
    )  # fmt: skip
    if plan.confirmed and args.as_of is None:
        ledger = upsert_ledger(ledger_path, rows, date.today().isoformat())
    else:  # an unconfirmed plan or a replayed month is not a record of anything
        ledger = _ledger_or_empty(ledger_path)
    replays, cycle_replays = None, None
    if args.replay:
        share = pd.Series(weights) / sum(weights.values())
        replays = {
            t: replay(closes[t], share[t] * plan.base, share[t] * plan.step, plan.floor)
            for t in weights
        }
        cycle_replays = _cycle_replays(plan, weights, closes, args.cost)
    month = pd.Period(today, "M")
    signals = {t: edca_rules.month_end_signal(closes[t], month) for t in weights}
    md = edca_md(
        rows, plan, reserve(ledger), review_date, replays, price_date, args.budget, args.as_of,
        signals=signals, reserve_before_usd=cycle["reserve_before_usd"],
        unconfirmed=cycle["unconfirmed"], warnings=cycle["warnings"],
        cycle_replays=cycle_replays,
    )  # fmt: skip
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
