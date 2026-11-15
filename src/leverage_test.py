"""Leverage test: the rule grid, the same-exposure comparators and the spec verdict. Pure.

For each pair (BASKET, H1, H2, H3), scenario, rule R1-R6, size and check schedule it runs
the rule's switch run beside two comparators that share its window, checks and costs:

  hold    the core alone (a fixed leveraged weight of 0, never trades)
  const   a fixed leveraged weight equal to the rule's own day-weighted average weight,
          so the rule is judged against the same average exposure, not against 0 or `size`
  always  a fixed leveraged weight of `size`

Rule states are computed once per size on the pair's FULL signal history (R2 depends on the
size through its exposure) and only then cut to the window. The window starts on the later
of the rule-set's first decidable day (R1-R5 together; R6 on its own) and the first day of
the scenario's legs, and ends on the last day both exist. A window under 252 rows is
reported as "insufficient history", never raised. R6 is scored only where the pair carries
a `growth` table (the basket); no R6 rows are emitted otherwise.

`summarize` reduces the five weekday schedules (Mon..Fri) to a median and a minimum; the
daily schedule is reported but never scored. `verdict` applies spec section 7. Nothing here
is tuned, optimised or fetched; the CLI is a separate module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import leverage_rules as lr
import leverage_sim as ls

OFFSETS = (0, 1, 2, 3, 4)
DAILY = None
SCHEDULES: dict[str, int | None] = {
    "mon": 0,
    "tue": 1,
    "wed": 2,
    "thu": 3,
    "fri": 4,
    "daily": DAILY,
}
WEEKDAY_SCHEDULES = tuple(k for k in SCHEDULES if k != "daily")
MIN_ROWS = 252
WIN_SHARE = 2 / 3
BASKET_SCENARIOS = ("nominal/as-is", "observed/as-is", "nominal/stressed", "observed/stressed")
COLUMNS = [
    "pair",
    "scenario",
    "rule",
    "size",
    "schedule",
    "start",
    "end",
    "cagr",
    "cagr_hold",
    "cagr_const",
    "cagr_always",
    "d_hold",
    "d_const",
    "max_dd",
    "worst_12m",
    "time_on",
    "switches_py",
    "avg_w_lev",
    "status",
]
_METRIC_COLS = ["max_dd", "worst_12m", "time_on", "switches_py", "avg_w_lev"]


@dataclass(frozen=True)
class Pair:
    name: str
    signal: pd.Series
    legs: dict[str, pd.DataFrame]
    leverage: float
    carry: float
    growth: pd.DataFrame | None = None


def scoring_start(
    states: pd.DataFrame, rules: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R5")
) -> pd.Timestamp | None:
    """The first day every given rule column is decidable (non-NA); None if there is none."""
    ok = states[list(rules)].notna().all(axis=1)
    return pd.Timestamp(ok.index[ok.to_numpy()][0]) if ok.any() else None


def _rules_of(pair: Pair) -> tuple[str, ...]:
    return lr.RULES if pair.growth is not None else lr.RULES[:5]


def _rule_start(states: pd.DataFrame, rule: str) -> pd.Timestamp | None:
    if rule == "R6":
        return scoring_start(states, ("R6",))
    return scoring_start(states)


def _window(
    legs: pd.DataFrame, states: pd.DataFrame, start: pd.Timestamp | None
) -> pd.DatetimeIndex | None:
    """Days of `legs` from max(rule start, first legs day) to the last day legs and states share."""
    if start is None or len(legs) == 0:
        return None
    lo = max(start, legs.index[0])
    hi = min(legs.index[-1], states.index[-1])
    idx = legs.index[(legs.index >= lo) & (legs.index <= hi)]
    return idx if len(idx) >= MIN_ROWS else None


class _Runs:
    """Memo of the comparator runs that do not depend on the rule."""

    def __init__(self, cost_side: float, delay: int) -> None:
        self.cost_side, self.delay = cost_side, delay
        self._fixed: dict[tuple, tuple[pd.DataFrame, dict]] = {}

    def fixed(
        self, key: tuple, legs: pd.DataFrame, weight: float, checks: pd.DatetimeIndex
    ) -> tuple[pd.DataFrame, dict]:
        if key not in self._fixed:
            run = ls.run_fixed(legs, weight, checks, self.cost_side, self.delay)
            self._fixed[key] = (run, ls.metrics(run))
        return self._fixed[key]


def _one_schedule(
    wl: pd.DataFrame,
    on: pd.Series,
    size: float,
    checks: pd.DatetimeIndex,
    runs: _Runs,
    key: tuple,
) -> dict[str, tuple[pd.DataFrame, dict]]:
    """rule, hold, const and always runs (each with its metrics) of one schedule."""
    rule = ls.run_rule(wl, on, checks, size, runs.cost_side, runs.delay)
    m = ls.metrics(rule)
    const = ls.run_fixed(wl, m["avg_w_lev"], checks, runs.cost_side, runs.delay)
    return {
        "rule": (rule, m),
        "hold": runs.fixed((*key, "hold"), wl, 0.0, checks),
        "const": (const, ls.metrics(const)),
        "always": runs.fixed((*key, "always", size), wl, size, checks),
    }


def _row(pair: Pair, scenario: str, rule: str, size: float, schedule: str, **kw) -> dict:
    base = dict.fromkeys(COLUMNS, np.nan)
    base.update(
        pair=pair.name,
        scenario=scenario,
        rule=rule,
        size=size,
        schedule=schedule,
        start=pd.NaT,
        end=pd.NaT,
        status="insufficient history",
    )
    base.update(kw)
    return base


def _ok_row(pair, scenario, rule, size, schedule, idx, r) -> dict:
    m = r["rule"][1]
    cagr_hold, cagr_const = r["hold"][1]["cagr"], r["const"][1]["cagr"]
    return _row(
        pair,
        scenario,
        rule,
        size,
        schedule,
        start=idx[0],
        end=idx[-1],
        cagr=m["cagr"],
        cagr_hold=cagr_hold,
        cagr_const=cagr_const,
        cagr_always=r["always"][1]["cagr"],
        d_hold=m["cagr"] - cagr_hold,
        d_const=m["cagr"] - cagr_const,
        status="ok",
        **{k: m[k] for k in _METRIC_COLS},
    )


def _states(pair: Pair, size: float, p: lr.RuleParams, dff: pd.Series) -> pd.DataFrame:
    exposure = 1 + size * (pair.leverage - 1)
    return lr.rule_states(pair.signal, dff, exposure, pair.carry, pair.growth, p)


def run_pair(
    pair: Pair,
    sizes: list[float],
    cost_side: float,
    delay: int,
    p: lr.RuleParams,
    dff: pd.Series,
) -> pd.DataFrame:
    """One row per scenario x rule x size x schedule (mon..fri and daily)."""
    runs = _Runs(cost_side, delay)
    rows: list[dict] = []
    for size in sizes:
        states = _states(pair, size, p, dff)
        for scenario, legs in pair.legs.items():
            for rule in _rules_of(pair):
                idx = _window(legs, states, _rule_start(states, rule))
                if idx is None:
                    rows += [_row(pair, scenario, rule, size, s) for s in SCHEDULES]
                    continue
                wl = legs.loc[idx]
                on = states[rule].reindex(idx)
                for sched, wd in SCHEDULES.items():
                    key = (pair.name, scenario, sched, idx[0], idx[-1])
                    r = _one_schedule(wl, on, size, ls.check_days(idx, wd), runs, key)
                    rows.append(_ok_row(pair, scenario, rule, size, sched, idx, r))
    return pd.DataFrame(rows, columns=COLUMNS)


def _cycle_span(
    index: pd.DatetimeIndex, a: pd.Timestamp, b: pd.Timestamp
) -> tuple[int, int] | None:
    """Positions of the first window day >= a and the last window day <= b."""
    i, j = index.searchsorted(a, "left"), index.searchsorted(b, "right") - 1
    return (int(i), int(j)) if i < j < len(index) else None


def _cycle_returns(value: pd.Series, i: int, j: int) -> float:
    return float(value.iloc[j] / value.iloc[i] - 1)


def _is_win(rule_run: pd.DataFrame, i: int, j: int, ret_rule: float, ret_hold: float) -> bool:
    """A win needs the rule to have held the leveraged leg on some day of the cycle and to
    beat hold by more than float noise: a rule that sat in core the whole cycle ties hold."""
    if not (rule_run["w_lev"].iloc[i:j] > 0).any():
        return False
    return bool(ret_rule > ret_hold and not np.isclose(ret_rule, ret_hold, rtol=0, atol=1e-12))


def cycle_table(
    pair: Pair,
    scenario: str,
    sizes: list[float],
    cost_side: float,
    delay: int,
    p: lr.RuleParams,
    dff: pd.Series,
    drop: float = 0.40,
) -> pd.DataFrame:
    """One row per completed cycle inside the window x weekday schedule x rule x size.

    Returns are cut from each schedule's one continuous run, for the rule, hold and const.
    `win` is ret_rule > ret_hold, strictly.
    """
    cols = ["rule", "size", "schedule", "cycle_start", "cycle_end"]
    cols += ["ret_rule", "ret_hold", "ret_const", "win"]
    done = [(a, b) for a, b in ls.cycles(pair.signal, drop) if b is not None]
    runs = _Runs(cost_side, delay)
    rows: list[dict] = []
    for size in sizes:
        states = _states(pair, size, p, dff)
        legs = pair.legs[scenario]
        for rule in _rules_of(pair):
            idx = _window(legs, states, _rule_start(states, rule))
            if idx is None:
                continue
            inside = [(a, b) for a, b in done if a >= idx[0] and b <= idx[-1]]
            if not inside:
                continue
            wl, on = legs.loc[idx], states[rule].reindex(idx)
            for sched in WEEKDAY_SCHEDULES:
                key = (pair.name, scenario, sched, idx[0], idx[-1])
                checks = ls.check_days(idx, SCHEDULES[sched])
                r = _one_schedule(wl, on, size, checks, runs, key)
                for a, b in inside:
                    span = _cycle_span(idx, a, b)
                    if span is None:
                        continue
                    rets = {
                        k: _cycle_returns(r[k][0]["value"], *span)
                        for k in ("rule", "hold", "const")
                    }
                    rows.append(
                        {
                            "rule": rule,
                            "size": size,
                            "schedule": sched,
                            "cycle_start": a,
                            "cycle_end": b,
                            "ret_rule": rets["rule"],
                            "ret_hold": rets["hold"],
                            "ret_const": rets["const"],
                            "win": _is_win(r["rule"][0], *span, rets["rule"], rets["hold"]),
                        }
                    )
    return pd.DataFrame(rows, columns=cols)


def summarize(table: pd.DataFrame) -> pd.DataFrame:
    """Per pair, scenario, rule, size: median and min of d_hold / d_const over the five
    weekday schedules, the medians of the other metrics, and `status` ("ok" only when all
    five weekday rows are ok). The daily schedule is left out."""
    keys = ["pair", "scenario", "rule", "size"]
    wk = table[table["schedule"].isin(WEEKDAY_SCHEDULES)]
    out = []
    for key, g in wk.groupby(keys, sort=False):
        ok = (g["status"] == "ok").sum() == len(WEEKDAY_SCHEDULES)
        row = dict(zip(keys, key, strict=True))
        row.update(
            d_hold_med=g["d_hold"].median(),
            d_hold_min=g["d_hold"].min(),
            d_const_med=g["d_const"].median(),
            d_const_min=g["d_const"].min(),
        )
        for c in ["cagr", "cagr_hold", "cagr_const", "cagr_always", *_METRIC_COLS]:
            row[c] = g[c].median()
        row["status"] = "ok" if ok else "insufficient history"
        out.append(row)
    cols = [
        *keys,
        "d_hold_med",
        "d_hold_min",
        "d_const_med",
        "d_const_min",
        "cagr",
        "cagr_hold",
        "cagr_const",
        "cagr_always",
        *_METRIC_COLS,
        "status",
    ]
    return pd.DataFrame(out, columns=cols)


def _cell(summary: pd.DataFrame, pair: str, scenario: str, rule: str, size: float):
    m = summary[
        (summary["pair"] == pair)
        & (summary["scenario"] == scenario)
        & (summary["rule"] == rule)
        & (summary["size"] == size)
    ]
    if m.empty or m.iloc[0]["status"] != "ok":
        return None
    return m.iloc[0]


def _all(checks: list[bool | None]) -> bool | None:
    """False when any is False, None when any is missing, else True."""
    if any(c is False for c in checks):
        return False
    return None if any(c is None for c in checks) else True


def _beats(row, *cols: str) -> bool | None:
    if row is None or any(pd.isna(row[c]) for c in cols):
        return None
    return all(bool(row[c] > 0) for c in cols)


def _c1(summary, rule, size) -> bool | None:
    cells = [_cell(summary, "BASKET", s, rule, size) for s in BASKET_SCENARIOS]
    return _all([_beats(c, "d_hold_med", "d_const_med") for c in cells])


def _c2(cycle_tab: pd.DataFrame, rule: str, size: float) -> bool | None:
    g = cycle_tab[
        (cycle_tab["rule"] == rule)
        & (cycle_tab["size"] == size)
        & cycle_tab["schedule"].isin(WEEKDAY_SCHEDULES)
    ]
    if g.empty:
        return None
    share = g.groupby("schedule")["win"].apply(lambda w: float(np.mean(w.astype(bool))))
    return bool(share.median() >= WIN_SHARE)


def _c3(summary, rule, size) -> bool | None:
    h1 = _beats(_cell(summary, "H1", "observed/as-is", rule, size), "d_hold_med", "d_const_med")
    hold = [
        _beats(_cell(summary, p, "real", rule, size), "d_hold_med", "d_const_med")
        for p in ("H2", "H3")
    ]
    if True in hold:
        second: bool | None = True
    elif None in hold:
        second = None
    else:
        second = False
    return _all([h1, second])


def _c4(summary, rule, size) -> bool | None:
    return _beats(_cell(summary, "BASKET", "nominal/as-is", rule, size), "d_hold_min")


def verdict(summary: pd.DataFrame, cycle_tab: pd.DataFrame) -> pd.DataFrame:
    """Spec section 7 per (rule, size): status PASS / FAIL / UNPROVEN / INCOMPLETE.

    1 BASKET all four scenarios: d_hold_med > 0 and d_const_med > 0. 2 BASKET nominal/as-is:
    median over the weekday schedules of the cycle win share >= 2/3. 3 H1 observed/as-is
    passes both and H2 or H3 real passes both. 4 BASKET nominal/as-is d_hold_min > 0.
    `cycle_tab` must be the BASKET nominal/as-is cycle table only. R6 has no criterion 3 and, when 1, 2, 4 hold, is UNPROVEN. FAIL (any criterion false on
    present data) outranks INCOMPLETE (a criterion missing); `failed` names the numbers.
    """
    pairs = summary[["rule", "size"]].drop_duplicates()
    rows = []
    for rule, size in zip(pairs["rule"], pairs["size"], strict=True):
        crit = {1: _c1(summary, rule, size), 2: _c2(cycle_tab, rule, size)}
        if rule != "R6":
            crit[3] = _c3(summary, rule, size)
        crit[4] = _c4(summary, rule, size)
        failed = [k for k, v in crit.items() if v is False]
        missing = [k for k, v in crit.items() if v is None]
        if failed:
            status, names = "FAIL", failed
        elif missing:
            status, names = "INCOMPLETE", missing
        else:
            status, names = ("UNPROVEN" if rule == "R6" else "PASS"), []
        rows.append(
            {"rule": rule, "size": size, "status": status, "failed": ",".join(map(str, names))}
        )
    return pd.DataFrame(rows).set_index(["rule", "size"])
