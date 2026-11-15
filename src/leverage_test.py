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

The rest of the file is the CLI side: `today_snapshot` (each rule's state on the last bar),
`report_md` (the five-section report) and the `__main__` steps (fetch, build pairs, run the
grid, assemble). Every close comes through `collect.completed_closes`; with `--as-of` a
growth row counts only from its filing date.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import analytics as ta
import leverage_rules as lr
import leverage_sim as ls
from digest import frame_md

_ROOT = Path(__file__).resolve().parent.parent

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
CYCLE_COLUMNS = [
    "rule",
    "size",
    "schedule",
    "cycle_start",
    "cycle_end",
    "ret_rule",
    "ret_hold",
    "ret_const",
    "win",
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
    cols = CYCLE_COLUMNS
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
    if pairs.empty:
        return pd.DataFrame(columns=["rule", "size", "status", "failed"]).set_index(
            ["rule", "size"]
        )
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


# ---------------------------------------------------------------- today and report


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:+.1%}"


def _state(v) -> str:
    return "n/a" if pd.isna(v) else ("ON" if bool(v) else "OFF")


def _growth_text(growth: pd.DataFrame | None) -> str:
    if growth is None or growth.empty:
        return "no growth data"
    last = growth.sort_values("end").tail(2)
    return ", ".join(f"{pd.Timestamp(r.end):%Y-%m-%d} {r.growth:+.1%}" for r in last.itertuples())


def _r2_text(s: pd.Series, dff: pd.Series, exposure: float, carry: float, p: lr.RuleParams) -> str:
    r = s.pct_change()
    mu = r.expanding(min_periods=p.mu_min_bars).mean().iloc[-1] * lr.TRADING_DAYS
    sigma = r.rolling(p.vol_window).std().iloc[-1] * np.sqrt(lr.TRADING_DAYS)
    rate = dff.dropna().reindex(s.index, method="ffill").iloc[-1] / 100
    if pd.isna(mu) or pd.isna(sigma) or pd.isna(rate):
        return f"needs {p.mu_min_bars} returns for mu"
    c = rate + carry
    hurdle = np.sqrt(2 * (mu - c) / (exposure + 1)) if mu > c else float("nan")
    limit = "mu below carry" if np.isnan(hurdle) else f"hurdle {hurdle:.1%}"
    return f"sigma {sigma:.1%} vs {limit} (mu {mu:+.1%}, carry {c:.1%})"


def today_snapshot(
    signal: pd.Series,
    dff: pd.Series,
    growth: pd.DataFrame | None,
    sizes: list[float],
    leverage: float,
    carry: float,
    p: lr.RuleParams,
    dram: pd.Series | None = None,
) -> pd.DataFrame:
    """Each rule's state on the last bar of `signal`, with the numbers it reads.

    Rows R1, R2@size, R3@size, R4, R5, R6, then `R1 (DRAM)` from the live core's own close
    when it has 200 bars, else an "n/a" row saying how many bars it has. A fact, not an order.
    """
    last = signal.index[-1]
    sma = ta.sma(signal, p.sma_window).iloc[-1]
    dd = signal.iloc[-1] / signal.rolling(p.dip_high_window).max().iloc[-1] - 1
    mom = (signal.shift(p.mom_skip) / signal.shift(p.mom_lookback) - 1).iloc[-1]
    base = lr.rule_states(signal, dff, 1.0, carry, growth, p).iloc[-1]
    rows: dict[str, tuple[str, str]] = {
        "R1": (_state(base["R1"]), f"close {_pct(signal.iloc[-1] / sma - 1)} vs SMA{p.sma_window}")
    }
    for rule in ("R2", "R3"):
        for size in sizes:
            exposure = 1 + size * (leverage - 1)
            st = lr.rule_states(signal, dff, exposure, carry, growth, p).iloc[-1]
            rows[f"{rule}@{size:g}"] = (_state(st[rule]), _r2_text(signal, dff, exposure, carry, p))
    rows["R4"] = (_state(base["R4"]), f"drawdown {_pct(dd)} from the {p.dip_high_window}-bar high")
    rows["R5"] = (_state(base["R5"]), f"12-1 return {_pct(mom)}")
    rows["R6"] = (_state(base["R6"]), "last two quarters: " + _growth_text(growth))
    if dram is not None:
        n = len(dram.dropna())
        if n >= p.sma_window:
            gap = dram.iloc[-1] / ta.sma(dram, p.sma_window).iloc[-1] - 1
            rows["R1 (DRAM)"] = (
                _state(lr.trend(dram, p.sma_window).iloc[-1]),
                f"close {_pct(gap)} vs SMA{p.sma_window}",
            )
        else:
            rows["R1 (DRAM)"] = ("n/a", f"no SMA{p.sma_window} yet ({n} bars)")
    out = pd.DataFrame(rows, index=["state", "inputs"]).T
    out.index.name = f"rule on {last:%Y-%m-%d}"
    return out


def _cost_line(meta: dict) -> str:
    m = meta.get("measured")
    frozen = f"observed_extra_cost {meta['frozen_cost']:.2f} (frozen)"
    if not m:
        return f"{frozen}; latest measured n/a (under 60 days of RAM and DRAM together)"
    return (
        f"{frozen}; latest measured {m['excess']:.2f} a year, same method "
        f"(RAM's total shortfall to 2x DRAM {-m['total']:.2f}, SE {m['se']:.2f}, "
        f"{m['weeks']} weeks, {m['start']}..{m['end']})"
    )


def _anomaly_lines(anomalies: dict[str, pd.Series]) -> list[str]:
    out = []
    for name, a in anomalies.items():
        days = ", ".join(f"{pd.Timestamp(d):%Y-%m-%d} {v:+.1%}" for d, v in a.items())
        out.append(f"- Days with |return| > 25%, {name} (shown, never dropped): {days or 'none'}")
    return out


def _cycle_section(cycle_tab: pd.DataFrame, open_cycle: str | None = None) -> str:
    tail = f"\n\nOpen cycle from {open_cycle} (not scored)." if open_cycle else ""
    return _cycle_body(cycle_tab) + tail


def _cycle_body(cycle_tab: pd.DataFrame) -> str:
    if cycle_tab.empty:
        return "No completed memory cycle inside any rule's window."
    keys = ["rule", "size", "cycle_start", "cycle_end"]
    g = cycle_tab.groupby(keys, sort=True).agg(
        ret_rule=("ret_rule", "median"),
        ret_hold=("ret_hold", "median"),
        ret_const=("ret_const", "median"),
        wins=("win", lambda w: f"{int(w.sum())}/{len(w)}"),
    )
    g = g.reset_index()
    for c in ("cycle_start", "cycle_end"):
        g[c] = g[c].dt.strftime("%Y-%m-%d")
    return (
        "BASKET nominal/as-is. Median over the five weekday schedules; `wins` counts "
        "schedules where the rule beat holding.\n\n" + frame_md(g.set_index("rule"))
    )


def _caveats(n_rules: int, n_sizes: int, skipped: list[str]) -> list[str]:
    n = n_rules * n_sizes
    out = [
        f"- Multiple testing: {n_rules} rules × {n_sizes} sizes = {n} candidates were tested "
        "on one history; some pass by luck. A PASS is a reason to look closer, not a result.",
        "- survivorship: the basket uses the three makers that survived to today.",
        "- R4 values are the spec author's (-40% / -10%, SMA50), not fitted to this data.",
        "- R6 is scored on the basket only, with few cycles: low power, so UNPROVEN at best.",
        "- observed_extra_cost is frozen at the spec's figure; the measured one is for reading.",
        "- Stressed scenarios widen the legs' daily swings only; the rules read the real signal.",
        "- Past under locked rules; no fee, tax or borrow limit beyond the stated costs.",
    ]
    return out + [f"- Skipped: {s}" for s in skipped]


def report_md(
    meta: dict,
    today: pd.DataFrame,
    verdict: pd.DataFrame,
    summary: pd.DataFrame,
    cycle_tab: pd.DataFrame,
    anomalies: dict[str, pd.Series],
) -> str:
    """The report: header, then Today, Verdict, Full table, By memory cycle, Read before quoting."""
    n_rules = int(summary["rule"].nunique()) if len(summary) else 0
    n_sizes = int(summary["size"].nunique()) if len(summary) else 0
    k = meta.get("k")
    head = [
        "# Leverage test: a rule-timed 2x sleeve beside a held core",
        "",
        "อดีตภายใต้กฎที่ล็อก ไม่ใช่คำพยากรณ์ (past under locked rules, not a forecast).",
        "",
        f"- Data through {meta['data_date']}",
        f"- {_cost_line(meta)}",
        f"- Stress k: {'skipped (too few common days)' if k is None else f'{k:.2f}'}",
        *_anomaly_lines(anomalies),
        "",
    ]
    full = summary.drop(columns=["status"], errors="ignore").set_index("pair")
    return "\n".join(
        [
            *head,
            "## Today",
            "",
            frame_md(today),
            "",
            "## Verdict",
            "",
            frame_md(verdict.reset_index().set_index("rule")),
            "",
            "## Full table",
            "",
            frame_md(full),
            "",
            "## By memory cycle",
            "",
            _cycle_section(cycle_tab, meta.get("open_cycle")),
            "",
            "## Read before quoting",
            "",
            *_caveats(n_rules, n_sizes, meta.get("skipped", [])),
            "",
        ]
    )


# ---------------------------------------------------------------- CLI steps


def _tickers(cfg: dict) -> list[str]:
    b, pairs = cfg["basket"], cfg["pairs"]
    out = {*b["members"], b["fx"], cfg["live"]["core"], cfg["live"]["lev"]}
    for spec in pairs.values():
        if spec["signal"] != "basket":
            out.add(spec["signal"])
        if "lev" in spec:
            out.add(spec["lev"])
    return sorted(out)


def _carry(spec: dict) -> float:
    return spec["fee_core"] + spec["fee_lev"] / (spec["leverage"] - 1)


def _growth(cfg: dict, as_of: str | None, skipped: list[str]) -> pd.DataFrame | None:
    """Micron's year-on-year revenue growth by filing date; None (and a note) if unreachable."""
    import xbrl

    doc = xbrl.load_company_facts(int(cfg["rules"]["r6_cik"]))
    if doc is None:
        skipped.append("R6: skipped, no SEC_EDGAR_CONTACT")
        return None
    g = xbrl.company_revenue_growth(xbrl.company_quarterly_revenue(doc))
    if as_of is not None:
        g = g[g["available"] <= pd.Timestamp(as_of)]
    return g


def _legs_for(spec: dict, r: pd.Series, dff: pd.Series, extra: float, k: float | None) -> dict:
    """Core / leveraged legs per scenario of a modelled pair (stressed ones need `k`)."""
    legs = {}
    for sc in spec["scenarios"]:
        cost, mode = sc.split("/")
        if mode == "stressed" and k is None:
            continue
        legs[sc] = ls.leg_returns(
            r,
            dff,
            spec["leverage"],
            spec["fee_core"],
            spec["fee_lev"],
            extra=extra if cost == "observed" else 0.0,
            k=k if mode == "stressed" and k is not None else 1.0,
        )
    return legs


def _basket_pair(cfg, closes, dff, growth, skipped) -> tuple[Pair, float | None] | None:
    b, spec = cfg["basket"], cfg["pairs"]["BASKET"]
    parts = {t: closes[t] for t in b["members"] if t in closes}
    if len(parts) < len(b["members"]) or b["fx"] not in closes:
        skipped.append("BASKET: skipped, a member or the FX series has no history")
        return None
    level = ls.memory_basket(parts, closes[b["fx"]], tuple(b["krw"]), b["start"])
    r = level.pct_change().dropna()
    core = cfg["live"]["core"]
    k = None
    if core in closes:
        r_dram = closes[core].pct_change().dropna()
        common = r_dram.index.intersection(r.index)  # same index: no concat re-sorting warning
        k = ls.stress_k(r_dram.loc[common], r.loc[common])
    if k is None:
        skipped.append("BASKET stressed scenarios: skipped, no k (DRAM and basket share < 60 days)")
    legs = _legs_for(spec, r, dff, float(cfg["observed_extra_cost"]), k)
    return Pair("BASKET", level, legs, spec["leverage"], _carry(spec), growth), k


def _holdout_pair(name, spec, cfg, closes, dff, skipped) -> Pair | None:
    sig = closes.get(spec["signal"])
    if sig is None or ("lev" in spec and spec["lev"] not in closes):
        skipped.append(f"{name}: skipped, no history for {spec['signal']}")
        return None
    if "end" in spec:
        sig = sig[sig.index <= pd.Timestamp(spec["end"])]
    if "lev" in spec:
        legs = {"real": ls.real_legs(sig, closes[spec["lev"]])}
    else:
        legs = _legs_for(
            spec, sig.pct_change().dropna(), dff, float(cfg["observed_extra_cost"]), None
        )
    return Pair(name, sig, legs, spec["leverage"], _carry(spec))


def _build_pairs(cfg, closes, dff, growth, skipped) -> tuple[list[Pair], float | None]:
    pairs: list[Pair] = []
    k = None
    built = _basket_pair(cfg, closes, dff, growth, skipped)
    if built is not None:
        pairs.append(built[0])
        k = built[1]
    for name, spec in cfg["pairs"].items():
        if name != "BASKET":
            h = _holdout_pair(name, spec, cfg, closes, dff, skipped)
            if h is not None:
                pairs.append(h)
    return pairs, k


def _measured_cost(cfg, closes, dff) -> dict | None:
    """Latest RAM-vs-DRAM cost on the data in hand; None under 60 common days."""
    core, lev = cfg["live"]["core"], cfg["live"]["lev"]
    if core not in closes or lev not in closes:
        return None
    if len(ls.real_legs(closes[core], closes[lev])) < 60:
        return None
    spec = cfg["pairs"]["BASKET"]
    m = ls.observed_cost(closes[lev], closes[core], dff, float(spec["fee_lev"]), spec["leverage"])
    return {**m, "start": f"{m['start']:%Y-%m-%d}", "end": f"{m['end']:%Y-%m-%d}"}


def _run_grid(cfg, pairs, dff, p) -> tuple[pd.DataFrame, pd.DataFrame]:
    sizes = [float(x) for x in cfg["sizes"]]
    cost, delay = float(cfg["cost_per_side"]), int(cfg["delay"])
    tables = [run_pair(pr, sizes, cost, delay, p, dff) for pr in pairs]
    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLUMNS)
    basket = next((pr for pr in pairs if pr.name == "BASKET"), None)
    if basket is None or "nominal/as-is" not in basket.legs:
        return table, pd.DataFrame(columns=CYCLE_COLUMNS)
    drop = float(cfg["cycle_drop"])
    return table, cycle_table(basket, "nominal/as-is", sizes, cost, delay, p, dff, drop)


def _anomalies(cfg, pairs) -> dict[str, pd.Series]:
    thr = float(cfg["anomaly_abs_return"])
    out = {}
    for pr in pairs:
        out[pr.name] = ls.anomalies(pr.signal.pct_change().dropna(), thr)
        if "real" in pr.legs:
            out[f"{pr.name} leveraged fund"] = ls.anomalies(pr.legs["real"]["lev"], thr)
    return out


def _open_cycle(cfg, pairs) -> str | None:
    """Start of the basket's unfinished last cycle (not scored), or None."""
    basket = next((pr for pr in pairs if pr.name == "BASKET"), None)
    if basket is None:
        return None
    found = ls.cycles(basket.signal, float(cfg["cycle_drop"]))
    return f"{found[-1][0]:%Y-%m-%d}" if found and found[-1][1] is None else None


def _assemble(cfg, args, closes, dff, pairs, k, skipped, growth, p) -> tuple[pd.DataFrame, str]:
    table, cyc = _run_grid(cfg, pairs, dff, p)
    summ = summarize(table)
    spec = cfg["pairs"]["BASKET"]
    basket = next((pr for pr in pairs if pr.name == "BASKET"), None)
    if basket is not None:
        today = today_snapshot(
            basket.signal,
            dff,
            growth,
            [float(s) for s in cfg["sizes"]],
            spec["leverage"],
            _carry(spec),
            p,
            dram=closes.get(cfg["live"]["core"]),
        )
    else:
        today = pd.DataFrame({"state": ["n/a"], "inputs": ["basket not built"]}, index=["R1"])
    bad = table[table["status"] != "ok"][["pair", "scenario"]].drop_duplicates()
    skipped += [
        f"{r.pair} {r.scenario}: insufficient history for some rules" for r in bad.itertuples()
    ]
    last = max(c.index[-1] for c in closes.values())
    meta = {
        "data_date": f"{last:%Y-%m-%d}",
        "frozen_cost": float(cfg["observed_extra_cost"]),
        "measured": _measured_cost(cfg, closes, dff),
        "k": k,
        "skipped": skipped,
        "open_cycle": _open_cycle(cfg, pairs),
    }
    return table, report_md(meta, today, verdict(summ, cyc), summ, cyc, _anomalies(cfg, pairs))


def _main() -> None:
    import argparse

    import collect
    import fred
    import runmeta
    from etf_universe import RUN_CONFIG

    cfg = RUN_CONFIG["leverage_test"]
    ap = argparse.ArgumentParser(description="Test the RAM-style leveraged sleeve rules.")
    ap.add_argument("--as-of", type=ta.iso_date, default=None, help="YYYY-MM-DD: ignore later data")
    ap.add_argument("--refresh", action="store_true", help="skip the price cache")
    ap.add_argument("--stem", default=None, help="output path stem (default data/leverage_test)")
    args = ap.parse_args()

    p = lr.RuleParams(**{k: v for k, v in cfg["rules"].items() if k != "r6_cik"})
    px = collect._download(_tickers(cfg), "max", use_cache=not args.refresh)
    closes = collect.completed_closes(px, args.as_of)
    dff = fred.fetch_fred_series("DFF", as_of=args.as_of)
    skipped: list[str] = []
    growth = _growth(cfg, args.as_of, skipped)
    pairs, k = _build_pairs(cfg, closes, dff, growth, skipped)
    table, md = _assemble(cfg, args, closes, dff, pairs, k, skipped, growth, p)
    name = "leverage_test" if args.as_of is None else f"leverage_test_asof_{args.as_of}"
    stem = Path(args.stem or _ROOT / "data" / name)
    stem.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".md").write_text(md)
    meta = runmeta.run_meta(as_of=args.as_of, k=k, skipped=skipped)
    runmeta.write_sidecar(stem.with_suffix(".csv"), meta)
    print(md)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(_ROOT / "config"))
    _main()
