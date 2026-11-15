"""Apply the owner's written rules to the owner's holdings. Facts and arithmetic.

`config/target.yaml` holds the owner's target weights and rules (pure data, edited
by the owner, never written here). `config/holdings.yaml` holds what the owner
actually has. This module prints what the OWNER's rules imply per position
(HOLD / ADD / TRIM / SELL / WAIT, the rule that fired, from-% -> to-%) — the same
boundary as `src/edca.py`. It never invents a target weight and never puts a new
ticker into the mix; new tickers appear only as a candidate list the owner may copy
into target.yaml. The result of the rules is not advice; opinions stay in REPORT.md.

The page opens with a decision sheet (one row per position: the action, the rule
that fired, what would change it, the exit distance, the evidence prior), then what
changed since the previous review. A SELL is paired with the challengers the owner's
`replace_*` rules allow, named but never bought; a frozen position shows what the
gate rules would say if it were unfrozen. `<stem>_history.json` keeps each review's
actions by price date for that comparison.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import holdings  # noqa: E402
import price_check  # noqa: E402
import watch  # noqa: E402

TARGET_PATH = _ROOT / "config" / "target.yaml"
GATE_POLICIES = ("cash", "keep")
CLUSTER_POLICIES = ("wait", "warn")
AUTO_ENTRIES = ("pivot_above", "none")
NY_TZ = ZoneInfo("America/New_York")
US_CLOSE = time(16, 0)  # regular-session close, New York time (market hours, not a rule)
_EPS = 1e-9  # float tolerance for weight comparisons


def _now() -> datetime:
    """The clock, New York time. Tests monkeypatch it."""
    return datetime.now(NY_TZ)


_PACK_LOAD_ERRORS = (FileNotFoundError, ValueError, KeyError, OSError, pd.errors.ParserError)
LOW_COVERAGE_POLICIES = ("warn", "unknown")
PRIOR_ORDER = ("bottom", "middle", "top")  # worst first; "any" switches the rule off
QUALITY_ORDER = ("unreliable", "weak", "ok")
_TOP_KEYS = {"as_of", "note", "rules", "targets"}
_ROW_KEYS = {"ticker", "weight", "freeze", "wait_for", "exit_if", "on_gate_fail", "on_unknown"}


@dataclass(frozen=True)
class Rules:
    band_pp: float = 5.0
    min_growth: float = 0.0
    slow_growth: float = 0.07
    min_coverage: float = 0.5
    fund_cov_ok: float = 0.60
    fund_cov_weak: float = 0.35
    on_low_coverage: str = "warn"
    fresh_death_cross_days: int = 10
    on_gate_fail: str = "cash"
    on_unknown: str = "keep"
    max_pack_age_days: int = 14
    max_holdings_age_days: int = 7
    max_price_age_bdays: int = 3
    dust_usd: float = 5.0
    cluster_rho: float = 0.80
    max_cluster_pct: float = 50.0
    min_bets: float = 2.0
    on_cluster_cap: str = "wait"
    # what a challenger must be before review names it as a replacement for a SELL
    replace_prior_min: str = "middle"
    replace_lookthru_min: str = "weak"
    replace_min_profitable: float = 0.5
    replace_min_breadth: float = 0.5
    replace_other_cluster: bool = True
    replace_allow_slow: bool = False
    # a failed gate leg may have its own policy; unset falls back to on_gate_fail
    on_trend_fail: str | None = None
    on_business_fail: str | None = None
    # points of the account one position may lose at its exit level (None = no cap shown)
    max_loss_per_position_pp: float | None = None
    # auto_select: review rewrites the non-frozen target rows to the fresh selection
    # (owner, 2026-11-14), keeping each slot's weight; the levels of a fund it adds:
    auto_select: bool = False
    auto_entry: str = "pivot_above"  # pivot_above | none: wait_for close above the pivot above
    auto_stop_atr: float = 2.0  # exit_if close below the nearest pivot below - this x ATR14
    auto_max_blank_holdings: float = 0.05  # pack holdings_without_data_share above this blocks
    # a target is replaced only when a rival's business metric leads it by MORE than this
    # (decimal: 0.04 = 4 points; 0 = any lead). A target failing a gate or rule goes anyway.
    auto_min_edge: float = 0.0


@dataclass(frozen=True)
class TargetRow:
    ticker: str
    weight: float | None  # percent; None only when freeze
    freeze: bool = False
    wait_for: dict | None = None  # watch.py condition dict: ticker, when, level, note
    exit_if: dict | None = None
    on_gate_fail: str | None = None
    on_unknown: str | None = None


@dataclass(frozen=True)
class Target:
    as_of: str | None
    rules: Rules
    rows: list[TargetRow] = field(default_factory=list)
    note: str | None = None


def _rules(raw: object) -> Rules:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("`rules` must be a mapping")
    unknown = set(raw) - set(Rules.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown rules key(s): {sorted(unknown)}")
    r = Rules(**raw)
    for name in ("min_coverage", "fund_cov_ok", "fund_cov_weak"):
        if not 0 <= getattr(r, name) <= 1:
            raise ValueError(f"{name} must be within [0, 1], got {getattr(r, name)}")
    if r.fund_cov_weak > r.fund_cov_ok:
        raise ValueError(
            f"fund_cov_weak ({r.fund_cov_weak}) must not exceed fund_cov_ok ({r.fund_cov_ok})"
        )
    if r.on_low_coverage not in LOW_COVERAGE_POLICIES:
        raise ValueError(
            f"on_low_coverage must be one of {LOW_COVERAGE_POLICIES}, got {r.on_low_coverage!r}"
        )
    for name in (
        "band_pp",
        "dust_usd",
        "fresh_death_cross_days",
        "max_pack_age_days",
        "max_holdings_age_days",
        "max_price_age_bdays",
    ):
        if getattr(r, name) < 0:
            raise ValueError(f"{name} must be >= 0, got {getattr(r, name)}")
    for name in ("on_gate_fail", "on_unknown"):
        if getattr(r, name) not in GATE_POLICIES:
            raise ValueError(f"{name} must be one of {GATE_POLICIES}, got {getattr(r, name)!r}")
    if not 0 <= r.cluster_rho <= 1:
        raise ValueError(f"cluster_rho must be within [0, 1], got {r.cluster_rho}")
    if not 0 <= r.max_cluster_pct <= 100:
        raise ValueError(f"max_cluster_pct must be within [0, 100], got {r.max_cluster_pct}")
    if r.min_bets < 1:
        raise ValueError(f"min_bets must be >= 1, got {r.min_bets}")
    if r.on_cluster_cap not in CLUSTER_POLICIES:
        raise ValueError(
            f"on_cluster_cap must be one of {CLUSTER_POLICIES}, got {r.on_cluster_cap!r}"
        )
    for name, allowed in (
        ("replace_prior_min", ("top", "middle", "any")),
        ("replace_lookthru_min", ("ok", "weak", "any")),
    ):
        if getattr(r, name) not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {getattr(r, name)!r}")
    for name in ("replace_min_profitable", "replace_min_breadth"):
        v = getattr(r, name)
        if isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 1:
            raise ValueError(f"{name} must be within [0, 1], got {v!r}")
    for name in ("on_trend_fail", "on_business_fail"):
        v = getattr(r, name)
        if v is not None and v not in GATE_POLICIES:
            raise ValueError(f"{name} must be one of {GATE_POLICIES}, got {v!r}")
    cap = r.max_loss_per_position_pp
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int | float) or cap <= 0):
        raise ValueError(f"max_loss_per_position_pp must be a number > 0, got {cap!r}")
    if not isinstance(r.replace_allow_slow, bool):
        raise ValueError(f"replace_allow_slow must be true or false, got {r.replace_allow_slow!r}")
    if not isinstance(r.replace_other_cluster, bool):
        raise ValueError(
            f"replace_other_cluster must be true or false, got {r.replace_other_cluster!r}"
        )
    if not isinstance(r.auto_select, bool):
        raise ValueError(f"auto_select must be true or false, got {r.auto_select!r}")
    if r.auto_entry not in AUTO_ENTRIES:
        raise ValueError(f"auto_entry must be one of {AUTO_ENTRIES}, got {r.auto_entry!r}")
    k = r.auto_stop_atr
    if isinstance(k, bool) or not isinstance(k, int | float) or k <= 0:
        raise ValueError(f"auto_stop_atr must be a number > 0, got {k!r}")
    v = r.auto_max_blank_holdings
    if isinstance(v, bool) or not isinstance(v, int | float) or not 0 <= v <= 1:
        raise ValueError(f"auto_max_blank_holdings must be within [0, 1], got {v!r}")
    e = r.auto_min_edge
    if isinstance(e, bool) or not isinstance(e, int | float) or not 0 <= e <= 1:
        raise ValueError(f"auto_min_edge must be within [0, 1] (0.04 = 4 points), got {e!r}")
    return r


def _condition(ticker: str, role: str, raw: object) -> dict | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{ticker} {role}: must be a mapping")
    kind = raw.get("when")
    if kind not in watch.KINDS:
        raise ValueError(f"{ticker} {role}: `when` must be in {watch.KINDS}, got {kind!r}")
    level = raw.get("level")
    if kind not in watch.COMPUTED_KINDS:
        if level is None:
            raise ValueError(f"{ticker} {role} ({kind}) needs a `level`")
        level = float(level)
    return {"ticker": ticker, "when": kind, "level": level, "note": role}


def _row(i: int, raw: object) -> TargetRow:
    if not isinstance(raw, dict):
        raise ValueError(f"target {i}: must be a mapping")
    unknown = set(raw) - _ROW_KEYS
    if unknown:
        raise ValueError(f"target {i}: unknown key(s) {sorted(unknown)}")
    ticker = str(raw.get("ticker", "")).strip().upper()
    if not ticker:
        raise ValueError(f"target {i}: needs a ticker")
    if ticker == "CASH":
        raise ValueError("CASH is the remainder to 100, not a target row")
    freeze = bool(raw.get("freeze", False))
    weight = raw.get("weight")
    if freeze:
        if weight is not None:
            raise ValueError(f"{ticker}: `freeze` and `weight` together are an error")
    else:
        if weight is None:
            raise ValueError(f"{ticker}: needs a `weight` (or `freeze: true`)")
        weight = float(weight)
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError(f"{ticker}: weight must be a finite number > 0, got {weight}")
    policies = {}
    for name in ("on_gate_fail", "on_unknown"):
        v = raw.get(name)
        if v is not None and v not in GATE_POLICIES:
            raise ValueError(f"{ticker}: {name} must be one of {GATE_POLICIES}, got {v!r}")
        policies[name] = v
    return TargetRow(
        ticker=ticker,
        weight=weight,
        freeze=freeze,
        wait_for=_condition(ticker, "wait_for", raw.get("wait_for")),
        exit_if=_condition(ticker, "exit_if", raw.get("exit_if")),
        **policies,
    )


def load_target(path: Path | str | None = None) -> Target:
    """Parse target.yaml. Raises ValueError on anything malformed or out of range."""
    return load_target_text(Path(path or TARGET_PATH).read_text())


def load_target_text(text: str) -> Target:
    """Parse the text of a target file (see `load_target`)."""
    doc = yaml.safe_load(text) or {}
    if not isinstance(doc, dict):
        raise ValueError("target file must be a mapping")
    unknown = set(doc) - _TOP_KEYS
    if unknown:
        raise ValueError(f"unknown top-level key(s): {sorted(unknown)}")
    if "targets" not in doc:
        raise ValueError("target file has no `targets` key (use `targets: []` for all cash)")
    raw_rows = doc["targets"] or []
    if not isinstance(raw_rows, list):
        raise ValueError("`targets` must be a list")
    rows = [_row(i, r) for i, r in enumerate(raw_rows)]
    tickers = [r.ticker for r in rows]
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"duplicate tickers in targets: {tickers}")
    total = sum(r.weight for r in rows if r.weight is not None)
    if total > 100 + 1e-9:
        raise ValueError(f"non-frozen weights sum to {total}, over 100")
    as_of = doc.get("as_of")
    return Target(
        as_of=None if as_of is None else str(as_of),
        rules=_rules(doc.get("rules")),
        rows=rows,
        note=None if doc.get("note") is None else str(doc["note"]),
    )


# ------------------------------------------------------------------------- gate
def _num(frame: pd.DataFrame | None, key: str, col: str) -> float:
    """Cell as float; absent frame / row / column, or a non-number, is NaN."""
    if frame is None or col not in frame.columns or key not in frame.index:
        return float("nan")
    v = frame.loc[key, col]
    if isinstance(v, pd.Series):
        v = v.iloc[0]
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _val(x: float) -> float | None:
    return None if np.isnan(x) else x


def business_gate(
    ticker: str,
    fundamentals: pd.DataFrame | None,
    facts: pd.DataFrame | None,
    rules: Rules,
    constituents: pd.DataFrame | None = None,
) -> dict:
    """Business-demand gate from consensus look-through revenue growth (spec section 7).

    Own row first; when its coverage is short and the fund is a leveraged one whose
    `letf_underlying` is in the pack, the underlying's row is used (`via`).

    `fund_cov` = share of the fund the look-through sees; `lookthru_quality` tiers it
    (`fund_cov_ok` / `fund_cov_weak`). `metric_lo` is the worst case: the unseen part
    grows at the worst consensus growth among the fund's own visible holdings (that
    row's constituents; floored at 0 from above, i.e. never better than flat). With
    `on_low_coverage: unknown`, an `unreliable` tier makes the business status
    `unknown`; with `warn` (default) the status is unchanged.
    """
    g, c = "est_rev_growth_1y_lookthru", "est_rev_growth_1y_lookthru_cov"
    row, via = ticker, None
    own_cov = _num(fundamentals, ticker, c)
    if np.isnan(own_cov) or own_cov < rules.min_coverage:
        und = None
        if facts is not None and "letf_underlying" in facts.columns and ticker in facts.index:
            und = facts.loc[ticker, "letf_underlying"]
        if isinstance(und, str) and und and fundamentals is not None and und in fundamentals.index:
            row, via = und, und
    metric = _num(fundamentals, row, g)
    cov = _num(fundamentals, row, c)
    fund_cov = _num(fundamentals, row, "weight_covered") * cov
    if np.isnan(fund_cov):
        quality = "unknown"
    elif fund_cov >= rules.fund_cov_ok:
        quality = "ok"
    elif fund_cov >= rules.fund_cov_weak:
        quality = "weak"
    else:
        quality = "unreliable"
    metric_lo = float("nan")
    if constituents is not None and not (np.isnan(metric) or np.isnan(fund_cov)):
        growth = pd.Series(dtype=float)
        if {"etf", "est_rev_growth_1y"} <= set(constituents.columns):
            growth = pd.to_numeric(
                constituents.loc[constituents["etf"] == row, "est_rev_growth_1y"],
                errors="coerce",
            ).dropna()
        if not growth.empty:
            worst = min(float(growth.min()), 0.0)
            metric_lo = fund_cov * metric + (1 - fund_cov) * worst
    if np.isnan(metric) or np.isnan(cov) or cov < rules.min_coverage:
        status = "unknown"
    elif metric > rules.min_growth:
        status = "pass"
    else:
        status = "fail"
    flip = None
    if status == "fail":
        flip = f"consensus > {rules.min_growth:.0%} (now {metric:+.1%})"
    if rules.on_low_coverage == "unknown" and quality == "unreliable" and status != "unknown":
        status = "unknown"
        flip = (
            f"look-through coverage > {rules.fund_cov_weak:.0%} of the fund "
            f"(now {fund_cov:.0%}; on_low_coverage: unknown)"
        )
    return {
        "metric": _val(metric),
        "cov": _val(cov),
        "via": via,
        "fund_cov": _val(fund_cov),
        "lookthru_quality": quality,
        "metric_lo": _val(metric_lo),
        "breadth": _val(_num(fundamentals, row, "est_eps_up90_1y_share")),
        "trailing": _val(_num(fundamentals, row, "rev_growth_lookthru")),
        "profitable": _val(_num(fundamentals, row, "profitable_share_of_covered")),
        "status": status,
        "slow": bool(status == "pass" and metric < rules.slow_growth),
        "flip": flip,
    }


def trend_status(
    close_vs_sma200: float | None,
    cross_dir: str | None,
    cross_days: int | None,
    rules: Rules,
) -> tuple[str, list[str]]:
    """Trend veto: below SMA200, or a death cross within `fresh_death_cross_days`."""
    if close_vs_sma200 is None or np.isnan(close_vs_sma200):
        return "unknown", []
    fail = []
    if close_vs_sma200 <= 0:
        fail.append("below_sma200")
    if (
        cross_dir == "down"
        and cross_days is not None
        and cross_days <= rules.fresh_death_cross_days
    ):
        fail.append("fresh_death_cross")
    return ("fail" if fail else "pass"), fail


def trend_gate(close: pd.Series, rules: Rules, sma_window: int = 200, fast: int = 50) -> dict:
    """Trend gate from daily closes (trailing NaN bars dropped first)."""
    px = close.dropna()
    out: dict = {
        "last_close": None,
        "bar_date": None,
        "sma200": None,
        "close_vs_sma200": None,
        "cross_dir": None,
        "cross_days": None,
        "status": "unknown",
        "fail": [],
        "flip": None,
    }
    if px.empty:
        return out
    last = float(px.iloc[-1])
    out["last_close"] = last
    out["bar_date"] = str(px.index[-1].date())
    ma = ta.sma(px, sma_window).iloc[-1]
    if np.isnan(ma):
        return out
    out["sma200"] = float(ma)
    out["close_vs_sma200"] = last / float(ma) - 1
    cross = ta.last_ma_cross(px, fast, sma_window)
    out["cross_dir"] = cross["direction"]
    out["cross_days"] = cross["days_since"]
    out["status"], out["fail"] = trend_status(
        out["close_vs_sma200"], out["cross_dir"], out["cross_days"], rules
    )
    flips = []
    if "below_sma200" in out["fail"]:
        flips.append(f"close > {ma:.2f} (SMA200, {float(ma) / last - 1:+.1%})")
    if "fresh_death_cross" in out["fail"]:
        days, fresh = int(out["cross_days"]), rules.fresh_death_cross_days
        flips.append(
            f"death cross {days} sessions ago (≤ {fresh}); "
            f"clears after {fresh - days + 1} more sessions or SMA50 > SMA200"
        )
    out["flip"] = "; ".join(flips) or None
    return out


_TREND_REASON = {
    "below_sma200": "gate_fail_trend",
    "fresh_death_cross": "gate_fail_death_cross",
}


def fail_policy(rules: Rules, reasons: list[str]) -> str:
    """'cash' or 'keep' for a failed gate: each failing leg has its own policy
    (`on_business_fail`, `on_trend_fail`; unset = `on_gate_fail`) and one 'cash' decides.

    The trend leg covers both of its reasons (below the SMA200, a fresh death cross).
    """
    legs = []
    if "gate_fail_business" in reasons:
        legs.append(rules.on_business_fail or rules.on_gate_fail)
    if any(r != "gate_fail_business" for r in reasons):
        legs.append(rules.on_trend_fail or rules.on_gate_fail)
    return "keep" if legs and all(p == "keep" for p in legs) else "cash"


def gate_verdict(business: dict, trend: dict) -> tuple[str, list[str]]:
    """Any fail -> fail (even if the other leg is unknown); else any unknown -> unknown."""
    reasons = []
    if business["status"] == "fail":
        reasons.append("gate_fail_business")
    reasons += [_TREND_REASON[f] for f in trend["fail"]]
    if reasons:
        return "fail", reasons
    if "unknown" in (business["status"], trend["status"]):
        return "unknown", []
    return "pass", []


def gate(
    ticker: str,
    close: pd.Series | None,
    fundamentals: pd.DataFrame | None,
    facts: pd.DataFrame | None,
    rules: Rules,
    constituents: pd.DataFrame | None = None,
) -> dict:
    business = business_gate(ticker, fundamentals, facts, rules, constituents)
    trend = trend_gate(close if close is not None else pd.Series(dtype=float), rules)
    verdict, reasons = gate_verdict(business, trend)
    return {"business": business, "trend": trend, "verdict": verdict, "reasons": reasons}


GATE_COLS = [
    "verdict",
    "metric",
    "via",
    "cov",
    "fund_cov",
    "lookthru_quality",
    "metric_lo",
    "breadth",
    "trailing",
    "profitable",
    "slow",
    "close_vs_sma200",
    "cross_dir",
    "cross_days",
    "flip",
]


def gate_table(gates: Mapping[str, dict], tickers: list[str]) -> pd.DataFrame:
    """Section 1 rows, index = tickers. `cross_days` is a nullable integer (sessions)."""
    rows = []
    for t in tickers:
        g = gates[t]
        b, tr = g["business"], g["trend"]
        flips = [x for x in (b["flip"], tr["flip"]) if x]
        rows.append(
            {
                "verdict": g["verdict"],
                "metric": b["metric"],
                "via": b["via"],
                "cov": b["cov"],
                "fund_cov": b["fund_cov"],
                "lookthru_quality": b["lookthru_quality"],
                "metric_lo": b["metric_lo"],
                "breadth": b["breadth"],
                "trailing": b["trailing"],
                "profitable": b["profitable"],
                "slow": b["slow"],
                "close_vs_sma200": tr["close_vs_sma200"],
                "cross_dir": tr["cross_dir"],
                "cross_days": tr["cross_days"],
                "flip": "; ".join(flips) or None,
            }
        )
    out = pd.DataFrame(rows, index=pd.Index(tickers, name="ticker"), columns=GATE_COLS)
    out["cross_days"] = pd.to_numeric(out["cross_days"], errors="coerce").astype("Int64")
    return out


_CUR_COLS = ["shares", "price_usd", "value_usd", "current_pct"]


def current_weights(
    positions: pd.DataFrame, prices: Mapping[str, float], cash: float | None
) -> tuple[pd.DataFrame, float]:
    """Frame indexed by ticker (shares, price_usd, value_usd, current_pct) and total USD.

    `current_pct` is value / (positions + cash) x 100, so the rows plus the cash share
    sum to 100. A ticker with shares > 0 and no usable price raises ValueError naming
    every such ticker. An all-cash account gives an empty frame and total = cash.
    """
    cash_v = float(cash) if cash is not None else 0.0
    if positions.empty:
        empty = pd.DataFrame({c: pd.Series(dtype=float) for c in _CUR_COLS})
        return empty.rename_axis("ticker"), cash_v
    pos = positions.copy()
    shares = pd.to_numeric(pos["shares"], errors="coerce").astype(float)
    bad = [str(t) for t in pos.index[~np.isfinite(shares) | (shares < 0)]]
    if bad:
        raise ValueError(f"shares must be a finite number >= 0 for: {bad}")
    pos["shares"] = shares
    pos["cost_usd"] = pd.to_numeric(pos["cost_usd"], errors="coerce").astype(float)
    marked = holdings.mark_to_prices(pos, prices)
    held = pos["shares"] > 0
    missing = [str(t) for t in pos.index[held & marked["price_usd"].isna()]]
    if missing:
        raise ValueError(f"no fresh price for held ticker(s): {missing}")
    out = pd.DataFrame(index=pos.index)
    out["shares"] = pos["shares"]
    out["price_usd"] = marked["price_usd"]
    out["value_usd"] = marked["value_usd"].where(held, 0.0).fillna(0.0)
    total = float(out["value_usd"].sum()) + cash_v
    out["current_pct"] = out["value_usd"] / total * 100 if total > 0 else 0.0
    return out, total


def evaluate_conditions(
    target: Target,
    closes: pd.DataFrame,
    breadth: Mapping[str, float] | None,
    breadth_date: str | None,
    highs: pd.DataFrame | None = None,
    lows: pd.DataFrame | None = None,
) -> dict[tuple[str, str], dict]:
    """Key (ticker, 'wait_for' | 'exit_if') -> met / distance / level / error / when.

    `met` is None when watch.check could not evaluate the condition (see `error`).
    Latest close only (lookback=1). `distance` is None for breadth conditions.
    `highs` / `lows` are needed only by a `close_below_chandelier` condition, whose
    `level` comes back as that day's trailing level.
    """
    conds = [c for r in target.rows for c in (r.wait_for, r.exit_if) if c is not None]
    if not conds:
        return {}
    res = watch.check(
        conds, closes, breadth, breadth_date=breadth_date, lookback=1, highs=highs, lows=lows
    )

    def _get(row: pd.Series, key: str):
        v = row.get(key)
        return None if v is None or pd.isna(v) else v

    out: dict[tuple[str, str], dict] = {}
    for c, (_, row) in zip(conds, res.iterrows(), strict=True):
        err = _get(row, "error")
        met = _get(row, "met_latest")
        level = _get(row, "level")
        if level is None:
            level = c["level"]
        dist = _get(row, "distance")
        out[(c["ticker"], c["note"])] = {
            "met": None if err is not None or met is None else bool(met),
            "distance": None if dist is None else float(dist),
            "level": None if level is None else float(level),
            "error": None if err is None else str(err),
            "when": c["when"],
        }
    return out


_SECONDARY_REASONS = ("dust", "condition_error")  # recorded, never the primary reason


def effective_targets(
    cur: pd.DataFrame,
    target: Target,
    gates: Mapping[str, dict],
    conds: Mapping[tuple[str, str], dict],
) -> pd.DataFrame:
    """Spec section 8 effective-target table, first matching rule wins.

    `cur` is the `current_weights` frame (shares, value_usd, current_pct). Index =
    positions with shares > 0 (cur order) then targeted tickers without shares (target
    order). Held means shares > 0 and a value of at least `rules.dust_usd`: a smaller
    *dust* position counts as not held for these rules (so `wait_for` / `exit_if` act
    as entry rules), keeps its real current_pct, and gets reason `dust`.
    Columns: held, shares, value_usd, current_pct (0 without shares), target_pct (NaN
    when not targeted or frozen), effective_pct, reasons (every reason that applies,
    primary first), primary_reason (None when the plain target applies; never `dust` or
    `condition_error`). A ticker missing from `gates` counts as verdict 'unknown'. An
    unevaluable condition (met None) counts as not met and adds `condition_error`,
    which never changes the effective target by itself.
    """
    rules = target.rules
    rows = {r.ticker: r for r in target.rows}
    owned = [t for t in cur.index if cur.loc[t, "shares"] > 0]
    order = owned + [t for t in rows if t not in owned]
    recs = []
    for t in order:
        row = rows.get(t)
        has = t in owned
        shares = float(cur.loc[t, "shares"]) if has else 0.0
        value = float(cur.loc[t, "value_usd"]) if has else 0.0
        cur_pct = float(cur.loc[t, "current_pct"]) if has else 0.0
        dust = has and value < rules.dust_usd
        held = has and not dust
        wait = conds.get((t, "wait_for")) if row and row.wait_for else None
        stop = conds.get((t, "exit_if")) if row and row.exit_if else None
        stop_met = bool(stop and stop["met"])
        has_entry = row is not None and row.wait_for is not None
        entry_ok = not has_entry or bool(wait and wait["met"])
        errored = (has_entry and not (wait and wait["met"] is not None)) or (
            row is not None and row.exit_if is not None and not (stop and stop["met"] is not None)
        )
        g = gates.get(t, {"verdict": "unknown", "reasons": []})
        if g["verdict"] == "fail":
            gate_reasons = list(g["reasons"])
            policy = (row.on_gate_fail if row else None) or fail_policy(rules, gate_reasons)
        elif g["verdict"] == "unknown":
            gate_reasons = ["gate_unknown"]
            policy = (row.on_unknown if row else None) or rules.on_unknown
        else:
            gate_reasons, policy = [], "keep"

        frozen = row is not None and row.freeze
        reasons: list[str] = []
        if frozen:
            reasons.append("frozen")
        if row is None:
            reasons.append("not_in_target")
        if held and stop_met:
            reasons.append("stop_hit")
        if not held and not frozen:
            if stop_met:
                reasons.append("in_stop_zone")
            if not entry_ok:
                reasons.append("waiting")
        reasons += gate_reasons
        if dust:
            reasons.append("dust")
        if errored:
            reasons.append("condition_error")
        primary = next((r for r in reasons if r not in _SECONDARY_REASONS), None)

        weight = None if row is None or row.freeze else row.weight
        if frozen:
            eff = cur_pct
        elif weight is None or (held and stop_met):
            eff = 0.0
        elif held:
            eff = float(weight) if not gate_reasons or policy == "keep" else 0.0
        elif stop_met or not entry_ok or gate_reasons:
            eff = 0.0
        else:
            eff = float(weight)
        recs.append(
            {
                "ticker": t,
                "held": held,
                "shares": shares,
                "value_usd": value,
                "current_pct": cur_pct,
                "target_pct": np.nan if weight is None else float(weight),
                "effective_pct": eff,
                "reasons": reasons,
                "primary_reason": primary,
            }
        )
    cols = ["ticker", "held", "shares", "value_usd", "current_pct", "target_pct"]
    df = pd.DataFrame(
        recs, columns=[*cols, "effective_pct", "reasons", "primary_reason"]
    ).set_index("ticker")
    df["held"] = df["held"].astype(bool)
    return df


def _cash_row(cur_sum: float, eff_sum: float, to_sum: float) -> dict:
    """The CASH row of the action table from the ticker rows' summed current / effective / to
    weights (percent). Shared by `actions` and `apply_cluster_cap`."""
    cash_cur = _clip0(100.0 - cur_sum)
    cash_eff = _clip0(100.0 - eff_sum)
    cash_to = _clip0(100.0 - to_sum)
    short = cash_eff < -_EPS
    return {
        "ticker": "CASH",
        "held": False,
        "shares": np.nan,
        "value_usd": np.nan,
        "current_pct": cash_cur,
        "target_pct": np.nan,
        "effective_pct": cash_eff,
        "reasons": ["cash_shortfall"] if short else [],
        "primary_reason": "cash_shortfall" if short else None,
        "gap_pp": _clip0(cash_eff - cash_cur),
        "action": None,
        "from_pct": cash_cur,
        "to_pct": cash_to,
        "trade_usd": 0.0,
        "trade_shares": 0.0,
    }


def actions(
    eff: pd.DataFrame, prices: Mapping[str, float], total_usd: float, band_pp: float
) -> pd.DataFrame:
    """Spec section 8 action table on top of `effective_targets`.

    Adds gap_pp (effective - current), action (HOLD / ADD / TRIM / SELL / WAIT /
    FROZEN), from_pct (current), to_pct (effective for ADD / TRIM / SELL, else the
    current weight), trade_usd (cents; exactly 0.0 for HOLD / WAIT / FROZEN) and
    trade_shares (trade_usd / price, NaN without a price). A SELL is the whole
    position, exactly: trade_shares = -shares held and trade_usd = -value_usd (eff's
    columns), never a rounded USD divided by the price. `|gap| == band_pp` is HOLD
    for a held ticker. A first entry (not held, effective > 0) is always ADD, whatever
    the band, so a target smaller than the band is still bought.
    The appended CASH row has current_pct = 100 - sum of the ticker rows' current_pct,
    effective_pct = 100 - sum of their effective_pct (the cash target), gap_pp, to_pct =
    100 - sum of the ticker rows' to_pct (the cash left after the listed trades, which
    differs from the cash target when a HOLD sits inside the band), no action (None)
    and trade_usd / trade_shares 0.0; held False, target_pct NaN. CASH values within
    float noise of 0 are exactly 0.0 (never "-0.00"). Reasons are empty unless the
    CASH effective weight is negative (the owner's weights plus frozen holdings exceed
    100): then reasons == ["cash_shortfall"] and primary_reason the same. The weights
    are never rescaled. A non-finite current / effective weight on a ticker row raises
    ValueError naming it.
    """
    nonfinite = [
        str(t)
        for t, r in eff.iterrows()
        if not (np.isfinite(r["current_pct"]) and np.isfinite(r["effective_pct"]))
    ]
    if nonfinite:
        raise ValueError(f"non-finite current / effective weight for: {nonfinite}")
    recs = []
    for t, r in eff.iterrows():
        cur, e = float(r["current_pct"]), float(r["effective_pct"])
        gap = e - cur
        if r["primary_reason"] == "frozen":
            act = "FROZEN"
        elif e == 0 and r["held"]:
            act = "SELL"
        elif e == 0:
            act = "WAIT"
        elif not r["held"]:
            act = "ADD"  # first entry (effective > 0) bypasses the band
        elif abs(gap) <= band_pp + _EPS:
            act = "HOLD"
        else:
            act = "ADD" if gap > 0 else "TRIM"
        trades = act in ("ADD", "TRIM", "SELL")
        px = prices.get(str(t))
        priced = px is not None and not pd.isna(px) and px > 0
        if act == "SELL":  # all of it: exact shares, not a rounded USD over the price
            usd, shares = -float(r["value_usd"]), -float(r["shares"])
        else:
            usd = round(gap * total_usd / 100, 2) if trades else 0.0
            shares = usd / px if priced else np.nan
        recs.append(
            {
                "ticker": t,
                **r.to_dict(),
                "gap_pp": gap,
                "action": act,
                "from_pct": cur,
                "to_pct": e if trades else cur,
                "trade_usd": usd,
                "trade_shares": shares,
            }
        )
    recs.append(
        _cash_row(
            float(eff["current_pct"].sum()),
            float(eff["effective_pct"].sum()),
            sum(rec["to_pct"] for rec in recs),
        )
    )
    return pd.DataFrame(recs).set_index("ticker")


def _clip0(x: float) -> float:
    """Float noise around zero (e.g. 100 - 100.00000000000001) as exactly 0.0."""
    return 0.0 if abs(x) < _EPS else x


def clusters(tickers: list[str], corr: pd.DataFrame | None, rho: float) -> dict[str, int]:
    """Connected components of the graph 'correlation >= rho' (no scipy). A ticker missing
    from `corr`, or `corr` None, is its own cluster. Ids 0..k-1 by first appearance."""
    uniq = list(dict.fromkeys(str(t) for t in tickers))
    parent = {t: t for t in uniq}

    def find(t: str) -> str:
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for i, a in enumerate(uniq):
        for b in uniq[i + 1 :]:
            c = _pair_corr(corr, a, b)
            if np.isfinite(c) and c >= rho:
                parent[find(b)] = find(a)
    ids: dict[str, int] = {}
    out: dict[str, int] = {}
    for t in uniq:
        out[t] = ids.setdefault(find(t), len(ids))
    return out


def concentration(weights: Mapping[str, float], cluster_of: Mapping[str, int]) -> dict:
    """Cluster exposure of a mix. `weights` are percent of the account (CASH ignored; a ticker
    without a cluster id is its own). Returns cluster_pct {id: pct}, members {id: [tickers]},
    max_cluster_pct, invested_pct (sum of cluster_pct) and enb = 1 / sum(share of the
    invested part)^2 (NaN when nothing is invested)."""
    pct: dict[int, float] = {}
    members: dict[int, list[str]] = {}
    nxt = max(cluster_of.values(), default=-1) + 1
    for t, w in weights.items():
        if t == holdings.CASH or not w:
            continue
        cid = cluster_of.get(t)
        if cid is None:
            cid, nxt = nxt, nxt + 1
        pct[cid] = pct.get(cid, 0.0) + float(w)
        members.setdefault(cid, []).append(str(t))
    invested = sum(pct.values())
    enb = 1.0 / sum((v / invested) ** 2 for v in pct.values()) if invested > 0 else float("nan")
    return {
        "cluster_pct": pct,
        "members": members,
        "max_cluster_pct": max(pct.values(), default=0.0),
        "invested_pct": invested,
        "enb": enb,
    }


def apply_cluster_cap(
    acts: pd.DataFrame,
    cluster_of: Mapping[str, int],
    rules: Rules,
    total_usd: float,
    prices: Mapping[str, float],
) -> pd.DataFrame:
    """Theme cap. With `on_cluster_cap == "wait"`, walk the ADD rows in the `acts` index
    order — held positions first (holdings.yaml order), then targets not held (target.yaml
    order), as `effective_targets` builds it: an ADD whose cluster total would be above
    `max_cluster_pct` becomes WAIT (effective = to = current, gap 0, no trade, reason
    `cluster_cap` added and made primary). The total is post-trade: every non-ADD row of
    the cluster at its `to_pct` (HOLD / FROZEN / WAIT at current, TRIM / SELL at effective),
    the ADDs already accepted earlier in the walk at their `to_pct` (= effective), the ADDs
    not yet reached at current_pct, plus this ADD's own effective_pct (so the first ADD that
    fits stays, the one that tips it over waits). Held positions already over the cap are
    not trimmed. The CASH row is recomputed. "warn" returns `acts` unchanged.
    `total_usd` / `prices` are unused: a WAIT trades nothing."""
    if rules.on_cluster_cap != "wait":
        return acts
    out = acts.copy()
    tick = [t for t in out.index if t != "CASH"]
    changed = False
    adds = [t for t in tick if out.loc[t, "action"] == "ADD"]
    # running post-trade weight per ticker: ADDs not yet reached sit at their current weight
    running = {str(t): float(out.loc[t, "current_pct" if t in adds else "to_pct"]) for t in tick}
    for t in adds:
        cid = cluster_of.get(str(t))
        if cid is None:
            continue
        total = sum(w for m, w in running.items() if cluster_of.get(m) == cid)
        cur = float(out.loc[t, "current_pct"])
        eff = float(out.loc[t, "effective_pct"])
        if total - cur + eff <= rules.max_cluster_pct + _EPS:
            running[str(t)] = eff
            continue
        out.loc[t, ["effective_pct", "to_pct"]] = cur
        out.loc[t, "gap_pp"] = 0.0
        out.loc[t, "action"] = "WAIT"
        out.loc[t, "trade_usd"] = 0.0
        out.loc[t, "trade_shares"] = 0.0
        old = _reason_list(out.loc[t, "reasons"])
        out.at[t, "reasons"] = ["cluster_cap", *[r for r in old if r != "cluster_cap"]]
        out.loc[t, "primary_reason"] = "cluster_cap"
        changed = True
    if changed and "CASH" in out.index:
        cash = _cash_row(
            float(out.loc[tick, "current_pct"].sum()),
            float(out.loc[tick, "effective_pct"].sum()),
            float(out.loc[tick, "to_pct"].sum()),
        )
        for k, v in cash.items():
            if k == "ticker":
                continue
            if k == "reasons":
                out.at["CASH", k] = v
            else:
                out.loc["CASH", k] = v
    return out


STOP_RISK_COLS = [
    "weight_pct",
    "target_pct",
    "price",
    "exit_level",
    "dist_to_exit",
    "loss_at_exit_pp",
    "loss_at_target_pp",
    "risk_cap_pct",
    "trail_ref",
    "note",
]
# exit conditions that are a price floor
_FLOOR_KINDS = ("close_below", "close_below_sma200", "close_below_chandelier")


def stop_risk(
    act: pd.DataFrame,
    conds: Mapping[tuple[str, str], dict] | None,
    prices: Mapping[str, float],
    trail: Mapping[str, float] | None = None,
    max_loss_pp: float | None = None,
) -> pd.DataFrame:
    """What the owner's exit_if levels bound, per position held or targeted. Arithmetic.

    One row per ticker of the action table with weight after the listed trades
    (`weight_pct` = to_pct) or a target weight; never CASH.
      exit_level         the exit_if price (a close_below level, or the SMA200 the
                         condition resolved to); blank when there is none
      dist_to_exit       exit_level / last close - 1 (how far the close must fall)
      loss_at_exit_pp    weight_pct x dist_to_exit: points of the account lost if the
                         position is sold exactly at the level (a gap through it loses more)
      loss_at_target_pp  the same at the full target weight, as if entered at the last close
      risk_cap_pct       with `max_loss_pp` (the owner's max_loss_per_position_pp): the weight
                         at which a sale at the exit level loses exactly that many points;
                         blank without the rule or without an exit level
      trail_ref          the pack's chandelier_stop for comparison: a fact, not the owner's rule
      note               no_exit_rule | exit_not_a_price_floor | exit_level_reached
    """
    recs = []
    for t, r in act.iterrows():
        t = str(t)
        weight = float(r["to_pct"])
        target = float(r["target_pct"]) if pd.notna(r["target_pct"]) else np.nan
        if t == holdings.CASH or not (weight > 0 or target > 0):
            continue
        price = prices.get(t)
        price = float(price) if price is not None and pd.notna(price) and price > 0 else np.nan
        cond = (conds or {}).get((t, "exit_if"))
        level, note = np.nan, None
        if cond is None:
            note = "no_exit_rule"
        elif cond.get("when") not in _FLOOR_KINDS or cond.get("level") is None:
            note = "exit_not_a_price_floor"
        else:
            level = float(cond["level"])
        dist = level / price - 1 if np.isfinite(level) and np.isfinite(price) else np.nan
        if np.isfinite(dist) and dist >= 0:
            dist, note = 0.0, "exit_level_reached"
        cap = np.nan
        if max_loss_pp is not None and np.isfinite(dist) and dist < 0:
            cap = min(100.0, max_loss_pp / -dist)
        recs.append(
            {
                "ticker": t,
                "weight_pct": weight,
                "target_pct": target,
                "price": price,
                "exit_level": level,
                "dist_to_exit": dist,
                "loss_at_exit_pp": _clip0(weight * dist),
                "loss_at_target_pp": _clip0(target * dist),
                "risk_cap_pct": cap,
                "trail_ref": (trail or {}).get(t, np.nan),
                "note": note,
            }
        )
    out = pd.DataFrame(recs, columns=["ticker", *STOP_RISK_COLS])
    return out.set_index("ticker")


def stop_risk_totals(table: pd.DataFrame) -> dict:
    """Sums of a `stop_risk` table: what the exit rules bound and what they do not.

    loss_at_exit_pp / loss_at_target_pp add every bounded row (as if all exits were hit
    together); bounded_pct / unbounded_pct split the weight after trades by whether an
    exit level covers it; `unbounded` names the held tickers without one, and
    `targets_without_exit` the targets not entered yet that have none either
    (loss_at_target_pp leaves those out: nothing bounds them).
    """
    if table.empty:
        return {
            "loss_at_exit_pp": 0.0,
            "loss_at_target_pp": 0.0,
            "bounded_pct": 0.0,
            "unbounded_pct": 0.0,
            "unbounded": [],
            "targets_without_exit": [],
            "over_risk_cap": [],
            "any_exit": False,
        }
    has_exit = table["exit_level"].notna()
    open_rows = table[~has_exit & (table["weight_pct"] > 0)]
    waiting = table[~has_exit & ~(table["weight_pct"] > 0) & (table["target_pct"] > 0)]
    return {
        "loss_at_exit_pp": _clip0(float(table["loss_at_exit_pp"].sum())),
        "loss_at_target_pp": _clip0(float(table["loss_at_target_pp"].sum())),
        "bounded_pct": float(table.loc[has_exit, "weight_pct"].sum()),
        "unbounded_pct": float(open_rows["weight_pct"].sum()),
        "unbounded": [str(t) for t in open_rows.index],
        "targets_without_exit": [f"{t} ({w:.1f}%)" for t, w in waiting["target_pct"].items()],
        "any_exit": bool(has_exit.any()),
        "over_risk_cap": [
            f"{t} ({size:.1f}% > {r['risk_cap_pct']:.1f}%)"
            for t, r in table.iterrows()
            if pd.notna(r["risk_cap_pct"])
            and (size := np.nanmax([r["weight_pct"], r["target_pct"]])) > r["risk_cap_pct"] + _EPS
        ],
    }


CHALLENGER_COLS = [
    "group",
    "metric",
    "via",
    "cov",
    "fund_cov",
    "lookthru_quality",
    "metric_lo",
    "breadth",
    "trailing",
    "close_vs_sma200",
    "leverage",
    "same_bet_as",
    "corr_to_rule_mix",
]


def _pair_corr(corr: pd.DataFrame | None, a: str, b: str) -> float:
    if corr is None or a not in corr.index or b not in corr.columns:
        return np.nan
    return float(corr.loc[a, b])


def challengers(
    facts: pd.DataFrame,
    gates: Mapping[str, dict],
    exclude: set[str],
    corr_1y: pd.DataFrame | None,
    mix_corr: pd.Series | None,
    same_bet_rho: float = 0.9,
) -> pd.DataFrame:
    """Passing funds not in `exclude` (held or targeted), best business metric first (spec section 9).

    `same_bet_as` lists the other passing, non-excluded funds whose 1y correlation with the
    row is at least `same_bet_rho`; a pair missing from `corr_1y` counts as not the same bet.
    Ties on the metric break by ticker, so the order is deterministic.
    """
    passing = [
        t for t in facts.index if t in gates and gates[t]["verdict"] == "pass" and t not in exclude
    ]
    rows = []
    for t in passing:
        b, tr = gates[t]["business"], gates[t]["trend"]
        peers = [
            p
            for p in sorted(passing)
            if p != t and _pair_corr(corr_1y, t, p) >= same_bet_rho  # NaN compares False
        ]
        rows.append(
            {
                "ticker": t,
                "group": facts.loc[t, "group"] if "group" in facts.columns else np.nan,
                "metric": b["metric"] if b["metric"] is not None else np.nan,
                "via": b["via"],
                "cov": b["cov"],
                "fund_cov": b["fund_cov"],
                "lookthru_quality": b["lookthru_quality"],
                "metric_lo": b["metric_lo"],
                "breadth": b["breadth"],
                "trailing": b["trailing"],
                "close_vs_sma200": tr["close_vs_sma200"],
                "leverage": facts.loc[t, "letf_leverage"]
                if "letf_leverage" in facts.columns
                else np.nan,
                "same_bet_as": ",".join(peers),
                "corr_to_rule_mix": (
                    float(mix_corr.get(t, np.nan)) if mix_corr is not None else np.nan
                ),
            }
        )
    if not rows:
        return pd.DataFrame(columns=CHALLENGER_COLS, index=pd.Index([], name="ticker"))
    out = pd.DataFrame(rows).set_index("ticker")
    out["_k"] = out["metric"].fillna(-np.inf)
    out = out.reset_index().sort_values(["_k", "ticker"], ascending=[False, True])
    return out.drop(columns="_k").set_index("ticker")[CHALLENGER_COLS]


def corr_to_mix(returns: pd.DataFrame, mix: Mapping[str, float]) -> pd.Series:
    """Correlation of every column of `returns` with the non-CASH part of `mix`.

    Weights are rescaled over the tickers that are both in `mix` and in `returns`.
    All-NaN when that part is empty or the mix series is constant. Fact.
    """
    nan = pd.Series(np.nan, index=returns.columns, dtype=float)
    w = {t: float(x) for t, x in mix.items() if t != holdings.CASH and t in returns.columns}
    total = sum(w.values())
    if not w or total <= 0:
        return nan
    port = sum(returns[t] * (x / total) for t, x in w.items())
    if float(port.std()) == 0.0 or len(port) < 2:
        return nan
    out = {}
    for t in returns.columns:
        col = returns[t]
        out[t] = np.nan if float(col.std()) == 0.0 else float(col.corr(port))
    return pd.Series(out, dtype=float)


def replacement_options(
    ticker: str, facts: pd.DataFrame, ranked: pd.DataFrame, n: int = 3
) -> list[str]:
    """Top `n` of `ranked` in `ticker`'s group; if none there, the top `n` overall.

    Never returns `ticker` itself. A NaN group matches nothing. Options, not choices.
    """
    pool = ranked.drop(index=ticker, errors="ignore")
    grp = facts.loc[ticker, "group"] if ticker in facts.index and "group" in facts.columns else None
    if isinstance(grp, str) and grp:
        same = pool[pool["group"] == grp]
        if len(same):
            return list(same.index[:n])
    return list(pool.index[:n])


REPLACEMENT_COLS = [
    "metric",
    "prior",
    "lookthru_quality",
    "profitable",
    "breadth",
    "qualifies",
    "why_not",
]


def _below(value: float | None, floor: float, name: str) -> str | None:
    """`<name>_unknown` / `<name>_low` when a floor above 0 is not met, else None."""
    if floor <= 0:
        return None
    if value is None or pd.isna(value):
        return f"{name}_unknown"
    return f"{name}_low" if value < floor else None


def replacements(
    ranked: pd.DataFrame,
    gates: Mapping[str, dict],
    rules: Rules,
    prior: Mapping[str, str] | None,
    corr_1y: pd.DataFrame | None,
    kept: list[str],
) -> pd.DataFrame:
    """Which challengers the OWNER's `replace_*` rules allow as a replacement. Rule results.

    `ranked` is the challenger table (both gates passed, best business metric first);
    its order is kept. A row qualifies when every rule holds:
      replace_allow_slow      false: consensus growth must reach `slow_growth`
      replace_prior_min       evidence-prior third at least this (`prior`: ticker -> third)
      replace_lookthru_min    look-through quality at least this
      replace_min_profitable  profitable share of the visible holdings at least this
      replace_min_breadth     share of weight with EPS estimates revised up at least this
      replace_other_cluster   not the same theme (1y correlation >= cluster_rho) as a fund
                              in `kept` (still in the mix, or targeted) nor as a
                              better-ranked challenger that already qualified; a pair
                              missing from the correlation file fails too
                              (`theme_unknown_vs_X`): unknown is not "different"
    `why_not` lists every rule that failed. Nothing here sets a weight: a replacement
    enters the mix only when the owner adds it to target.yaml.
    """
    prior = prior or {}
    rows, taken = [], list(kept)
    for t in ranked.index:
        third = prior.get(t)
        third = third if isinstance(third, str) and third in PRIOR_ORDER else None
        quality = ranked.loc[t, "lookthru_quality"]
        quality = quality if isinstance(quality, str) and quality in QUALITY_ORDER else None
        profitable = gates.get(t, {}).get("business", {}).get("profitable")
        breadth = ranked.loc[t, "breadth"]
        why = []
        metric = ranked.loc[t, "metric"]
        if not rules.replace_allow_slow and not (pd.notna(metric) and metric >= rules.slow_growth):
            why.append("slow_growth")
        if rules.replace_prior_min != "any":
            if third is None:
                why.append("prior_unknown")
            elif PRIOR_ORDER.index(third) < PRIOR_ORDER.index(rules.replace_prior_min):
                why.append(f"prior_{third}")
        if rules.replace_lookthru_min != "any":
            if quality is None:
                why.append("lookthru_unknown")
            elif QUALITY_ORDER.index(quality) < QUALITY_ORDER.index(rules.replace_lookthru_min):
                why.append(f"lookthru_{quality}")
        why += [
            x
            for x in (
                _below(profitable, rules.replace_min_profitable, "profitable"),
                _below(breadth, rules.replace_min_breadth, "breadth"),
            )
            if x
        ]
        if rules.replace_other_cluster:
            others = [k for k in taken if k != t]
            pairs = {k: _pair_corr(corr_1y, t, k) for k in others}
            twin = next((k for k, c in pairs.items() if c >= rules.cluster_rho), None)
            blind = next((k for k, c in pairs.items() if np.isnan(c)), None)
            if twin is not None:
                why.append(f"same_theme_as_{twin}")
            elif blind is not None:  # no correlation to judge by: unknown is not "different"
                why.append(f"theme_unknown_vs_{blind}")
        if not why:
            taken.append(t)
        rows.append(
            {
                "ticker": t,
                "metric": ranked.loc[t, "metric"],
                "prior": third,
                "lookthru_quality": quality,
                "profitable": profitable,
                "breadth": breadth,
                "qualifies": not why,
                "why_not": ", ".join(why),
            }
        )
    out = pd.DataFrame(rows, columns=["ticker", *REPLACEMENT_COLS]).set_index("ticker")
    out["qualifies"] = out["qualifies"].astype(bool)
    return out


SELECTION_SHOWN = 10  # rows of the fresh selection printed (every target row is added)


def fresh_selection(
    facts: pd.DataFrame,
    gates: Mapping[str, dict],
    rules: Rules,
    prior: Mapping[str, str] | None,
    corr_1y: pd.DataFrame | None,
    universe: list[str],
    kept: list[str],
    n: int,
    incumbents: Collection[str] = (),
    min_edge: float = 0.0,
) -> pd.DataFrame:
    """What the owner's rules pick today when no target list is given. Rule results.

    Every fund of `universe` (the ranking universe: no leveraged fund, no excluded
    group) that passes both gates competes on the same terms, the current targets
    included: best business metric first, then the `replace_*` rules, so one fund per
    theme and none in the theme of a fund in `kept` (holdings that are not up for
    re-selection: the frozen ones). `selected` marks the first `n` that pass every
    rule. It names funds; it sets no weight and no level, and it changes no target:
    the mix is still whatever target.yaml says.

    `incumbents` (the funds that hold a slot now) and `min_edge` are the anti-churn
    rule of auto_select: an incumbent is ranked as if its metric were `min_edge`
    higher, so a rival takes its place (in its theme, or the last slot) only by
    leading it by MORE than `min_edge`. The head start changes the order and nothing
    else: an incumbent that fails a gate or a `replace_*` rule still drops out.
    `incumbent` marks those funds in the table.
    """
    outside = set(facts.index) - set(universe)
    ranked = challengers(facts, gates, outside, corr_1y, None)
    holds = {str(t) for t in incumbents}
    if min_edge > 0 and holds:

        def rank(t: str) -> tuple[float, bool, str]:
            m = ranked.loc[t, "metric"]
            m = float(m) if pd.notna(m) else -np.inf
            return (-(m + (min_edge if t in holds else 0.0)), t not in holds, t)

        ranked = ranked.loc[sorted(ranked.index, key=rank)]
    table = replacements(ranked, gates, rules, prior, corr_1y, list(kept))
    picks = set(qualified(table, n))
    table["selected"] = [t in picks for t in table.index]
    table["incumbent"] = [t in holds for t in table.index]
    return table


def _edge_note(table: pd.DataFrame, picks: list[str], min_edge: float) -> str | None:
    """Which selected incumbents a rival led, but by no more than `min_edge`."""
    if not min_edge or "incumbent" not in table:
        return None
    kept = []
    for t in picks:
        if not table.loc[t, "incumbent"]:
            continue
        own = table.loc[t, "metric"]
        ahead = table[
            ~table["selected"]
            & (table["metric"] > own)
            & table["why_not"].isin(["", f"same_theme_as_{t}"])
        ]
        if len(ahead):
            rival = ahead["metric"].idxmax()
            kept.append(f"{t} ({rival} นำ {(ahead.loc[rival, 'metric'] - own) * 100:+.1f} จุด)")
    if not kept:
        return None
    return f"คงไว้ด้วยระยะกันสลับ {min_edge * 100:.1f} จุด (auto_min_edge): {', '.join(kept)}"


def selection_notes(
    table: pd.DataFrame, targets: list[str], gates: Mapping[str, dict], min_edge: float = 0.0
) -> list[str]:
    """The fresh selection next to the target list: what agrees, what does not, and why.

    With `min_edge`, a last line names each incumbent a rival led without leading enough."""
    picks = [str(t) for t in table.index[table["selected"]]]
    lines = [f"คัดได้วันนี้: {', '.join(picks) if picks else 'ไม่มีกองใดผ่านกฎทุกข้อ'}"]
    edge = [x for x in [_edge_note(table, picks, min_edge)] if x]
    if picks and set(picks) == set(targets):
        return [*lines, "ตรงกับเป้าใน target.yaml ทุกตัว", *edge]
    both = [t for t in targets if t in picks]
    if both:
        lines.append(f"อยู่ในเป้าและยังถูกคัด: {', '.join(both)}")
    missed = []
    for t in targets:
        if t in picks:
            continue
        if t in table.index:
            why = table.loc[t, "why_not"] or f"ผ่านกฎ แต่อันดับต่ำกว่า {len(picks)} ตัวแรก"
        elif gates.get(t, {}).get("verdict") not in (None, "pass"):
            why = ", ".join(gates[t].get("reasons") or []) or "ไม่ผ่าน gate"
        else:
            why = "นอก ranking universe"
        missed.append(f"{t} ({why})")
    if missed:
        lines.append(f"อยู่ในเป้าแต่ไม่ถูกคัดวันนี้: {'; '.join(missed)}")
    new = [t for t in picks if t not in targets]
    if new:
        lines.append(f"ถูกคัดแต่ไม่อยู่ในเป้า: {', '.join(new)}")
    return [*lines, *edge]


def qualified(table: pd.DataFrame, n: int | None = None) -> list[str]:
    """Tickers of a `replacements` table that passed every rule, best metric first."""
    names = [str(t) for t in table.index[table["qualifies"]]] if len(table) else []
    return names if n is None else names[:n]


# ---------------------------------------------------------------- auto_select (owner, 2026-11-14)
def slot_swaps(
    table: pd.DataFrame,
    slots: Mapping[str, float],
    corr: pd.DataFrame | None,
    rho: float,
    gates: Mapping[str, dict],
    skip: Collection[str] = (),
) -> list[dict]:
    """Which target slot each newly selected fund takes. Rule results.

    `slots` = the non-frozen target rows (ticker -> weight), in file order. A target the
    fresh selection still picks keeps its slot. Every other one is paired with a pick
    that is not a target yet (`skip` = frozen rows, never added twice): first by theme,
    the most correlated pair at or above `rho` first, then the leftovers, heaviest slot
    to best-ranked pick. A slot with no pick left keeps its fund. The new fund takes the
    slot's weight. Returned in slot order: out, in, weight, why (why `out` lost its place).
    """
    picks = [str(t) for t in table.index[table["selected"]]] if len(table) else []
    outs = [t for t in slots if t not in picks]
    ins = [t for t in picks if t not in slots and t not in skip]
    twins = sorted(
        (-c, outs.index(d), ins.index(a), d, a)
        for d in outs
        for a in ins
        if (c := _pair_corr(corr, d, a)) >= rho  # NaN compares False
    )
    pairs: dict[str, str] = {}
    for *_, d, a in twins:
        if d not in pairs and a not in pairs.values():
            pairs[d] = a
    rest = sorted((d for d in outs if d not in pairs), key=lambda d: (-slots[d], outs.index(d)))
    pairs.update(zip(rest, [a for a in ins if a not in pairs.values()], strict=False))
    return [
        {
            "out": d,
            "in": pairs[d],
            "weight": float(slots[d]),
            "why": _why_out(d, table, picks, gates),
        }
        for d in slots
        if d in pairs
    ]


def _why_out(t: str, table: pd.DataFrame, picks: list[str], gates: Mapping[str, dict]) -> str:
    """Why target `t` is not among today's `picks` (the selection table's own words)."""
    if t in table.index:
        return str(table.loc[t, "why_not"] or f"ผ่านกฎ แต่อันดับต่ำกว่า {len(picks)} ตัวแรก")
    if gates.get(t, {}).get("verdict") not in (None, "pass"):
        return ", ".join(gates[t].get("reasons") or []) or "ไม่ผ่าน gate"
    return "นอก ranking universe"


def _price_list(raw: object) -> list[float]:
    """A pack's pivot list ('[100.59, 99.72]' in facts.csv, or a list) as finite floats."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return []
    if not isinstance(raw, list | tuple):
        return []
    vals = pd.to_numeric(pd.Series(list(raw), dtype=object), errors="coerce")
    return [float(v) for v in vals if np.isfinite(v)]


def auto_levels(
    ticker: str, facts: pd.DataFrame | None, rules: Rules, close: float | None = None
) -> dict:
    """wait_for / exit_if levels for a fund auto_select adds, from the pack's facts.

    exit_if: close below the nearest pivot under the close (the 120-day low when there is
    none) minus `auto_stop_atr` x ATR14, the stop method of REPORT 2026-11-08. wait_for
    (`auto_entry: pivot_above`): close above the nearest pivot over the close, a reclaim;
    none when nothing is above. "Under / over the close" uses `close` (today's) when
    given, else the pack's own close: the pack's pivots on both sides are pooled, so a
    pivot the price has fallen through since the pack counts as overhead. Levels are
    fixed once written (not trailing). `how` says where each number came from.
    """
    if facts is None or ticker not in facts.index:
        return {"wait_for": None, "exit_if": None, "how": f"no pack facts for {ticker}: no level"}
    row = facts.loc[ticker]

    def num(col: str) -> float | None:
        v = pd.to_numeric(row.get(col), errors="coerce")
        return float(v) if pd.notna(v) and np.isfinite(v) else None

    if close is None or not np.isfinite(close):
        close = num("close")
    atr = num("atr14")
    pivots = _price_list(row.get("pivots_below")) + _price_list(row.get("pivots_above"))
    if close is None:
        below, above = _price_list(row.get("pivots_below")), _price_list(row.get("pivots_above"))
    else:
        below, above = [p for p in pivots if p < close], [p for p in pivots if p > close]
    how, wait, stop = [], None, None
    if rules.auto_entry == "pivot_above" and above:
        wait = {"when": "close_above", "level": round(min(above), 2)}
        how.append(f"wait = close above nearest pivot {min(above):.2f}")
    base, src = (max(below), "pivot") if below else (num("band_low_120d"), "120d low")
    if atr is None:
        how.append("no ATR14: no stop")
    elif base is not None:
        stop = {"when": "close_below", "level": round(base - rules.auto_stop_atr * atr, 2)}
        how.append(f"stop = {src} {base:.2f} - {rules.auto_stop_atr:g} x ATR14 {atr:.2f}")
    return {"wait_for": wait, "exit_if": stop, "how": "; ".join(how) or "no level"}


def auto_select_blockers(
    price_date: str,
    today: str,
    pack_date: str | None,
    fundamentals_ok: bool,
    fundamentals_from: tuple[str, str] | None,
    blank_holdings_share: float | None,
    rules: Rules,
) -> list[str]:
    """Reasons not to rewrite target.yaml today: a swap needs data fit to quote."""
    if pack_date is None:
        return ["ไม่มี evidence pack"]
    out = []
    age = _age_days(price_date, pack_date)
    if age > rules.max_pack_age_days:
        out.append(
            f"pack {pack_date} อายุ {age} วัน (เกิน max_pack_age_days {rules.max_pack_age_days})"
        )
    if not fundamentals_ok:
        out.append("pack ไม่มีข้อมูลธุรกิจที่ใช้ได้")
    elif fundamentals_from is not None:
        out.append(f"ข้อมูลธุรกิจมาจาก pack เก่า {fundamentals_from[1]}")
    share = blank_holdings_share
    if share is not None and share > rules.auto_max_blank_holdings:
        out.append(
            f"holdings ไม่มีข้อมูล {share:.0%} ของ pack "
            f"(เกิน auto_max_blank_holdings {rules.auto_max_blank_holdings:.0%}): rebuild ก่อน"
        )
    bdays = _age_bdays(price_date, today)
    if bdays > rules.max_price_age_bdays:
        out.append(f"ราคาล่าสุด {price_date} เก่า {bdays} วันทำการ")
    return out


_TARGETS_LINE = re.compile(r"targets\s*:\s*(#.*)?$")
_ROW_START = re.compile(r"(\s*)- ")


def _row_text(swap: Mapping, indent: int, date: str) -> list[str]:
    pad = " " * indent
    lines = [f"{pad}- ticker: {swap['in']}\n", f"{pad}  weight: {swap['weight']:g}\n"]
    for role in ("wait_for", "exit_if"):
        c = swap.get(role)
        if c:
            lines.append(f"{pad}  {role}: {{when: {c['when']}, level: {c['level']:.2f}}}\n")
    why = " ".join(str(swap.get("why", "")).split())
    how = " ".join(str(swap.get("how", "")).split())
    lines.append(f"{pad}  # auto {date}: replaces {swap['out']} ({why}); {how}\n")
    return lines


def _split_targets(text: str) -> tuple[str, list[str], list[tuple[str, str, str]], str, int]:
    """target.yaml text as (head through `targets:`, lines before the first row,
    rows as (ticker, row text, trailing blank / comment-only lines), tail, row indent).

    Raises ValueError when there is no block-style `targets:` line.
    """
    lines = text.splitlines(keepends=True)
    start = next((i for i, ln in enumerate(lines) if _TARGETS_LINE.match(ln)), None)
    if start is None:
        raise ValueError("no block-style `targets:` line to rewrite")
    body, tail_at = lines[start + 1 :], None
    for i, ln in enumerate(body):
        if ln.strip() and not ln[0].isspace() and not ln.startswith(("-", "#")):
            tail_at = i  # the next top-level key: not part of the targets block
            break
    tail = body[tail_at:] if tail_at is not None else []
    body = body[:tail_at] if tail_at is not None else body
    pre: list[str] = []
    chunks: list[list[str]] = []
    indent = None
    for ln in body:
        m = _ROW_START.match(ln)
        if m and (indent is None or len(m.group(1)) == indent):
            indent = len(m.group(1))
            chunks.append([ln])
        else:
            (chunks[-1] if chunks else pre).append(ln)
    rows = []
    for ch in chunks:
        keep = len(ch)
        while keep > 1 and (not ch[keep - 1].strip() or ch[keep - 1].lstrip().startswith("#")):
            keep -= 1
        item = yaml.safe_load("".join(ch[:keep]))
        ticker = str(item[0].get("ticker", "")).strip().upper() if item else ""
        rows.append((ticker, "".join(ch[:keep]), "".join(ch[keep:])))
    return "".join(lines[: start + 1]), pre, rows, "".join(tail), indent or 0


def target_row_texts(text: str) -> dict[str, str]:
    """Each target row's own text (comments inside it included), by ticker."""
    return {t: row for t, row, _ in _split_targets(text)[2]}


def rewrite_targets(text: str, swaps: list[dict], date: str) -> str:
    """target.yaml text with each swapped row replaced in place. Everything else verbatim.

    Only the `targets:` block changes: a swapped row becomes the new ticker with the old
    slot's weight and the computed levels, plus one comment line saying what it replaced
    and how its levels were computed; other rows, and the comments between them, stay as
    written. `as_of` and `note` are updated when present. Raises ValueError when a row to
    replace cannot be found (an inline `targets: [...]` list, say).
    """
    head, pre, rows, tail, indent = _split_targets(text)
    by_out = {s["out"]: s for s in swaps}
    missing = sorted(set(by_out) - {t for t, _, _ in rows})
    if missing:
        raise ValueError(f"target row(s) not found to replace: {missing}")
    out = list(pre)
    for ticker, row, trailing in rows:  # trailing comments stay after a replaced row
        out += [*(_row_text(by_out[ticker], indent, date) if ticker in by_out else [row]), trailing]
    moves = ", ".join(f"{s['out']} -> {s['in']}" for s in swaps)
    head = re.sub(r"(?m)^as_of:.*$", f'as_of: "{date}"', head, count=1)
    head = re.sub(
        r"(?m)^note:.*$", f'note: "auto-selected by review {date}: {moves}"', head, count=1
    )
    return head + "".join(out) + tail


CHANGE_LOG_COLS = [
    "date",
    "pack_date",
    "out",
    "in",
    "weight",
    "why",
    "wait_level",
    "exit_level",
    "how",
    "out_row",
    "old_note",
]


def append_change_log(path: Path, swaps: list[dict], date: str, pack_date: str | None) -> None:
    """One row per swap in the tracked log of what auto_select changed, and when.

    `out_row` is the replaced row exactly as it stood in target.yaml (its comments
    included) and `old_note` the file's note before the rewrite, so every swap can be
    undone by hand from this tracked file alone.
    """
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CHANGE_LOG_COLS)
        if new:
            w.writeheader()
        for s in swaps:
            w.writerow(
                {
                    "date": date,
                    "pack_date": pack_date or "",
                    "out": s["out"],
                    "in": s["in"],
                    "weight": s["weight"],
                    "why": s["why"],
                    "wait_level": (s.get("wait_for") or {}).get("level", ""),
                    "exit_level": (s.get("exit_if") or {}).get("level", ""),
                    "how": s.get("how", ""),
                    "out_row": s.get("out_row", ""),
                    "old_note": s.get("old_note", ""),
                }
            )


def auto_select(
    path: Path,
    target: Target,
    picked: pd.DataFrame,
    gates: Mapping[str, dict],
    corr: pd.DataFrame | None,
    facts: pd.DataFrame | None,
    blockers: list[str],
    price_date: str,
    pack_date: str | None,
    log_path: Path,
    prices: Mapping[str, float] | None = None,
) -> tuple[Target, list[str]]:
    """Make target.yaml follow today's fresh selection. Returns (target in force, lines).

    Nothing is written when no slot changes, or when `blockers` is not empty (the lines
    then say why). Levels are measured from `prices` (today's close) when given. The new
    text is parsed by `load_target_text` before it replaces the file, and the file is
    replaced in one step; each swap is appended to `log_path` with the row it replaced.
    """
    slots = {r.ticker: float(r.weight) for r in target.rows if not r.freeze and r.weight}
    frozen = {r.ticker for r in target.rows if r.freeze}
    swaps = slot_swaps(picked, slots, corr, target.rules.cluster_rho, gates, skip=frozen)
    if not swaps:
        return target, []
    moves = ", ".join(f"{s['out']} → {s['in']} ({s['weight']:g}%)" for s in swaps)
    if blockers:
        return target, [f"ไม่เปลี่ยน target.yaml อัตโนมัติ ({'; '.join(blockers)}): จะได้ {moves}"]
    before = path.read_text()
    old_rows = target_row_texts(before)
    prices = prices or {}
    for s in swaps:
        s.update(auto_levels(s["in"], facts, target.rules, close=prices.get(s["in"])))
        s.update(out_row=old_rows.get(s["out"], ""), old_note=target.note or "")
    text = rewrite_targets(before, swaps, price_date)
    new = load_target_text(text)  # a bad rewrite raises here, before the file is touched
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
    append_change_log(log_path, swaps, price_date, pack_date)
    lines = [f"target.yaml เปลี่ยนอัตโนมัติ: {moves}"]
    lines += [f"{s['in']} (ช่องของ {s['out']}: {s['why']}): {s['how']}" for s in swaps]
    return new, lines


def _age_days(later: str, earlier: str) -> int:
    return (pd.Timestamp(later) - pd.Timestamp(earlier)).days


def _age_bdays(earlier: str, later: str) -> int:
    """Business days (Mon-Fri, holidays not excluded) from `earlier` up to `later`."""
    return int(np.busday_count(earlier, later))


def fundamentals_usable(fundamentals: pd.DataFrame | None) -> bool:
    """True when at least one fund row has no `error` and a look-through revenue growth."""
    if fundamentals is None or fundamentals.empty:
        return False
    col = "est_rev_growth_1y_lookthru"
    if col not in fundamentals.columns:
        return False
    ok = fundamentals[col].notna()
    if "error" in fundamentals.columns:
        ok &= fundamentals["error"].isna()
    return bool(ok.any())


def staleness_warnings(
    price_date: str,
    pack_date: str | None,
    holdings_as_of: str | None,
    rules: Rules,
    missing_from_watchlist: list[str],
    cash_present: bool,
    condition_errors: list[str],
    *,
    cash_shortfall_pp: float | None = None,
    today: str | None = None,
    dropped_bar: str | None = None,
    bar_dates: Mapping[str, str | None] | None = None,
    pack_has_fundamentals: bool = True,
    dust: Mapping[str, float] | None = None,
    low_coverage: list[str] | None = None,
    fundamentals_from: tuple[str, str] | None = None,
    skipped_packs: list[str] | None = None,
    concentration_notes: list[str] | None = None,
) -> list[str]:
    """Plain-text warnings, holdings age first.

    Holdings / pack ages are calendar days against `price_date`; the price age is
    business days from `price_date` to `today` (New York date), warned above
    `rules.max_price_age_bdays`. Order: holdings age; today's unfinished bar dropped
    (`dropped_bar` = its date); price age; each ticker in `bar_dates` whose own last
    bar is older than `price_date` (or missing); pack age / no pack; pack without
    fundamentals; tickers missing from the watchlist; cash_usd absent; cash shortfall;
    one per dust position (`dust` = ticker -> value_usd); one per `low_coverage` entry
    (pre-formatted by the caller); one per condition error. `fundamentals_from` =
    (latest pack date, pack the business facts came from) when they differ: one warning
    right after the pack age / no-fundamentals lines, with the fundamentals pack's age in
    calendar days vs `price_date`, flagged above `rules.max_pack_age_days`.
    `concentration_notes` (pre-formatted by `concentration_notes()`) come last.
    Empty list when nothing is stale.
    """
    out: list[str] = []
    if holdings_as_of is None:
        out.append("holdings.yaml ไม่มีวันที่ as_of: ไม่รู้ว่าข้อมูลพอร์ตเก่าแค่ไหน")
    else:
        age = _age_days(price_date, holdings_as_of)
        if age > rules.max_holdings_age_days:
            out.append(
                f"holdings.yaml as_of {holdings_as_of} เก่า {age} วัน "
                f"(เกิน {rules.max_holdings_age_days} วัน) เทียบราคา {price_date}: "
                "อัปเดตจำนวนหุ้นและ cash_usd ก่อนใช้"
            )
    if dropped_bar is not None:
        out.append(f"dropped today's unfinished bar ({dropped_bar}); using the {price_date} close")
    if today is not None:
        age = _age_bdays(price_date, today)
        if age > rules.max_price_age_bdays:
            out.append(
                f"ราคาล่าสุด {price_date} เก่า {age} วันทำการ "
                f"(เกิน {rules.max_price_age_bdays}) เทียบวันนี้ {today} (นิวยอร์ก): "
                "ตรวจการดาวน์โหลดราคาก่อนใช้"
            )
    for t, bar in (bar_dates or {}).items():
        if bar is None:
            out.append(f"{t}: ไม่มีราคาจาก yfinance เลย (gate แนวโน้มและเงื่อนไขประเมินไม่ได้)")
        elif bar < price_date:
            out.append(f"{t}: ราคาล่าสุดของตัวนี้ {bar} เก่ากว่าวันราคา {price_date}")
    if pack_date is None:
        out.append("ไม่มี evidence pack: ยังไม่มีข้อมูลพื้นฐาน gate ธุรกิจจะเป็น unknown (make brief)")
    else:
        age = _age_days(price_date, pack_date)
        if age > rules.max_pack_age_days:
            out.append(
                f"evidence pack {pack_date} เก่า {age} วัน "
                f"(เกิน {rules.max_pack_age_days} วัน): รัน make brief ใหม่"
            )
        if not pack_has_fundamentals:
            out.append(
                f"evidence pack {pack_date} ไม่มี fundamentals: gate ธุรกิจทุกตัวเป็น unknown "
                "(รัน make brief แบบมี fundamentals)"
            )
    if skipped_packs:
        out.append("; ".join(skipped_packs))
    if fundamentals_from is not None:
        latest, used = fundamentals_from
        age = _age_days(price_date, used)
        line = (
            f"latest pack {latest} has no usable fundamentals; "
            f"business facts from {used} ({age} days vs prices {price_date})"
        )
        if age > rules.max_pack_age_days:
            line += f" — older than max_pack_age_days {rules.max_pack_age_days}"
        out.append(line)
    if missing_from_watchlist:
        out.append(
            "ไม่อยู่ใน config/watchlist.yaml (ไม่มีข้อมูล gate): " + ", ".join(missing_from_watchlist)
        )
    if not cash_present:
        out.append("holdings.yaml ไม่มี cash_usd: น้ำหนักคำนวณโดยถือว่าเงินสด = 0")
    if cash_shortfall_pp is not None and cash_shortfall_pp > 0:
        out.append(
            f"เป้าหมายรวมตำแหน่งที่ freeze เกิน 100% อยู่ {cash_shortfall_pp:.1f} จุด: "
            "ซื้อ ADD ทั้งหมดจากเงินสดไม่ได้ครบ (ไม่ได้ปรับน้ำหนักให้)"
        )
    out.extend(
        f"{t}: dust position ${v:.2f} < dust_usd {rules.dust_usd:.2f} — "
        "treated as not held (entry rules apply)"
        for t, v in (dust or {}).items()
    )
    out.extend(low_coverage or [])
    out.extend(f"ประเมินเงื่อนไขไม่ได้: {e}" for e in condition_errors)
    out.extend(concentration_notes or [])
    return out


def concentration_notes(
    rules: Rules,
    rule_conc: Mapping,
    acts_before: pd.DataFrame,
    acts_after: pd.DataFrame,
    cluster_of: Mapping[str, int],
) -> list[str]:
    """Warnings from the concentration of the rule-implied mix (`rule_conc` = `concentration`
    of it): too few bets (ENB shown with the invested %), a cluster still above the cap
    (held only: not trimmed; with ADDs in it: the ADDs the cap left standing, e.g. under
    `on_cluster_cap: warn`), and each ADD the cap turned into WAIT (`acts_before` vs
    `acts_after`)."""
    out: list[str] = []
    members: Mapping[int, list[str]] = rule_conc["members"]
    enb = rule_conc["enb"]
    if np.isfinite(enb) and enb < rules.min_bets:
        invested = float(rule_conc.get("invested_pct", sum(rule_conc["cluster_pct"].values())))
        out.append(
            f"จำนวน bet อิสระของพอร์ตตามกฎ (ENB) = {enb:.2f} of {invested:.1f}% invested "
            f"ต่ำกว่า min_bets {rules.min_bets:g}: ตัวที่ถืออยู่ขยับไปทางเดียวกัน"
        )
    for cid, pct in rule_conc["cluster_pct"].items():
        if pct > rules.max_cluster_pct + _EPS:
            adds = [
                m
                for m in members[cid]
                if m in acts_after.index and acts_after.loc[m, "action"] == "ADD"
            ]
            if not adds:
                why = "ถืออยู่แล้ว ไม่ได้สั่งขาย"
            elif rules.on_cluster_cap == "warn":
                why = f"รวม ADD {', '.join(adds)}; on_cluster_cap: warn จึงไม่ได้เปลี่ยนเป็น WAIT"
            else:  # the cap counts post-trade weights: a HOLD below its target sits at current
                why = f"รวม ADD {', '.join(adds)}; ผ่านเพดานเมื่อนับน้ำหนักหลังเทรด"
            out.append(
                f"ธีมเดียวกัน ({', '.join(members[cid])}) รวม {pct:.1f}% เกินเพดาน "
                f"{rules.max_cluster_pct:g}% ({why})"
            )
    for t in acts_after.index:
        if t == "CASH":
            continue
        if acts_before.loc[t, "action"] == "ADD" and acts_after.loc[t, "action"] == "WAIT":
            group = [m for m, c in cluster_of.items() if c == cluster_of.get(str(t))]
            out.append(
                f"{t}: ADD ถูกเปลี่ยนเป็น WAIT เพราะธีมเดียวกัน ({', '.join(group)}) "
                f"จะเกินเพดาน {rules.max_cluster_pct:g}%"
            )
    return out


def condition_error_labels(conds: Mapping[tuple[str, str], dict]) -> list[str]:
    """'<ticker> <wait_for|exit_if>: <error>' for every condition that could not be evaluated."""
    return [
        f"{t} {role}: {c.get('error') or 'not evaluated'}"
        for (t, role), c in conds.items()
        if c["met"] is None
    ]


def drop_unfinished_bar(closes: pd.DataFrame, now: datetime) -> tuple[pd.DataFrame, str | None]:
    """Drop the last row when it is today's New York session and that session is still open.

    During US hours yfinance's daily download carries today's live price as a bar; it is
    not a close. Returns (closes, dropped date or None). `now` must be tz-aware.
    """
    return ta.drop_unfinished_bar(closes, now)


def _reason_list(reasons: object) -> list[str]:
    if isinstance(reasons, (list, tuple)):
        return [str(r) for r in reasons]
    return [] if reasons is None or reasons == "" else [str(reasons)]


def _wait_text(row: pd.Series, conds: Mapping[tuple[str, str], dict] | None, ticker: str) -> str:
    """Why a WAIT row waits: the condition with distance (else the primary reason), then
    every other reason after '; '."""
    primary = str(row.get("primary_reason") or "")
    text = primary
    c = None
    if conds is not None and primary == "waiting":
        c = conds.get((ticker, "wait_for"))
    elif conds is not None and primary == "in_stop_zone":
        c = conds.get((ticker, "exit_if"))
    if c is not None:
        lvl = "?" if c["level"] is None else f"{c['level']:.2f}"
        now = "" if c["distance"] is None else f" (now {c['distance'] * 100:+.1f}%)"
        if c.get("error"):
            now = f" (not evaluated: {c['error']})"
        text = f"{primary}: {c['when']} {lvl}{now}"
    others = [r for r in _reason_list(row.get("reasons")) if r != primary]
    return f"{text}; {', '.join(others)}" if others else text


# One Thai line under each section heading (spec section 10): what it shows, in what units.
_EXPLAIN = {
    1: (
        "ตัวที่ถือและตัวในเป้า เทียบ gate ธุรกิจ (metric = consensus revenue growth ปีหน้า "
        "แบบ look-through) และ gate แนวโน้ม (ราคาปิดเทียบ SMA200, death cross); "
        "ตัวเลขเป็นสัดส่วน (0.099 = 9.9%), cross_days เป็นจำนวนวันทำการ, "
        "flip = สิ่งที่ต้องเปลี่ยนจึงจะผ่าน; "
        "lookthru_quality = look-through เห็นกองกี่ส่วน (ok / weak / unreliable) และ "
        "metric_lo = กรณีแย่สุด: ส่วนที่มองไม่เห็นโตเท่าตัวที่แย่สุดในกองนั้น "
        "(holdings ที่เห็น; ไม่ดีกว่า 0)"
    ),
    2: (
        "กองใน watchlist ที่ผ่าน gate ทั้งสองข้อ และยังไม่ได้ถือหรืออยู่ในเป้า "
        "เรียงตาม metric; ตัวเลขเป็นสัดส่วน (0.099 = 9.9%) — เป็นรายชื่อให้ดู ไม่ได้เลือกให้"
    ),
    3: (
        "หน่วยเป็นจุดเปอร์เซ็นต์ของพอร์ต (35.0 = 35%): target_pct = เป้าในไฟล์, "
        "effective_pct = เป้าตอนนี้: ส่วนที่ยังรอสัญญาณนับเป็นเงินสด, "
        "current_pct = น้ำหนักจริงตอนนี้, gap_pp = effective − current"
    ),
    4: (
        "ผลของกฎใน config/target.yaml ไม่ใช่คำแนะนำ: from_pct / to_pct เป็นจุดเปอร์เซ็นต์ของพอร์ต, "
        "trade_usd เป็น USD (ลบ = ขาย), trade_shares ≈ trade_usd / ราคาปิด "
        "(all = ขายทั้งหมดที่ถือ); แถว CASH: to_pct = เงินสดที่เหลือหลังทำรายการในตารางนี้"
    ),
    5: (
        "ความเสี่ยงของพอร์ตตอนนี้เทียบพอร์ตตามกฎ (และ --mix) บนผลตอบแทนรายวันชุดเดียวกัน "
        "ย้อนหลังไม่เกิน 1 ปี; ตัวเลขเป็นสัดส่วน (0.25 = 25%) — replay ไม่ใช่การพยากรณ์; "
        "cluster = กลุ่มกองที่ correlation รายวัน 1 ปี ≥ cluster_rho (ธีมเดียวกัน), "
        "ENB = จำนวน bet อิสระ = 1 / Σ(สัดส่วนของ cluster)² ของส่วนที่ลงทุน"
    ),
    6: "สิ่งที่รายงานนี้ไม่ได้ดูหรือวัดไม่ได้ อ่านก่อนใช้ตัวเลขด้านบน",
}


def frozen_preview(
    gate: Mapping | None, rules: Rules, row: TargetRow | None = None, exit_met: bool = False
) -> str:
    """What the owner's rules would say about a frozen position if it were a target at
    its current weight: 'HOLD' or 'SELL', with the reason. A preview, never a trade.

    Same order as `effective_targets` for a held target: a met exit sells; a failed
    gate follows `on_gate_fail` (the row's own policy first), an unknown one `on_unknown`.
    """
    if exit_met:
        return "SELL: stop_hit"
    g = gate or {"verdict": "unknown", "reasons": []}
    if g["verdict"] == "pass":
        return "HOLD"
    if g["verdict"] == "fail":
        policy = (row.on_gate_fail if row else None) or fail_policy(rules, list(g["reasons"]))
        why = ", ".join(g["reasons"])
        return f"SELL: {why}" if policy == "cash" else f"HOLD: {why} (keep)"
    policy = (row.on_unknown if row else None) or rules.on_unknown
    return "SELL: gate_unknown" if policy == "cash" else "HOLD: gate_unknown"


def action_changes(prev: Mapping[str, str], now: Mapping[str, str]) -> list[str]:
    """One line per ticker whose action differs between two reviews, by ticker."""
    lines = []
    for t in sorted(set(prev) | set(now)):
        a, b = prev.get(t), now.get(t)
        if a == b:
            continue
        lines.append(f"{t}: {a or '(ใหม่)'} → {b or '(ไม่อยู่ในตารางแล้ว)'}")
    return lines


def load_history(path: Path | str) -> dict[str, dict[str, str]]:
    """Past reviews' actions, price date -> {ticker: action}. A missing or unreadable
    file is no history (the next save rewrites it)."""
    try:
        doc = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    return {str(d): dict(a) for d, a in doc.items() if isinstance(a, dict)}


def previous_actions(
    history: Mapping[str, dict[str, str]], price_date: str
) -> tuple[str | None, dict[str, str] | None]:
    """The latest review made on an EARLIER price date, so a rerun on the same close
    still compares with the review before it."""
    earlier = sorted(d for d in history if d < price_date)
    return (earlier[-1], dict(history[earlier[-1]])) if earlier else (None, None)


def save_history(
    path: Path | str,
    history: Mapping[str, dict[str, str]],
    price_date: str,
    actions: Mapping[str, str],
    keep: int = 26,
) -> dict[str, dict[str, str]]:
    """Record this review's actions under its price date; keep the latest `keep` dates."""
    merged = {**history, price_date: dict(actions)}
    kept = {d: merged[d] for d in sorted(merged)[-keep:]}
    Path(path).write_text(json.dumps(kept, indent=2, ensure_ascii=False))
    return kept


DECISION_COLS = [
    "action",
    "why",
    "flip",
    "weight",
    "exit",
    "prior",
    "gate_record",
    "if_unfrozen",
    "replace_with",
]


GATE_RECORD_MIN_YEARS = 5  # a shorter replay is shown but flagged


def load_gate_record(path: Path | str) -> dict[str, str]:
    """`make rule-replay` results as one line per fund: what the trend gate did to that
    fund's own history next to holding it (return a year, worst drawdown, years covered).
    Funds the replay could not cover, and a missing file, give nothing."""
    try:
        table = pd.read_csv(path, index_col="ticker")
    except (OSError, ValueError, pd.errors.ParserError):
        return {}
    out = {}
    for t, r in table.iterrows():
        if any(pd.isna(r.get(c)) for c in ("cagr_diff", "dd_diff", "years")):
            continue
        span = f"{r['years']:.0f} ปี"
        if r["years"] < GATE_RECORD_MIN_YEARS:
            span = f"{r['years']:.1f} ปี: สั้นเกินจะใช้"
        diff = f"{r['cagr_diff']:+.1%}/ปี"
        with_interest = r.get("cagr_diff_cash")
        if with_interest is not None and not pd.isna(with_interest):
            diff += f" (เงินสดได้ดอกเบี้ย: {with_interest:+.1%})"
        out[str(t)] = f"{diff}, DD {r['dd_diff'] * 100:+.0f} จุด ({span})"
    return out


def decision_sheet(
    act: pd.DataFrame,
    conds: Mapping[tuple[str, str], dict] | None,
    gates: Mapping[str, dict],
    stop: pd.DataFrame | None,
    prior: Mapping[str, str] | None,
    target: Target,
    replacement_names: list[str],
    gate_record: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """One row per position held or targeted: what the owner's rules say, and why.

    A reading aid over tables computed elsewhere; it decides nothing itself.
      action        HOLD / ADD / TRIM / SELL / WAIT / FROZEN (the action table)
      why           the rule that fired; for a WAIT, the condition and how far away it is
      flip          what a failed gate needs to pass again
      weight        now → after the listed trades (and the target when there is one)
      exit          the exit_if level and the distance to it, or why there is none
      prior         evidence-prior third (price history only)
      gate_record   what the trend gate did on this fund's own history vs holding it
                    (`make rule-replay`): the evidence behind a gate_fail_trend action
      if_unfrozen   FROZEN rows only: `frozen_preview`
      replace_with  SELL rows only: the challengers the replace_* rules allow
    """
    rows_by_ticker = {r.ticker: r for r in target.rows}
    recs = []
    for t, r in act.iterrows():
        t = str(t)
        if t == holdings.CASH:
            continue
        action = r["action"]
        why = ", ".join(_reason_list(r.get("reasons")))
        if action == "WAIT":
            why = _wait_text(r, conds, t)
        g = gates.get(t, {})
        flips = []
        if g.get("verdict") != "pass":
            flips = [
                x for x in (g.get("business", {}).get("flip"), g.get("trend", {}).get("flip")) if x
            ]
        weight = f"{float(r['from_pct']):.1f} → {float(r['to_pct']):.1f}"
        if pd.notna(r.get("target_pct")):
            weight += f" (เป้า {float(r['target_pct']):.1f})"
        exit_text = ""
        if stop is not None and t in stop.index:
            s = stop.loc[t]
            note = s["note"] if isinstance(s["note"], str) else ""
            if pd.notna(s["exit_level"]):
                exit_text = f"{s['exit_level']:.2f} ({s['dist_to_exit']:+.1%})"
                exit_text += f" {note}" if note else ""
            else:
                exit_text = note
        preview = ""
        if action == "FROZEN":
            met = bool(((conds or {}).get((t, "exit_if")) or {}).get("met"))
            preview = frozen_preview(gates.get(t), target.rules, rows_by_ticker.get(t), met)
        replace = ""
        if action == "SELL":
            replace = ", ".join(replacement_names) if replacement_names else "ไม่มีตัวผ่านกฎ"
        recs.append(
            {
                "ticker": t,
                "action": action,
                "why": why,
                "flip": "; ".join(flips),
                "weight": weight,
                "exit": exit_text,
                "prior": (prior or {}).get(t) or "",
                "gate_record": (gate_record or {}).get(t, ""),
                "if_unfrozen": preview,
                "replace_with": replace,
            }
        )
    return pd.DataFrame(recs, columns=["ticker", *DECISION_COLS]).set_index("ticker")


def price_check_text(summary: Mapping, table: pd.DataFrame) -> tuple[str, list[str]]:
    """(header line, warnings) for a `price_check.compare` table.

    The line always says how many closes a second source confirmed; a mismatch is
    also a warning, because every level in the review is measured against that close.
    """
    line = f"ราคาแหล่งที่สอง (Nasdaq): ตรง {summary['matched']}/{summary['checked']}"
    for label, key in (
        ("ต่างกันเกินเกณฑ์", "mismatch"),
        ("Nasdaq ยังไม่มีแท่งวันนั้น", "behind"),
        ("ตรวจไม่ได้", "unchecked"),
    ):
        if summary[key]:
            line += f"; {label}: {', '.join(summary[key])}"
    warns = [
        f"{t}: ราคาปิดต่างจาก Nasdaq {table.loc[t, 'diff']:+.2%} — ตรวจราคาก่อนใช้ระดับในรายงานนี้"
        for t in summary["mismatch"]
    ]
    return line, warns


EVIDENCE_COLS = [
    "flow_report_date",
    "net_flow_3m_pct",
    "rec_chg_3m_wt",
    "rec_cov",
    "earn_weight_7d",
    "next_earnings",
]
_EVIDENCE_FILES = ("flows.csv", "analyst_trends.csv", "catalysts.csv")


def evidence_table(tickers: list[str], pack_dir: Path | str) -> pd.DataFrame | None:
    """What the pack's flow, analyst-trend and catalyst files say about each position.

    One row per ticker in the given order; a fund missing from a file is blank there,
    never zero. None when the pack has none of the three files. Facts for reading
    beside the decision sheet: no rule uses them.
    """
    frames = []
    for name in _EVIDENCE_FILES:
        path = Path(pack_dir) / name
        if path.exists():
            try:
                frames.append(pd.read_csv(path, index_col="etf"))
            except _PACK_LOAD_ERRORS:
                continue
    if not frames:
        return None
    merged = pd.concat(frames, axis=1)
    return merged.reindex(index=tickers, columns=EVIDENCE_COLS).rename_axis("ticker")


REPLACEMENTS_SHOWN = 3  # replacements named beside a SELL
_EXPLAIN_EVIDENCE = (
    "ข้อเท็จจริงจาก pack ไว้อ่านคู่กับตารางข้างบน ไม่มีกฎข้อใดใช้: net_flow_3m_pct = เงินไหลเข้าสุทธิ "
    "ของกองในไตรมาสที่จบ ณ flow_report_date (สัดส่วนของ net assets; SEC N-PORT ช้า 1–5 เดือน; "
    "เงินไหลเข้ามากเป็นสัญญาณความแออัด ไม่ใช่คำยืนยัน: Brown, Davies & Ringgenberg 2021 พบว่า "
    "กองที่เงินไหลเข้ามากให้ผลตอบแทนช่วงถัดไปต่ำกว่า), "
    "rec_chg_3m_wt = การเปลี่ยนของคะแนนคำแนะนำนักวิเคราะห์ต่อ holdings ใน ~3 เดือน "
    "(บวก = ถูกปรับขึ้น; rec_cov = น้ำหนักของกองที่มีข้อมูล), earn_weight_7d = น้ำหนักของ holdings "
    "ที่ประกาศงบใน 7 วัน; ช่องว่าง = ไม่มีข้อมูล ไม่ใช่ศูนย์"
)
_EXPLAIN_DECISIONS = (
    "ผลของกฎใน config/target.yaml ต่อกองที่ถือและกองในเป้า ไม่ใช่คำแนะนำ: why = กฎข้อที่ทำงาน, "
    "flip = สิ่งที่ต้องเปลี่ยนให้ gate ผ่าน, weight = น้ำหนักตอนนี้ → หลังทำรายการ (จุดเปอร์เซ็นต์ของบัญชี), "
    "exit = ระดับ exit_if และระยะจากราคาปิด, prior = third ของกองบน fact ราคา (ไม่เห็นธุรกิจ), "
    "gate_record = กฎ trend gate เคยทำอะไรกับกองนี้เทียบการถือเฉยๆ (ผลตอบแทนต่อปี, drawdown แย่สุด; "
    "make rule-replay): ลบ = กฎทำให้ได้น้อยลง (ตัวเลขแรกคิดเงินสดที่พักไว้ได้ 0%, ในวงเล็บคิดให้ได้ดอกเบี้ย "
    "fed funds: ของจริงอยู่ระหว่างสองค่า), DD บวก = ลงตื้นกว่า, "
    "if_unfrozen = ถ้าเลิก freeze แล้วตั้งเป็นเป้าที่น้ำหนักปัจจุบัน กฎ gate ของคุณจะให้ผลอะไร, "
    "replace_with = ตัวท้าชิงที่ผ่านกฎ replace_* (ดูข้อ 2)"
)
_EXPLAIN_SELECTION = (
    "ผลของกฎเดิมของคุณเมื่อไม่ยึดรายชื่อเป้าเดิม: ทุกกองใน ranking universe ที่ผ่าน gate ทั้งสองข้อแข่งกันเท่ากัน "
    "รวมกองในเป้าตอนนี้ เรียงตาม metric ธุรกิจ (consensus revenue growth แบบ look-through) แล้วคัดด้วยกฎ "
    "replace_* (หนึ่งกองต่อธีม และไม่ซ้ำธีมกับกองที่ freeze ไว้) selected = ตัวแรกๆ ที่ผ่านทุกข้อ "
    "เท่าจำนวนช่องในเป้า ถ้า target.yaml ตั้ง auto_select: true กองที่ถูกคัดใหม่จะเข้าแทนกองในเป้าที่หลุด "
    "(คู่ธีมเดียวกันก่อน) โดยรับน้ำหนักของช่องนั้น พร้อมระดับ wait_for / exit_if ที่คำนวณจาก pack และเขียนลง "
    "config/target.yaml ก่อนคำนวณตารางข้างบน (ตารางและ EDCA จึงใช้เป้าใหม่ในรอบนี้เลย) บันทึกทุกการเปลี่ยนใน "
    "analysis/target_changes.csv; ถ้าปิดไว้ ตารางและ EDCA ยังใช้เป้าเดิมจนกว่าคุณจะแก้ไฟล์เอง "
    "ลำดับขึ้นกับ metric ที่ต่างกันไม่มากได้ ดู lookthru_quality ก่อนเชื่อ "
    "auto_min_edge (ระยะกันสลับ) = กองในเป้าถูกแทนเมื่อคู่แข่งนำ metric เกินระยะนี้เท่านั้น "
    "(incumbent = กองที่ได้แต้มต่อนี้) กองที่ตก gate หรือกฎ replace_* หลุดเสมอ "
    "และ make business-test (ข้อมูล SEC 2019-2026) ไม่พบว่าการเติบโตของรายได้ย้อนหลังของ holdings "
    "จัดอันดับผลตอบแทนช่วงถัดไปของกองได้ (consensus ยังทดสอบย้อนหลังไม่ได้)"
)
_EXPLAIN_REPLACE = (
    "ผลของกฎ replace_* ใน config/target.yaml ไม่ใช่การเลือกให้: ตัวท้าชิงที่ผ่าน gate ทั้งสองข้อ "
    "ถูกคัดต่อด้วย metric (ต้องถึง slow_growth เว้นแต่ replace_allow_slow), prior (third ของกองบน fact ราคา; ขั้นต่ำ replace_prior_min), "
    "lookthru_quality (ขั้นต่ำ replace_lookthru_min), profitable (สัดส่วนที่กำไรแล้ว ≥ replace_min_profitable), "
    "breadth (สัดส่วนที่ประมาณการ EPS ถูกปรับขึ้น ≥ replace_min_breadth) และต้องเป็นคนละธีม "
    "(correlation < cluster_rho) กับกองที่ยังอยู่ในพอร์ตหรือในเป้า; why_not = กฎข้อที่ไม่ผ่าน"
)
_EXPLAIN_STOP = (
    "เลขคณิตจากกฎ exit_if ของคุณ ไม่ใช่การพยากรณ์: weight_pct = น้ำหนักหลังทำรายการในข้อ 4, "
    "dist_to_exit = ราคาปิดต้องลงอีกเท่าไรจึงถึงระดับ exit_if (สัดส่วน), "
    "loss_at_exit_pp = บัญชีเสียกี่จุดเปอร์เซ็นต์ถ้าขายได้ที่ระดับนั้นพอดี "
    "(ราคาเปิด gap ผ่านระดับ = เสียมากกว่านี้), loss_at_target_pp = เหมือนกันที่น้ำหนักเป้าเต็ม "
    "โดยถือว่าเข้าที่ราคาปิดล่าสุด, trail_ref = chandelier_stop จาก pack "
    "(high สูงสุด 22 วัน − 3×ATR) ไว้เทียบ ไม่ใช่กฎของคุณ"
)


def review_md(
    *,
    price_date: str,
    pack_date: str | None,
    holdings_as_of: str | None,
    warnings: list[str],
    held_gates: pd.DataFrame,
    challengers: pd.DataFrame,
    n_passing: int,
    actions: pd.DataFrame,
    options: Mapping[str, list[str]],
    risk_summary: pd.DataFrame | None,
    risk_per_mix: Mapping[str, pd.DataFrame] | None,
    conds: Mapping[tuple[str, str], dict] | None = None,
    concentration_per_mix: Mapping[str, Mapping] | None = None,
    fundamentals_date: str | None = None,
    stop_risk: pd.DataFrame | None = None,
    replacements: pd.DataFrame | None = None,
    decisions: pd.DataFrame | None = None,
    changes: list[str] | None = None,
    changes_since: str | None = None,
    price_line: str | None = None,
    evidence: pd.DataFrame | None = None,
    selection: pd.DataFrame | None = None,
    selection_lines: list[str] | None = None,
) -> str:
    """The port-review page (spec section 10). Facts and rule results; no choices.

    `fundamentals_date` = the pack the business facts came from (default `pack_date`);
    Section 6 names it, and both dates when it differs from `pack_date`."""
    from digest import frame_md

    fund_date = fundamentals_date or pack_date
    fund_src = fund_date or "ไม่มี"
    if fund_date and pack_date and fund_date != pack_date:
        fund_src = f"{fund_date} (pack ล่าสุด {pack_date} ไม่มีข้อมูลพื้นฐานที่ใช้ได้)"

    L: list[str] = ["# Port review", ""]
    L += [
        f"- ราคา (yfinance) ณ: {price_date}",
        f"- evidence pack: {pack_date or 'ไม่มี'}",
        f"- holdings.yaml as_of: {holdings_as_of or 'ไม่ระบุ'}",
        *([f"- {price_line}"] if price_line else []),
        "",
        "ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ",
        "",
    ]
    L += [f"- **{w}**" for w in warnings]
    if warnings:
        L.append("")

    if decisions is not None:
        L += ["## สรุป: กฎของคุณให้ผลอะไรกับแต่ละกอง", "", _EXPLAIN_DECISIONS, ""]
        L += [frame_md(decisions), ""]
        if changes_since is None:
            L += ["รอบแรก: ยังไม่มีรอบก่อนให้เทียบ", ""]
        elif changes:
            L += [f"**เปลี่ยนจากรอบก่อน (ราคา {changes_since}):**", ""]
            L += [f"- {line}" for line in changes] + [""]
        else:
            L += [f"ไม่มีกองใดเปลี่ยนผลจากรอบก่อน (ราคา {changes_since})", ""]
        if evidence is not None and not evidence.empty:
            L += [
                "### หลักฐานประกอบจาก pack",
                "",
                _EXPLAIN_EVIDENCE,
                "",
                frame_md(evidence, digits=3),
                "",
            ]

    if selection is not None:
        L += ["### ถ้าคัดใหม่วันนี้ด้วยกฎของคุณ", "", _EXPLAIN_SELECTION, ""]
        L += [f"- {line}" for line in selection_lines or []]
        if len(selection):
            L += ["", frame_md(selection, digits=3)]
        L += [""]

    L += ["## 1. ตัวที่ถือ: ผ่าน gate ไหม", "", _EXPLAIN[1], ""]
    L += [frame_md(held_gates, digits=3), ""]

    L += ["## 2. ตัวท้าชิง", "", _EXPLAIN[2], ""]
    L += [frame_md(challengers, digits=3), ""]
    L += [f"{n_passing} funds pass the gate; top {len(challengers)} shown.", ""]
    if replacements is not None:
        shown = replacements.loc[[t for t in challengers.index if t in replacements.index]]
        names = qualified(replacements)
        L += ["### ตัวแทนตามกฎ replace ของคุณ", "", _EXPLAIN_REPLACE, ""]
        L += [frame_md(shown, digits=3), ""]
        L += [
            f"ผ่านกฎทุกข้อ ({len(names)} จาก {len(replacements)} ตัวท้าชิง): "
            f"{', '.join(names) if names else 'ไม่มี'}",
            "",
        ]

    L += ["## 3. Drift จากเป้า", "", _EXPLAIN[3], ""]
    drift = actions[["target_pct", "effective_pct", "current_pct", "gap_pp"]]
    L += [frame_md(drift, digits=1), ""]

    L += ["## 4. การปรับตามกฎของคุณ", "", _EXPLAIN[4], ""]
    view = actions[["action", "reasons"]].copy()
    view["reasons"] = [", ".join(_reason_list(r)) for r in view["reasons"]]
    for t, row in actions.iterrows():
        if row["action"] == "WAIT":
            view.loc[t, "reasons"] = _wait_text(row, conds, str(t))
    for col in ("from_pct", "to_pct", "trade_usd", "trade_shares"):
        view[col] = actions[col]
    view["trade_shares"] = view["trade_shares"].astype(object)
    for t, row in actions.iterrows():
        if row["action"] == "SELL" and not pd.isna(row["trade_shares"]):
            view.loc[t, "trade_shares"] = f"{float(row['trade_shares'])} (all)"  # exact
    L += [frame_md(view, digits=2), ""]
    for t, row in actions.iterrows():
        if row["action"] != "SELL":
            continue
        if replacements is None:
            opts = options.get(str(t)) or []
            L.append(f"{t}: options, not chosen: {', '.join(opts) if opts else 'none passing'}")
            continue
        names = qualified(replacements, REPLACEMENTS_SHOWN)
        if names:
            L.append(
                f"{t}: ตัวแทนตามกฎของคุณ: {', '.join(names)} "
                "(ยังไม่ได้ซื้อให้: ใส่ใน targets พร้อมน้ำหนักเมื่อคุณตัดสินใจ)"
            )
        else:
            L.append(f"{t}: ไม่มีตัวท้าชิงที่ผ่านกฎ replace ของคุณ (ดูเหตุผลในข้อ 2)")
    L.append("")

    L += ["## 5. Risk: พอร์ตตอนนี้ vs พอร์ตตามกฎ", "", _EXPLAIN[5], ""]
    if concentration_per_mix:
        L += ["### การกระจุกตัว", ""]
        for name, c in concentration_per_mix.items():
            rows = [
                {
                    "cluster": cid,
                    "members": ", ".join(c["members"][cid]),
                    "pct": c["cluster_pct"][cid],
                }
                for cid in sorted(c["cluster_pct"])
            ]
            L += [f"**{name}**", ""]
            if rows:
                tbl = pd.DataFrame(rows).set_index("cluster")
                L += [frame_md(tbl, digits=1), ""]
            invested = float(c.get("invested_pct", sum(c["cluster_pct"].values())))
            enb = f"{c['enb']:.2f}" if np.isfinite(c["enb"]) else "n/a"
            L += [
                f"- max cluster: {c['max_cluster_pct']:.1f}%",
                f"- ENB: {enb} of {invested:.1f}% invested",
                "",
            ]
    if risk_summary is None:
        L += ["ไม่ได้คำนวณ risk ในรอบนี้ (risk was not computed).", ""]
    else:
        L += [frame_md(risk_summary, digits=3), ""]
        for name, frame in (risk_per_mix or {}).items():
            L += [f"### {name}", "", frame_md(frame, digits=3), ""]

    if stop_risk is not None and not stop_risk.empty:
        tot = stop_risk_totals(stop_risk)
        L += ["### ถ้าราคาปิดหลุด exit_if", "", _EXPLAIN_STOP, ""]
        L += [frame_md(stop_risk, digits=3), ""]
        if tot["any_exit"]:
            L += [
                f"- ถ้า exit_if ทุกตัวโดนพร้อมกัน: {tot['loss_at_exit_pp']:.2f} จุดของบัญชี "
                f"(ที่น้ำหนักเป้าเต็ม: {tot['loss_at_target_pp']:.2f})",
                f"- มี exit_if คุม: {tot['bounded_pct']:.1f}% ของบัญชี",
            ]
        else:  # a sum over no rows is not "0 points at risk"
            L.append("- ไม่มีกองใดมี exit_if: ไม่มีผลรวมขาดทุนที่กฎจำกัดไว้ให้คำนวณ")
        if tot["unbounded"]:
            L.append(
                f"- ไม่มี exit_if: {tot['unbounded_pct']:.1f}% ของบัญชี "
                f"({', '.join(tot['unbounded'])}) — ไม่มีกฎใดจำกัดขาดทุนของส่วนนี้"
            )
        if tot["over_risk_cap"]:
            L.append(
                "- เกินเพดานความเสี่ยง (max_loss_per_position_pp): "
                + ", ".join(tot["over_risk_cap"])
                + " — น้ำหนักที่ถือหรือเป้า > น้ำหนักที่เสียเท่าเพดานพอดีเมื่อขายที่ exit"
            )
        if tot["targets_without_exit"]:
            L.append(
                f"- เป้าที่ยังไม่มี exit_if: {', '.join(tot['targets_without_exit'])} "
                "— ไม่อยู่ในผลรวมที่น้ำหนักเป้าเต็ม"
            )
        L.append("")

    L += [
        "## 6. ข้อจำกัด",
        "",
        _EXPLAIN[6],
        "",
        "- แหล่งราคาเดียว: yfinance (ตรวจปิดล่าสุดกับแหล่งอื่นก่อนอ้างราคา)",
        f"- pack coverage: ข้อมูลพื้นฐานมาจาก pack {fund_src}; กองที่ไม่อยู่ใน pack จะเป็น gate unknown",
        "- กอง leverage ใช้ผ่าน underlying (proxy) ไม่ใช่ตัวกองเอง",
        "- replay ≠ forecast: ความเสี่ยงย้อนหลังไม่ใช่การพยากรณ์",
        "",
    ]
    return "\n".join(L)


def _download_closes(tickers: list[str], period: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False)
    closes = raw["Close"]
    return closes.to_frame(tickers[0]) if isinstance(closes, pd.Series) else closes


def _download_high_low(tickers: list[str], period: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily highs and lows (wide), for the trailing-exit conditions only. Network."""
    import yfinance as yf

    raw = yf.download(tickers, period=period, interval="1d", auto_adjust=True, progress=False)
    highs, lows = raw["High"], raw["Low"]
    if isinstance(highs, pd.Series):
        highs, lows = highs.to_frame(tickers[0]), lows.to_frame(tickers[0])
    return highs, lows


def main(argv: list[str] | None = None) -> int:
    import argparse

    import etf_universe
    import runmeta
    import runs

    p = argparse.ArgumentParser(description="Apply config/target.yaml rules to your holdings.")
    p.add_argument(
        "--mix", action="append", default=[], help="extra weight set, e.g. IBB=50,CASH=50"
    )
    p.add_argument("--top", type=int, default=10, help="challengers to show")
    p.add_argument("--stem", default=None, help="output path stem (default data/review)")
    p.add_argument("--target", default=None, help="target yaml (default config/target.yaml)")
    p.add_argument("--holdings", default=None, help="holdings yaml (default config/holdings.yaml)")
    p.add_argument(
        "--replay", default=None, help="rule_replay.csv (default: beside the output stem)"
    )
    p.add_argument(
        "--changes-log",
        default=None,
        help="log of auto_select swaps (default analysis/target_changes.csv; "
        "beside --target when one is given)",
    )
    args = p.parse_args(argv)

    try:
        extra_mixes = {text: holdings.parse_mix(text) for text in args.mix}
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    target = load_target(args.target)
    rules = target.rules
    doc = holdings.load_holdings(args.holdings, allow_empty=True)
    positions = holdings.positions_frame(doc)
    cash = holdings.cash_usd(doc)
    targeted = [r.ticker for r in target.rows]

    # packs newest-first through one guarded loader: an unreadable pack is recorded and skipped
    skipped_packs: list[str] = []
    run = fund_run = None
    for d in reversed(runs.list_runs()):
        try:
            cand = runs.load_run(d)
        except _PACK_LOAD_ERRORS as exc:
            skipped_packs.append(f"skipped unreadable pack {d} ({type(exc).__name__})")
            continue
        if run is None:
            run = cand  # facts / correlation come from the newest loadable pack
        if fundamentals_usable(cand.fundamentals):
            fund_run = cand  # business facts: newest pack whose fundamentals are usable
            break
    pack_date = run.date if run is not None else None
    facts = run.facts if run is not None else None
    if fund_run is None:
        fund_run = run
    fundamentals = fund_run.fundamentals if fund_run is not None else None
    constituents = fund_run.constituents if fund_run is not None else None
    fundamentals_from = None
    if run is not None and fund_run is not None and fund_run.date != run.date:
        fundamentals_from = (run.date, fund_run.date)
    corr = None
    if pack_date:
        cpath = runs.RUNS_DIR / pack_date / "correlation_1y.csv"
        if cpath.exists():
            corr = pd.read_csv(cpath, index_col="ticker")
    breadth: dict = {}
    if fundamentals is not None and "est_eps_up90_1y_share" in fundamentals:
        breadth = fundamentals["est_eps_up90_1y_share"].to_dict()

    pack_tickers = list(facts.index) if facts is not None else []
    mix_tickers = {t for m in extra_mixes.values() for t in m if t != holdings.CASH}
    # every recorded position is downloaded; which are held comes from the validated `cur`
    tickers = sorted(
        {str(t) for t in positions.index} | set(targeted) | set(pack_tickers) | mix_tickers
    )
    today = _now().astimezone(NY_TZ)
    closes, dropped_bar = drop_unfinished_bar(
        _download_closes(tickers, "2y").dropna(how="all"), today
    )
    price_date = f"{closes.index[-1]:%Y-%m-%d}"
    prices = {
        t: float(closes[t].dropna().iloc[-1])
        for t in closes.columns
        if not closes[t].dropna().empty
    }

    try:
        cur, total = current_weights(positions, prices, cash)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    held = [str(t) for t in cur.index if cur.loc[t, "shares"] > 0]

    gates = {t: gate(t, closes.get(t), fundamentals, facts, rules, constituents) for t in tickers}
    facts_ = facts if facts is not None else pd.DataFrame(index=pd.Index([], name="ticker"))
    prior_of: dict[str, str] = {}
    if pack_date and (runs.RUNS_DIR / pack_date / "prior.csv").exists():
        try:
            thirds = pd.read_csv(runs.RUNS_DIR / pack_date / "prior.csv", index_col="ticker")
            prior_of = thirds["prior_tercile"].dropna().astype(str).to_dict()
        except _PACK_LOAD_ERRORS:
            skipped_packs.append(f"unreadable prior.csv in pack {pack_date}")

    # the same rules with no target list: what they pick today. Frozen rows are not up
    # for re-selection; with auto_select on, target.yaml then follows the pick, before
    # any action below is computed, so this run's sheet and decisions use the new mix
    frozen = {r.ticker for r in target.rows if r.freeze}
    picked = fresh_selection(
        facts_,
        gates,
        rules,
        prior_of,
        corr,
        [t for t in etf_universe.ranking_universe() if t not in frozen],
        kept=sorted(t for t in held if t in frozen),
        n=sum(not r.freeze for r in target.rows),
        # the anti-churn head start belongs to auto_select: without it the block answers
        # "what would the rules pick with no list", so nobody starts ahead
        incumbents=[r.ticker for r in target.rows if not r.freeze] if rules.auto_select else [],
        min_edge=rules.auto_min_edge if rules.auto_select else 0.0,
    )
    auto_lines: list[str] = []
    if rules.auto_select:
        blank = fund_run.meta.get("holdings_without_data_share") if fund_run else None
        blockers = auto_select_blockers(
            price_date,
            f"{today:%Y-%m-%d}",
            pack_date,
            fundamentals_usable(fundamentals),
            fundamentals_from,
            float(blank) if isinstance(blank, int | float) else None,
            rules,
        )
        target_path = Path(args.target or TARGET_PATH)
        log_path = Path(
            args.changes_log
            or (
                target_path.with_name("target_changes.csv")
                if args.target
                else _ROOT / "analysis" / "target_changes.csv"
            )
        )
        target, auto_lines = auto_select(
            target_path,
            target,
            picked,
            gates,
            corr,
            facts,
            blockers,
            price_date,
            pack_date,
            log_path,
            prices,
        )
        targeted = [r.ticker for r in target.rows]
    slots = [r.ticker for r in target.rows if not r.freeze]

    trailing = sorted(
        {
            c["ticker"]
            for r in target.rows
            for c in (r.wait_for, r.exit_if)
            if c is not None and c["when"] in watch.CHANDELIER_KINDS
        }
    )
    highs = lows = None
    if trailing:  # the same bars as the closes: today's unfinished bar is dropped there too
        highs, lows = (x.reindex(closes.index) for x in _download_high_low(trailing, "2y"))
    conds = evaluate_conditions(target, closes, breadth, pack_date, highs=highs, lows=lows)
    eff = effective_targets(cur, target, gates, conds)
    act0 = actions(eff, prices, total, rules.band_pp)
    # the cap clusters held + targeted only: a --mix ticker must not bridge two clusters
    cluster_of = clusters(list(dict.fromkeys([*held, *targeted])), corr, rules.cluster_rho)
    act = apply_cluster_cap(act0, cluster_of, rules, total, prices)

    section1 = held + [t for t in targeted if t not in held]
    held_gates = gate_table(gates, section1)

    exclude = set(held) | set(targeted)
    rule_mix = {t: float(x) for t, x in act["effective_pct"].items()}
    returns_1y = closes.pct_change(fill_method=None).tail(ta.TRADING_DAYS)
    mix_corr = corr_to_mix(returns_1y, rule_mix)
    ranked = challengers(facts_, gates, exclude, corr, mix_corr)
    sells = [t for t in act.index if act.loc[t, "action"] == "SELL"]
    options = {t: replacement_options(t, facts_, ranked) for t in sells}

    mixes: dict[str, dict[str, float]] = {
        "current": {t: float(x) for t, x in act["current_pct"].items()},
        "rule-implied": rule_mix,
    }
    mixes.update(extra_mixes)
    mixes = {k: {t: w for t, w in m.items() if w} for k, m in mixes.items()}
    risk_tickers = sorted({t for m in mixes.values() for t in m if t != holdings.CASH})
    unpriced = [t for t in risk_tickers if t not in prices]
    if unpriced:
        print(f"no price history for {unpriced}", file=sys.stderr)
        return 1
    # Section 5 display: current / rule-implied use the cap's clusters; each --mix is
    # clustered on its own, among its tickers and the held + targeted ones
    conc_per_mix = {}
    for k, m in mixes.items():
        own = {t: w for t, w in m.items() if t != holdings.CASH}
        cof = cluster_of
        if k in extra_mixes:
            cof = clusters(list(dict.fromkeys([*held, *targeted, *own])), corr, rules.cluster_rho)
        conc_per_mix[k] = concentration(own, cof)
    risk_summary = risk_per_mix = None
    if risk_tickers:
        rets = holdings.aligned_returns(closes[risk_tickers], ta.TRADING_DAYS)
        risk_summary, risk_per_mix = holdings.compare_mixes(rets, mixes)

    shortfall = None
    if "CASH" in act.index and "cash_shortfall" in act.loc["CASH", "reasons"]:
        shortfall = -float(act.loc["CASH", "effective_pct"])
    dust = {
        str(t): float(eff.loc[t, "value_usd"]) for t in eff.index if "dust" in eff.loc[t, "reasons"]
    }
    low_coverage = []
    for t in section1:
        b = gates[t]["business"]
        if b["lookthru_quality"] == "unreliable":
            lo = b["metric_lo"]
            worst = f"worst case {lo:+.1%}" if lo is not None else "worst case n/a"
            low_coverage.append(
                f"{t}: look-through sees {b['fund_cov']:.0%} of the fund (unreliable); {worst}"
            )
    warnings = staleness_warnings(
        price_date,
        pack_date,
        doc.get("as_of"),
        rules,
        holdings.missing_from_watchlist(held, etf_universe.universe_tickers()),
        cash is not None,
        condition_error_labels(conds),
        cash_shortfall_pp=shortfall,
        today=f"{today:%Y-%m-%d}",
        dropped_bar=dropped_bar,
        bar_dates={t: gates[t]["trend"]["bar_date"] for t in section1},
        pack_has_fundamentals=fundamentals_usable(fundamentals),
        dust=dust,
        low_coverage=low_coverage,
        fundamentals_from=fundamentals_from,
        skipped_packs=skipped_packs,
        concentration_notes=concentration_notes(
            rules, conc_per_mix["rule-implied"], act0, act, cluster_of
        ),
    )

    # the closes every level is measured against, checked with a second source
    checked = price_check.check(
        {t: closes[t].dropna() for t in section1 if t in closes and not closes[t].dropna().empty}
    )
    price_line, price_warnings = price_check_text(price_check.summary(checked), checked)
    # a rewrite (or a refused one) of the owner's target.yaml leads the page
    warnings = [*auto_lines[:1], *price_warnings, *warnings]
    evidence = evidence_table(section1, runs.RUNS_DIR / pack_date) if pack_date else None

    trail = {}
    if facts is not None and "chandelier_stop" in facts:
        trail = pd.to_numeric(facts["chandelier_stop"], errors="coerce").dropna().to_dict()

    # a replacement must be a different theme from what stays in the mix or is targeted
    kept = sorted(
        set(targeted)
        | {str(t) for t in act.index if t != holdings.CASH and act.loc[t, "effective_pct"] > 0}
    )
    repl = replacements(ranked, gates, rules, prior_of, corr, kept)
    edge = rules.auto_min_edge if rules.auto_select else 0.0
    selection_lines = [*auto_lines, *selection_notes(picked, slots, gates, edge)]
    shown = list(picked.index[:SELECTION_SHOWN]) + [
        t for t in slots if t in picked.index[SELECTION_SHOWN:]
    ]
    loss_at_exit = stop_risk(act, conds, prices, trail, rules.max_loss_per_position_pp)
    stem = Path(args.stem or _ROOT / "data" / "review")
    stem.parent.mkdir(parents=True, exist_ok=True)
    sheet = decision_sheet(
        act,
        conds,
        gates,
        loss_at_exit,
        prior_of,
        target,
        qualified(repl, REPLACEMENTS_SHOWN),
        load_gate_record(args.replay or stem.with_name("rule_replay.csv")),
    )
    history_path = stem.with_name(stem.name + "_history.json")
    history = load_history(history_path)
    now_actions = {str(t): str(act.loc[t, "action"]) for t in act.index if t != holdings.CASH}
    since, before = previous_actions(history, price_date)

    md = review_md(
        price_date=price_date,
        pack_date=pack_date,
        holdings_as_of=doc.get("as_of"),
        warnings=warnings,
        held_gates=held_gates,
        challengers=ranked.head(args.top),
        n_passing=len(ranked),
        actions=act,
        options=options,
        risk_summary=risk_summary,
        risk_per_mix=risk_per_mix,
        conds=conds,
        concentration_per_mix=conc_per_mix,
        fundamentals_date=fund_run.date if fund_run is not None else None,
        stop_risk=loss_at_exit,
        replacements=repl,
        decisions=sheet,
        changes=action_changes(before, now_actions) if before is not None else [],
        changes_since=since,
        price_line=price_line,
        evidence=evidence,
        selection=picked.loc[shown],
        selection_lines=selection_lines,
    )
    out = stem.with_suffix(".md")
    out.write_text(md)
    save_history(history_path, history, price_date, now_actions)
    # the decision sheet for other tools (edca.py reads it): same rows, same words
    stem.with_name(stem.name + "_decisions.json").write_text(
        json.dumps(
            {
                "price_date": price_date,
                "pack_date": pack_date,
                "rows": {
                    str(t): {c: str(r[c]) for c in DECISION_COLS} for t, r in sheet.iterrows()
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    runmeta.write_sidecar(out, runmeta.run_meta())
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
