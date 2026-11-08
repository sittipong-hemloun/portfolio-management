"""Apply the owner's written rules to the owner's holdings. Facts and arithmetic.

`config/target.yaml` holds the owner's target weights and rules (pure data, edited
by the owner, never written here). `config/holdings.yaml` holds what the owner
actually has. This module prints what the OWNER's rules imply per position
(HOLD / ADD / TRIM / SELL / WAIT, the rule that fired, from-% -> to-%) — the same
boundary as `src/edca.py`. It never invents a target weight and never puts a new
ticker into the mix; new tickers appear only as a candidate list the owner may copy
into target.yaml. The result of the rules is not advice; opinions stay in REPORT.md.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

import analytics as ta  # noqa: E402
import watch  # noqa: E402

TARGET_PATH = _ROOT / "config" / "target.yaml"
GATE_POLICIES = ("cash", "keep")

_TOP_KEYS = {"as_of", "note", "rules", "targets"}
_ROW_KEYS = {"ticker", "weight", "freeze", "wait_for", "exit_if", "on_gate_fail", "on_unknown"}


@dataclass(frozen=True)
class Rules:
    band_pp: float = 5.0
    min_growth: float = 0.0
    slow_growth: float = 0.07
    min_coverage: float = 0.5
    min_fund_cov: float = 0.5
    fresh_death_cross_days: int = 10
    on_gate_fail: str = "cash"
    on_unknown: str = "keep"
    max_pack_age_days: int = 14
    max_holdings_age_days: int = 7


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


def _rules(raw: object) -> Rules:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("`rules` must be a mapping")
    unknown = set(raw) - set(Rules.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown rules key(s): {sorted(unknown)}")
    r = Rules(**raw)
    if r.band_pp < 0:
        raise ValueError(f"band_pp must be >= 0, got {r.band_pp}")
    for name in ("min_coverage", "min_fund_cov"):
        if not 0 <= getattr(r, name) <= 1:
            raise ValueError(f"{name} must be within [0, 1], got {getattr(r, name)}")
    for name in ("fresh_death_cross_days", "max_pack_age_days", "max_holdings_age_days"):
        if getattr(r, name) < 0:
            raise ValueError(f"{name} must be >= 0, got {getattr(r, name)}")
    for name in ("on_gate_fail", "on_unknown"):
        if getattr(r, name) not in GATE_POLICIES:
            raise ValueError(f"{name} must be one of {GATE_POLICIES}, got {getattr(r, name)!r}")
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
    if kind not in watch.SMA_KINDS:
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
        if weight <= 0:
            raise ValueError(f"{ticker}: weight must be > 0, got {weight}")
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
    doc = yaml.safe_load(Path(path or TARGET_PATH).read_text()) or {}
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
) -> dict:
    """Business-demand gate from consensus look-through revenue growth (spec section 7).

    Own row first; when its coverage is short and the fund is a leveraged one whose
    `letf_underlying` is in the pack, the underlying's row is used (`via`).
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
    if np.isnan(metric) or np.isnan(cov) or cov < rules.min_coverage:
        status = "unknown"
    elif metric > rules.min_growth:
        status = "pass"
    else:
        status = "fail"
    flip = None
    if status == "fail":
        flip = f"consensus > {rules.min_growth:.0%} (now {metric:+.1%})"
    return {
        "metric": _val(metric),
        "cov": _val(cov),
        "via": via,
        "fund_cov": _val(fund_cov),
        "low_fund_cov": bool(not np.isnan(fund_cov) and fund_cov < rules.min_fund_cov),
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
    if "below_sma200" in out["fail"]:
        out["flip"] = f"close > {ma:.2f} (SMA200, {float(ma) / last - 1:+.1%})"
    return out


_TREND_REASON = {
    "below_sma200": "gate_fail_trend",
    "fresh_death_cross": "gate_fail_death_cross",
}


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
) -> dict:
    business = business_gate(ticker, fundamentals, facts, rules)
    trend = trend_gate(close if close is not None else pd.Series(dtype=float), rules)
    verdict, reasons = gate_verdict(business, trend)
    return {"business": business, "trend": trend, "verdict": verdict, "reasons": reasons}


def gate_table(gates: Mapping[str, dict], tickers: list[str]) -> pd.DataFrame:
    """Section 1 rows, index = tickers."""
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
                "low_fund_cov": b["low_fund_cov"],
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
    return pd.DataFrame(rows, index=pd.Index(tickers, name="ticker"))
