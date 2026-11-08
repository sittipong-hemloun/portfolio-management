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
from dataclasses import dataclass, field
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))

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
