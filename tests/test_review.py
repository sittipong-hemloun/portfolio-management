from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import review as rv
import watch

NY = ZoneInfo("America/New_York")
PACK_1108 = Path(__file__).resolve().parent.parent / "analysis" / "runs" / "2026-11-08"

# The spec section 6 example (docs/superpowers/specs/2026-11-08-port-review-design.md).
# Value assertions live on this copy, not on config/target.yaml, which the owner edits.
SPEC_TARGET = """\
as_of: "2026-11-08"
note: "path 2 — 30/35/35 model from REPORT 2026-11-01/11-08"
rules:
  band_pp: 5
  min_growth: 0.0
  slow_growth: 0.07
  min_coverage: 0.5
  fresh_death_cross_days: 10
  on_gate_fail: cash
  on_unknown: keep
  max_pack_age_days: 14
  max_holdings_age_days: 7
targets:
- ticker: IBB
  weight: 35
  wait_for: {when: close_below, level: 212.00}
  exit_if:  {when: close_below, level: 196.04}
- ticker: SKYY
  weight: 35
  wait_for: {when: close_above, level: 155.76}
  exit_if:  {when: close_below, level: 135.23}
- ticker: SMH
  weight: 30
  wait_for: {when: close_above_sma200}
- ticker: TTXU
  freeze: true
- ticker: AIS
  freeze: true
"""


def test_real_target_file_loads():
    t = rv.load_target()  # structure only: the owner edits the values
    tickers = [r.ticker for r in t.rows]
    assert len(set(tickers)) == len(tickers)
    assert sum(r.weight for r in t.rows if not r.freeze and r.weight is not None) <= 100
    conds = [c for r in t.rows for c in (r.wait_for, r.exit_if) if c is not None]
    assert all(c["when"] in watch.KINDS for c in conds)


def test_spec_example_target_values(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text(SPEC_TARGET)
    t = rv.load_target(p)
    assert [r.ticker for r in t.rows] == ["IBB", "SKYY", "SMH", "TTXU", "AIS"]
    ibb = t.rows[0]
    assert (
        ibb.weight == 35
        and ibb.wait_for["when"] == "close_below"
        and ibb.wait_for["level"] == 212.0
    )
    assert ibb.exit_if["level"] == 196.04
    assert ibb.wait_for["note"] == "wait_for" and ibb.exit_if["note"] == "exit_if"
    assert t.rows[3].freeze and t.rows[3].weight is None
    assert t.rules.band_pp == 5 and t.rules.on_gate_fail == "cash"
    assert t.rows[2].wait_for["level"] is None
    assert t.rules.dust_usd == 5.0 and t.rules.max_price_age_bdays == 3  # defaults


@pytest.mark.parametrize(
    "body",
    [
        "targets:\n- {ticker: A, weight: 60}\n- {ticker: B, weight: 41}\n",
        "targets:\n- {ticker: A, weight: 10, freeze: true}\n",
        "targets:\n- {ticker: A, weight: 10}\n- {ticker: a, weight: 10}\n",
        "targets:\n- {ticker: A, weight: 0}\n",
        "targets:\n- {ticker: A, weight: .nan}\n",
        "targets:\n- {ticker: A, weight: .inf}\n",
        "targets:\n- {ticker: A}\n",
        "targets:\n- {ticker: CASH, weight: 10}\n",
        "targets:\n- {ticker: A, weight: 10, wait_for: {when: close_above}}\n",
        "targets:\n- {ticker: A, weight: 10, exit_if: {when: crosses, level: 1}}\n",
        "rules: {on_gate_fail: sell}\ntargets:\n- {ticker: A, weight: 10}\n",
        "rules: {band_pp: -1}\ntargets:\n- {ticker: A, weight: 10}\n",
        "rules: {min_coverage: 1.5}\ntargets:\n- {ticker: A, weight: 10}\n",
        "rules: {band_pp_typo: 3}\ntargets:\n- {ticker: A, weight: 10}\n",
        "rules: {dust_usd: -1}\ntargets:\n- {ticker: A, weight: 10}\n",
        "rules: {max_price_age_bdays: -1}\ntargets:\n- {ticker: A, weight: 10}\n",
        "targets:\n- {ticker: A, weight: 10, wieght: 5}\n",
        "rules: {}\n",
        "",
    ],
)
def test_load_target_rejects(tmp_path, body):
    p = tmp_path / "t.yaml"
    p.write_text(body)
    with pytest.raises(ValueError):
        rv.load_target(p)


def test_frozen_weight_does_not_count_toward_100(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("targets:\n- {ticker: A, weight: 100}\n- {ticker: B, freeze: true}\n")
    assert rv.load_target(p).rows[1].freeze


def test_empty_targets_list_means_all_cash(tmp_path):
    p = tmp_path / "t.yaml"
    p.write_text("targets: []\n")
    assert rv.load_target(p).rows == []


def _fund(**rows):  # etf -> dict of columns
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("etf")


R = rv.Rules()


def test_letf_falls_back_to_underlying():
    f = _fund(
        URAA={
            "est_rev_growth_1y_lookthru": np.nan,
            "est_rev_growth_1y_lookthru_cov": 0.0,
            "weight_covered": 0.231,
        },
        URA={
            "est_rev_growth_1y_lookthru": 0.0994,
            "est_rev_growth_1y_lookthru_cov": 0.761,
            "weight_covered": 0.492,
        },
    )
    x = pd.DataFrame(
        {"letf_underlying": ["URA", np.nan]}, index=pd.Index(["URAA", "URA"], name="ticker")
    )
    b = rv.business_gate("URAA", f, x, R)
    assert b["via"] == "URA" and b["status"] == "pass" and b["metric"] == pytest.approx(0.0994)


def test_own_row_used_without_underlying_and_unreliable_quality_only_flags():
    f = _fund(
        TTXU={
            "est_rev_growth_1y_lookthru": 0.1377,
            "est_rev_growth_1y_lookthru_cov": 1.0,
            "weight_covered": 0.072,
        }
    )
    b = rv.business_gate("TTXU", f, None, R)
    assert b["via"] is None and b["status"] == "pass"
    assert b["fund_cov"] == pytest.approx(0.072) and b["lookthru_quality"] == "unreliable"
    assert b["metric_lo"] is None  # no constituents given


def test_business_unknown_and_slow():
    f = _fund(
        A={
            "est_rev_growth_1y_lookthru": 0.2,
            "est_rev_growth_1y_lookthru_cov": 0.3,
            "weight_covered": 1.0,
        },
        B={
            "est_rev_growth_1y_lookthru": 0.05,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 1.0,
        },
        C={
            "est_rev_growth_1y_lookthru": -0.01,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 1.0,
        },
    )
    assert rv.business_gate("A", f, None, R)["status"] == "unknown"
    assert rv.business_gate("ZZZ", f, None, R)["status"] == "unknown"  # not in pack
    b = rv.business_gate("B", f, None, R)
    assert b["status"] == "pass" and b["slow"] is True
    c = rv.business_gate("C", f, None, R)
    assert c["status"] == "fail" and "now -1.0%" in c["flip"]


@pytest.mark.parametrize(
    "vs, d, days, status, fail",
    [
        (0.067, "up", 102, "pass", []),
        (0.0, "up", 50, "fail", ["below_sma200"]),  # close == SMA200 -> fail (spec: <=)
        (-0.111, "up", 342, "fail", ["below_sma200"]),
        (0.05, "down", 10, "fail", ["fresh_death_cross"]),  # = fresh_death_cross_days -> veto
        (0.05, "down", 11, "pass", []),
        (0.05, None, None, "pass", []),  # no cross in history (AIS / TTXU)
        (None, None, None, "unknown", []),
    ],
)
def test_trend_status(vs, d, days, status, fail):
    assert rv.trend_status(vs, d, days, R) == (status, fail)


def test_trend_gate_on_closes_skips_trailing_nan_and_short_history():
    idx = pd.bdate_range("2025-01-01", periods=260)
    up = pd.Series(np.linspace(100, 160, 260), index=idx)
    nan_row = pd.Series([np.nan], index=[idx[-1] + pd.offsets.BDay()])
    g = rv.trend_gate(pd.concat([up, nan_row]), R)
    assert g["status"] == "pass" and g["last_close"] == pytest.approx(160.0)
    assert rv.trend_gate(up.tail(150), R)["status"] == "unknown"
    down = pd.Series(np.linspace(160, 100, 260), index=idx)
    g = rv.trend_gate(down, R)
    assert g["status"] == "fail" and g["flip"].startswith("close > ")
    # flip % is the rise needed to reach the SMA200: positive, = sma200 / last_close - 1
    pct = float(g["flip"].split("SMA200, ")[1].rstrip("%)")) / 100
    assert pct > 0 and pct == pytest.approx(g["sma200"] / g["last_close"] - 1, abs=0.001)


def _path(points, n):
    """Log-linear closes through (bar position, price) anchors, n business days to 2026-11-06."""
    xs, ys = zip(*points, strict=True)
    idx = pd.bdate_range(end="2026-11-06", periods=n)
    return pd.Series(np.exp(np.interp(np.arange(n), xs, np.log(ys))), index=idx)


def test_trend_gate_death_cross_only_has_flip_text():
    # flat-ish rise, sharp dip, sharp rebound: above SMA200 but SMA50 crossed down 9 sessions ago
    g = rv.trend_gate(_path([(0, 100), (379, 110), (394, 80), (399, 120)], 400), R)
    assert g["fail"] == ["fresh_death_cross"] and g["cross_days"] == 9
    assert g["flip"] == (
        "death cross 9 sessions ago (≤ 10); clears after 2 more sessions or SMA50 > SMA200"
    )


def test_gate_table_cross_days_render_as_integers():
    from digest import frame_md

    g = rv.gate("U", _path([(0, 20), (335, 49), (499, 13.24)], 500), None, None, R)
    t = rv.gate_table({"U": g, "N": rv.gate("N", None, None, None, R)}, ["U", "N"])
    assert str(t["cross_days"].dtype) == "Int64" and t.loc["U", "cross_days"] == 114
    md = frame_md(t, digits=3)
    assert "| 114 |" in md and "114.000" not in md


def test_gate_table_empty_keeps_columns():
    assert "cross_days" in rv.gate_table({}, []).columns


def test_gate_verdict_combines():
    assert rv.gate_verdict({"status": "pass"}, {"status": "pass", "fail": []}) == ("pass", [])
    assert rv.gate_verdict({"status": "unknown"}, {"status": "fail", "fail": ["below_sma200"]}) == (
        "fail",
        ["gate_fail_trend"],
    )
    assert rv.gate_verdict(
        {"status": "fail"}, {"status": "fail", "fail": ["fresh_death_cross"]}
    ) == ("fail", ["gate_fail_business", "gate_fail_death_cross"])
    assert rv.gate_verdict({"status": "unknown"}, {"status": "pass", "fail": []}) == (
        "unknown",
        [],
    )


def test_gate_without_closes_and_gate_table():
    f = _fund(
        A={
            "est_rev_growth_1y_lookthru": 0.2,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 1.0,
        }
    )
    g = rv.gate("A", None, f, None, R)
    assert g["trend"]["status"] == "unknown" and g["verdict"] == "unknown"
    t = rv.gate_table({"A": g}, ["A"])
    assert t.loc["A", "verdict"] == "unknown"
    for col in ("flip", "trailing", "profitable", "slow"):
        assert col in t.columns


def test_business_gate_is_strict_at_min_growth():
    f = _fund(
        Z={
            "est_rev_growth_1y_lookthru": 0.0,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 1.0,
        }
    )
    assert rv.business_gate("Z", f, None, R)["status"] == "fail"


# ---- Task 4: current weights, conditions, effective targets, actions -------------------


def _cur(rows):  # ticker -> (shares, price)
    pos = pd.DataFrame(
        {"shares": [s for s, _ in rows.values()], "cost_usd": 1.0},
        index=pd.Index(list(rows), name="ticker"),
    )
    return pos, {t: p for t, (_, p) in rows.items()}


def test_current_weights_include_cash_and_reject_missing_price():
    pos, px = _cur({"A": (10, 10.0)})
    cur, total = rv.current_weights(pos, px, 100.0)
    assert total == 200.0 and cur.loc["A", "current_pct"] == pytest.approx(50.0)
    with pytest.raises(ValueError, match="B"):
        rv.current_weights(*_cur({"A": (1, 1.0), "B": (1, np.nan)}), None)


def test_current_weights_all_cash():
    empty = pd.DataFrame(columns=["shares", "cost_usd"]).rename_axis("ticker")
    cur, total = rv.current_weights(empty, {}, 500.0)
    assert total == 500.0 and cur.empty


def _gate(verdict, reasons=()):
    return {"business": {}, "trend": {}, "verdict": verdict, "reasons": list(reasons)}


def _c(met):
    return {"met": met, "distance": 0.01, "level": 1.0, "error": None, "when": "close_below"}


def _cur_frame(**rows):  # ticker -> (shares, value_usd, current_pct)
    return pd.DataFrame(
        {
            "shares": [s for s, _, _ in rows.values()],
            "value_usd": [v for _, v, _ in rows.values()],
            "current_pct": [p for _, _, p in rows.values()],
        },
        index=pd.Index(list(rows), name="ticker"),
        dtype=float,
    )


def _held_cur(pct, total=1000.0):
    if pct is None:
        return _cur_frame()
    return _cur_frame(X=(1.0, pct * total / 100, pct))


def _row(**kw):
    kw.setdefault("weight", 35.0)
    kw.setdefault("freeze", False)
    return rv.TargetRow(ticker="X", **kw)


_WAIT = {"ticker": "X", "when": "close_below", "level": 1.0, "note": "wait_for"}
_STOP = {"ticker": "X", "when": "close_below", "level": 1.0, "note": "exit_if"}
_FAIL_B = _gate("fail", ["gate_fail_business"])
_FAIL_T = _gate("fail", ["gate_fail_trend"])

_CASES = [
    # id, held pct, row (None = not in target), gate, conds, expect (eff, primary, action)
    ("frozen", 6, _row(weight=None, freeze=True), _FAIL_B, {}, (6, "frozen", "FROZEN")),
    ("not_in_target", 88, None, _FAIL_T, {}, (0, "not_in_target", "SELL")),
    (
        "stop_hit",
        35,
        _row(exit_if=_STOP),
        _gate("pass"),
        {("X", "exit_if"): _c(True)},
        (0, "stop_hit", "SELL"),
    ),
    ("gate_fail_cash", 35, _row(), _FAIL_B, {}, (0, "gate_fail_business", "SELL")),
    (
        "gate_fail_keep",
        35,
        _row(on_gate_fail="keep"),
        _FAIL_B,
        {},
        (35, "gate_fail_business", "HOLD"),
    ),
    ("unknown_keep", 29, _row(), _gate("unknown"), {}, (35, "gate_unknown", "ADD")),
    (
        "stop_zone",
        None,
        _row(exit_if=_STOP),
        _gate("pass"),
        {("X", "exit_if"): _c(True)},
        (0, "in_stop_zone", "WAIT"),
    ),
    (
        "waiting",
        None,
        _row(wait_for=_WAIT),
        _gate("pass"),
        {("X", "wait_for"): _c(False)},
        (0, "waiting", "WAIT"),
    ),
    (
        "wait_ignored_once_held",
        35,
        _row(wait_for=_WAIT),
        _gate("pass"),
        {("X", "wait_for"): _c(False)},
        (35, None, "HOLD"),
    ),
    ("not_held_gate_fail", None, _row(), _FAIL_T, {}, (0, "gate_fail_trend", "WAIT")),
    (
        "entry",
        None,
        _row(wait_for=_WAIT),
        _gate("pass"),
        {("X", "wait_for"): _c(True)},
        (35, None, "ADD"),
    ),
    ("first_entry_below_band", None, _row(weight=3.0), _gate("pass"), {}, (3, None, "ADD")),
    ("band_edge", 30, _row(), _gate("pass"), {}, (35, None, "HOLD")),
    ("over_band", 29.99, _row(), _gate("pass"), {}, (35, None, "ADD")),
    ("trim", 45, _row(), _gate("pass"), {}, (35, None, "TRIM")),
    (
        "condition_error",
        35,
        _row(exit_if=_STOP),
        _gate("pass"),
        {("X", "exit_if"): _c(None)},
        (35, None, "HOLD"),
    ),
    ("target_not_in_pack", None, _row(), _gate("unknown"), {}, (0, "gate_unknown", "WAIT")),
]


@pytest.mark.parametrize(
    "pct,row,gate,conds,expect",
    [c[1:] for c in _CASES],
    ids=[c[0] for c in _CASES],
)
def test_effective_target_and_action_table(pct, row, gate, conds, expect):
    target = rv.Target(None, rv.Rules(), [row] if row else [])
    gates = {"X": gate}
    eff = rv.effective_targets(_held_cur(pct), target, gates, conds)
    total = 1000.0
    out = rv.actions(eff, {"X": 10.0}, total, target.rules.band_pp)
    e, primary, act = expect
    r = out.loc["X"]
    assert r["effective_pct"] == pytest.approx(e)
    assert r["primary_reason"] == primary
    assert r["action"] == act
    if act in ("HOLD", "WAIT", "FROZEN"):
        assert r["trade_usd"] == 0.0
    if act == "ADD" and pct is None:
        assert r["trade_usd"] == pytest.approx(e / 100 * total)
    if act == "TRIM":
        assert r["trade_usd"] < 0
    if act == "SELL":
        assert r["trade_usd"] == pytest.approx(-(pct or 0) * total / 100)
    if gate["verdict"] == "fail":
        assert set(gate["reasons"]) <= set(r["reasons"])
    if row is None:
        assert "not_in_target" in r["reasons"]
    if conds.get(("X", "exit_if"), {}).get("met", True) is None:
        assert "condition_error" in r["reasons"]


def test_reasons_collect_every_applicable_reason():
    eff = rv.effective_targets(_held_cur(88), rv.Target(None, rv.Rules(), []), {"X": _FAIL_T}, {})
    assert eff.loc["X", "reasons"] == ["not_in_target", "gate_fail_trend"]


def test_missing_gate_counts_as_unknown_and_wait_for_error_flags():
    row = _row(wait_for=_WAIT)
    target = rv.Target(None, rv.Rules(), [row])
    eff = rv.effective_targets(_held_cur(None), target, {}, {("X", "wait_for"): _c(None)})
    assert eff.loc["X", "primary_reason"] == "waiting"
    assert {"waiting", "gate_unknown", "condition_error"} <= set(eff.loc["X", "reasons"])
    assert eff.loc["X", "effective_pct"] == 0


def test_frozen_not_held_is_zero_and_frozen():
    target = rv.Target(None, rv.Rules(), [_row(weight=None, freeze=True)])
    eff = rv.effective_targets(_held_cur(None), target, {"X": _gate("pass")}, {})
    out = rv.actions(eff, {}, 1000.0, 5.0)
    assert out.loc["X", "effective_pct"] == 0 and out.loc["X", "action"] == "FROZEN"


def test_cash_row_is_the_remainder():
    cur = _cur_frame(URAA=(440.0, 880.0, 88.0))
    rows = [
        rv.TargetRow("IBB", 35.0, False, {**_WAIT, "ticker": "IBB"}),
        rv.TargetRow("SKYY", 35.0, False, {**_WAIT, "ticker": "SKYY"}),
    ]
    target = rv.Target(None, rv.Rules(), rows)
    conds = {("IBB", "wait_for"): _c(False), ("SKYY", "wait_for"): _c(False)}
    gates = {"URAA": _FAIL_T, "IBB": _gate("pass"), "SKYY": _gate("pass")}
    eff = rv.effective_targets(cur, target, gates, conds)
    assert list(eff.index) == ["URAA", "IBB", "SKYY"]
    out = rv.actions(eff, {"URAA": 2.0}, 1000.0, 5.0)
    assert out.loc["CASH", "effective_pct"] == pytest.approx(100.0)
    assert out.loc["CASH", "current_pct"] == pytest.approx(12.0)
    assert out.loc["URAA", "action"] == "SELL" and out.loc["URAA", "trade_shares"] == -440.0
    assert np.isnan(out.loc["IBB", "trade_shares"])  # no price given -> NaN
    assert out.loc["CASH", "to_pct"] == pytest.approx(100.0)  # cash after the listed trades


def test_evaluate_conditions_uses_watch_vocabulary():
    idx = pd.bdate_range("2026-10-01", periods=5)
    closes = pd.DataFrame({"IBB": [210.0, 211.0, 212.5, 214.0, 213.63]}, index=idx)
    row = rv.TargetRow(
        "IBB",
        35.0,
        False,
        {"ticker": "IBB", "when": "close_below", "level": 212.0, "note": "wait_for"},
        {"ticker": "IBB", "when": "close_below_sma200", "level": None, "note": "exit_if"},
    )
    c = rv.evaluate_conditions(rv.Target(None, rv.Rules(), [row]), closes, None, None)
    w = c[("IBB", "wait_for")]
    assert w["met"] is False and w["when"] == "close_below"
    assert w["distance"] == pytest.approx(213.63 / 212 - 1, abs=1e-4)
    e = c[("IBB", "exit_if")]  # 5 bars < 200 -> cannot evaluate
    assert e["met"] is None and e["error"] == "fewer_than_200_bars"
    assert c.keys() == {("IBB", "wait_for"), ("IBB", "exit_if")}


def test_all_cash_account_flows_through_without_warnings():
    import holdings

    cur, total = rv.current_weights(holdings.positions_frame({}), {}, 1000.0)
    row = rv.TargetRow("IBB", 35.0, False, {**_WAIT, "ticker": "IBB"})
    target = rv.Target(None, rv.Rules(), [row])
    eff = rv.effective_targets(cur, target, {"IBB": _gate("pass")}, {("IBB", "wait_for"): _c(True)})
    out = rv.actions(eff, {"IBB": 200.0}, total, 5.0)
    assert out.loc["IBB", "action"] == "ADD" and out.loc["IBB", "trade_usd"] == 350.0
    assert out.loc["IBB", "trade_shares"] == pytest.approx(1.75)
    assert out.loc["CASH", "current_pct"] == pytest.approx(100.0)


@pytest.mark.parametrize("bad", [None, "abc", -1, float("inf")])
def test_current_weights_rejects_bad_shares(bad):
    pos, px = _cur({"A": (1, 1.0), "B": (1, 1.0)})
    pos["shares"] = pos["shares"].astype(object)
    pos.loc["B", "shares"] = bad
    with pytest.raises(ValueError, match="B") as e:
        rv.current_weights(pos, px, None)
    assert "A" not in str(e.value).split("[")[1]


def test_current_weights_zero_shares_is_allowed_not_held():
    pos, px = _cur({"A": (0, np.nan), "B": (2, 5.0)})
    cur, total = rv.current_weights(pos, px, None)
    assert total == 10.0 and cur.loc["A", "current_pct"] == 0


def test_cash_shortfall_flagged_not_rescaled():
    cur = _cur_frame(TTXU=(1.0, 60.0, 6.0))
    rows = [rv.TargetRow("TTXU", None, True)] + [
        rv.TargetRow(t, w) for t, w in (("IBB", 35.0), ("SKYY", 35.0), ("SMH", 30.0))
    ]
    target = rv.Target(None, rv.Rules(), rows)
    gates = {t: _gate("pass") for t in ("TTXU", "IBB", "SKYY", "SMH")}
    out = rv.actions(rv.effective_targets(cur, target, gates, {}), {}, 1000.0, 5.0)
    assert out.loc["CASH", "effective_pct"] == pytest.approx(-6.0)
    assert out.loc["CASH", "reasons"] == ["cash_shortfall"]
    assert out.loc["CASH", "primary_reason"] == "cash_shortfall"
    assert out.loc["IBB", "effective_pct"] == 35.0  # weights untouched


def test_normal_case_has_no_cash_shortfall():
    eff = rv.effective_targets(
        _held_cur(35), rv.Target(None, rv.Rules(), [_row()]), {"X": _gate("pass")}, {}
    )
    out = rv.actions(eff, {"X": 10.0}, 1000.0, 5.0)
    assert out.loc["CASH", "reasons"] == [] and out.loc["CASH", "primary_reason"] is None


@pytest.mark.parametrize("col", ["current_pct", "effective_pct"])
def test_actions_raise_on_non_finite_weight(col):
    eff = rv.effective_targets(
        _held_cur(35), rv.Target(None, rv.Rules(), [_row()]), {"X": _gate("pass")}, {}
    )
    eff.loc["X", col] = np.nan
    with pytest.raises(ValueError, match="X"):
        rv.actions(eff, {"X": 10.0}, 1000.0, 5.0)


_SKYY_WAIT = {"ticker": "SKYY", "when": "close_above", "level": 155.76, "note": "wait_for"}


def _skyy(shares, cash=2156.88):
    """The reviewer's case: SKYY at 140, wait_for close_above 155.76 not met, gate pass."""
    pos, px = _cur({"SKYY": (shares, 140.0)})
    cur, total = rv.current_weights(pos, px, cash)
    target = rv.Target(None, rv.Rules(), [rv.TargetRow("SKYY", 35.0, False, _SKYY_WAIT)])
    conds = {("SKYY", "wait_for"): {**_c(False), "when": "close_above", "level": 155.76}}
    eff = rv.effective_targets(cur, target, {"SKYY": _gate("pass")}, conds)
    return eff, rv.actions(eff, px, total, target.rules.band_pp)


def test_dust_position_counts_as_not_held_so_entry_rule_applies():
    eff, out = _skyy(0.01)  # $1.40 < dust_usd 5
    r = out.loc["SKYY"]
    assert not r["held"] and r["action"] == "WAIT" and r["effective_pct"] == 0
    assert r["primary_reason"] == "waiting" and r["reasons"] == ["waiting", "dust"]
    assert r["trade_usd"] == 0.0
    # the dust still counts in total and current_pct
    assert r["current_pct"] == pytest.approx(1.4 / (1.4 + 2156.88) * 100)
    assert out.loc["CASH", "current_pct"] == pytest.approx(100 - r["current_pct"])
    _, none = _skyy(0.0)
    assert none.loc["SKYY", "action"] == "WAIT" and "dust" not in none.loc["SKYY", "reasons"]


def test_position_at_or_above_dust_is_held_and_unaffected():
    for shares in (5.0 / 140.0, 0.05):  # exactly dust_usd, and $7.00
        _, out = _skyy(shares)
        r = out.loc["SKYY"]
        assert r["held"] and "dust" not in r["reasons"]
        assert r["action"] == "ADD"  # wait_for is ignored once held


def test_dust_is_never_the_primary_reason():
    pos, px = _cur({"X": (0.01, 10.0)})  # $0.10, targeted, no conditions, gate pass
    cur, total = rv.current_weights(pos, px, 1000.0)
    eff = rv.effective_targets(cur, rv.Target(None, rv.Rules(), [_row()]), {"X": _gate("pass")}, {})
    assert eff.loc["X", "reasons"] == ["dust"] and eff.loc["X", "primary_reason"] is None
    out = rv.actions(eff, px, total, 5.0)
    assert out.loc["X", "action"] == "ADD"
    assert out.loc["X", "trade_usd"] == pytest.approx(
        round((35 - cur.loc["X", "current_pct"]) * total / 100, 2)
    )


def test_sell_sizes_are_the_whole_position():
    pos, px = _cur({"X": (5.0, 7.333)})  # $36.665: cents rounding would bite
    cur, total = rv.current_weights(pos, px, 963.5)
    eff = rv.effective_targets(cur, rv.Target(None, rv.Rules(), []), {"X": _FAIL_T}, {})
    out = rv.actions(eff, px, total, 5.0)
    r = out.loc["X"]
    assert r["action"] == "SELL" and r["to_pct"] == 0.0
    assert r["trade_shares"] == -5.0  # exactly, not a rounded USD / price
    assert r["trade_usd"] == -cur.loc["X", "value_usd"]


def test_cash_to_pct_is_cash_after_the_listed_trades():
    cur = _cur_frame(A=(1.0, 330.0, 33.0))  # HOLD (within band of 35)
    rows = [rv.TargetRow("A", 35.0), rv.TargetRow("B", 20.0, False, {**_WAIT, "ticker": "B"})]
    conds = {("B", "wait_for"): _c(False)}
    gates = {"A": _gate("pass"), "B": _gate("pass")}
    out = rv.actions(
        rv.effective_targets(cur, rv.Target(None, rv.Rules(), rows), gates, conds),
        {"A": 330.0},
        1000.0,
        5.0,
    )
    assert out.loc["A", "action"] == "HOLD" and out.loc["B", "action"] == "WAIT"
    assert out.loc["CASH", "effective_pct"] == pytest.approx(65.0)
    assert out.loc["CASH", "to_pct"] == pytest.approx(67.0)


def test_cash_row_has_no_negative_zero():
    # 18.4 + 68.4 + 13.2 sums to 100 + 1.4e-14 in floats: CASH would print "-0.00"
    cur = _cur_frame(A=(1.0, 18.4, 18.4), B=(1.0, 68.4, 68.4), C=(1.0, 13.2, 13.2))
    rows = [rv.TargetRow(t, None, True) for t in "ABC"]
    gates = {t: _gate("pass") for t in "ABC"}
    out = rv.actions(
        rv.effective_targets(cur, rv.Target(None, rv.Rules(), rows), gates, {}), {}, 100.0, 5.0
    )
    assert 100.0 - float(cur["current_pct"].sum()) < 0  # the noise is really there
    for col in ("current_pct", "effective_pct", "gap_pp", "from_pct", "to_pct"):
        v = out.loc["CASH", col]
        assert v == 0.0 and np.copysign(1.0, v) == 1.0, col
    from digest import frame_md

    assert "-0.00" not in frame_md(out.loc[["CASH"], ["current_pct", "to_pct"]], digits=2)


# ---- challengers / replacement options (Task 5) ----


def _g(verdict, metric=None, vs=0.1):
    return {
        "business": {
            "metric": metric,
            "via": None,
            "cov": 0.9,
            "fund_cov": 0.8,
            "lookthru_quality": "ok",
            "metric_lo": 0.1,
            "breadth": 0.5,
            "trailing": 0.1,
        },
        "trend": {"close_vs_sma200": vs},
        "verdict": verdict,
        "reasons": [],
    }


CH_FACTS = pd.DataFrame(
    {
        "group": {
            "SKYY": "software",
            "IGV": "software",
            "CIBR": "software",
            "XSW": "software",
            "PHO": "water",
            "URA": "energy_transition",
            "URAA": "energy_transition",
            "UUP": "macro",
            "AIS": "ai_automation",
        },
        "letf_leverage": {"URAA": 2.0},
    }
).rename_axis("ticker")
CH_GATES = {
    "SKYY": _g("pass", 0.246),
    "IGV": _g("pass", 0.211),
    "CIBR": _g("pass", 0.19),
    "PHO": _g("pass", 0.084),
    "URA": _g("fail", -0.05),
    "UUP": _g("unknown"),
    "AIS": _g("pass", 0.3),
}
_T = list(CH_FACTS.index)
CH_CORR = pd.DataFrame(0.3, index=_T, columns=_T)
CH_CORR.loc["IGV", "CIBR"] = CH_CORR.loc["CIBR", "IGV"] = 0.95
CH_CORR.loc["SKYY", "IGV"] = CH_CORR.loc["IGV", "SKYY"] = 0.91


def _ranked():
    return rv.challengers(CH_FACTS, CH_GATES, {"SKYY", "AIS"}, CH_CORR, None)


def test_challengers_exclude_held_targeted_unknown_and_failing():
    out = _ranked()
    assert list(out.index) == ["IGV", "CIBR", "PHO"]
    assert out.loc["IGV", "same_bet_as"] == "CIBR"  # SKYY excluded
    assert out.loc["PHO", "same_bet_as"] == ""
    assert out.loc["IGV", "group"] == "software" and out.loc["IGV", "metric"] == 0.211
    assert out["corr_to_rule_mix"].isna().all()


def test_challengers_no_corr_ties_and_mix_corr():
    gates = {"B": _g("pass", 0.1), "A": _g("pass", 0.1)}
    facts = pd.DataFrame({"group": ["x", "x"], "letf_leverage": [np.nan, 3.0]}, index=["B", "A"])
    out = rv.challengers(facts, gates, set(), None, pd.Series({"A": 0.7}))
    assert list(out.index) == ["A", "B"]
    assert (out["same_bet_as"] == "").all()
    assert out.loc["A", "corr_to_rule_mix"] == 0.7 and np.isnan(out.loc["B", "corr_to_rule_mix"])
    assert out.loc["A", "leverage"] == 3.0


def test_replacement_options_same_group_then_overall():
    ranked = _ranked()
    assert rv.replacement_options("XSW", CH_FACTS, ranked) == ["IGV", "CIBR"]
    assert rv.replacement_options("URAA", CH_FACTS, ranked) == ["IGV", "CIBR", "PHO"]
    assert rv.replacement_options("IGV", CH_FACTS, ranked) == ["CIBR"]
    assert rv.replacement_options("XSW", CH_FACTS, ranked, n=1) == ["IGV"]


def test_replacement_options_nan_group_falls_to_overall():
    facts = CH_FACTS.copy()
    facts["group"] = facts["group"].astype(object)
    facts.loc["XSW", "group"] = np.nan
    ranked = _ranked()
    ranked.loc["CIBR", "group"] = np.nan
    assert rv.replacement_options("XSW", facts, ranked) == ["IGV", "CIBR", "PHO"]


_RETS = pd.DataFrame(
    {"A": [0.01, -0.02, 0.03, 0.01], "B": [0.02, -0.04, 0.06, 0.02], "C": [0.01, 0.0, -0.01, 0.0]}
)


def test_corr_to_mix_empty_part_is_nan():
    assert rv.corr_to_mix(_RETS, {"CASH": 1.0}).isna().all()
    assert rv.corr_to_mix(_RETS, {}).isna().all()


def test_corr_to_mix_values():
    out = rv.corr_to_mix(_RETS, {"A": 30.0, "CASH": 70.0})
    assert out["A"] == pytest.approx(1.0) and out["B"] == pytest.approx(1.0)
    assert list(out.index) == ["A", "B", "C"]
    # weights rescaled: A+B mix correlates fully with A as well
    assert rv.corr_to_mix(_RETS, {"A": 1, "B": 1})["A"] == pytest.approx(1.0)


def test_corr_to_mix_ignores_unknown_tickers_and_constant_mix():
    assert rv.corr_to_mix(_RETS, {"ZZZ": 50.0}).isna().all()
    flat = _RETS.assign(F=0.0)
    out = rv.corr_to_mix(flat, {"F": 1.0})  # constant series: no warning, NaN
    assert out.isna().all()


def test_holdings_age_warning_comes_first():
    w = rv.staleness_warnings(
        "2026-11-06", "2026-11-08", "2026-10-02", rv.Rules(), ["XYZ"], False, []
    )
    assert "holdings.yaml" in w[0] and "2026-10-02" in w[0]
    assert any("XYZ" in x for x in w) and any("cash_usd" in x for x in w)
    assert (
        rv.staleness_warnings("2026-11-06", "2026-11-08", "2026-11-05", rv.Rules(), [], True, [])
        == []
    )


def test_pack_age_and_missing_pack():
    r = rv.Rules()
    old = rv.staleness_warnings("2026-12-01", "2026-11-08", "2026-12-01", r, [], True, [])
    assert any("pack" in x for x in old)
    none = rv.staleness_warnings("2026-12-01", None, "2026-12-01", r, [], True, [])
    assert any("pack" in x for x in none)


def test_cash_shortfall_and_condition_error_warnings():
    r = rv.Rules()
    w = rv.staleness_warnings(
        "2026-11-06",
        "2026-11-06",
        "2026-11-06",
        r,
        [],
        True,
        ["IBB wait_for"],
        cash_shortfall_pp=7.5,
    )
    assert any("7.5" in x and "100" in x for x in w)
    assert any("IBB wait_for" in x for x in w)
    quiet = rv.staleness_warnings(
        "2026-11-06", "2026-11-06", "2026-11-06", r, [], True, [], cash_shortfall_pp=0.0
    )
    assert quiet == []


def _warn(**kw):
    return rv.staleness_warnings(
        "2026-11-06", "2026-11-06", "2026-11-06", rv.Rules(), [], True, [], **kw
    )


def test_old_price_date_warns_in_business_days():
    # Fri 2026-11-06 -> Wed 11-11 is 3 business days (Fri, Mon, Tue): not over max 3
    assert _warn(today="2026-11-11") == []
    w = _warn(today="2026-11-12")  # 4 business days
    assert len(w) == 1 and "2026-11-06" in w[0] and "4" in w[0] and "2026-11-12" in w[0]
    assert _warn(today="2026-11-09") == []  # weekend in between, 1 business day


def test_stale_ticker_bar_warns():
    w = _warn(bar_dates={"IBB": "2026-11-05", "SKYY": "2026-11-06", "NEW": None})
    assert len(w) == 2
    assert "IBB" in w[0] and "2026-11-05" in w[0]
    assert "NEW" in w[1]


def test_dropped_bar_warning_names_both_dates():
    w = _warn(dropped_bar="2026-11-09")
    assert w == ["dropped today's unfinished bar (2026-11-09); using the 2026-11-06 close"]


def test_pack_without_fundamentals_warns():
    w = _warn(pack_has_fundamentals=False)
    assert len(w) == 1 and "fundamentals" in w[0] and "unknown" in w[0]
    assert rv.staleness_warnings(
        "2026-11-06", None, "2026-11-06", rv.Rules(), [], True, [], pack_has_fundamentals=False
    ) == ["ไม่มี evidence pack: ยังไม่มีข้อมูลพื้นฐาน gate ธุรกิจจะเป็น unknown (make brief)"]


def test_dust_warning_per_ticker():
    assert _warn(dust={"SKYY": 1.4}) == [
        "SKYY: dust position $1.40 < dust_usd 5.00 — treated as not held (entry rules apply)"
    ]


def test_warning_order_holdings_first_then_prices():
    w = rv.staleness_warnings(
        "2026-11-06",
        None,
        "2026-10-02",
        rv.Rules(),
        ["XYZ"],
        False,
        ["IBB exit_if: fewer_than_200_bars"],
        cash_shortfall_pp=1.0,
        today="2026-11-20",
        dropped_bar="2026-11-20",
        bar_dates={"IBB": "2026-11-05"},
        dust={"SKYY": 1.4},
    )
    keys = ["holdings.yaml as_of", "dropped", "วันทำการ", "IBB: ", "evidence pack", "XYZ"]
    keys += ["ไม่มี cash_usd", "freeze", "dust", "IBB exit_if"]
    assert [next(i for i, x in enumerate(w) if k in x) for k in keys] == list(range(len(keys)))


def test_drop_unfinished_bar():
    idx = pd.bdate_range(end="2026-11-09", periods=3)  # Thu, Fri, Mon
    closes = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=idx)
    intraday = datetime(2026, 11, 9, 11, 0, tzinfo=NY)
    out, dropped = rv.drop_unfinished_bar(closes, intraday)
    assert dropped == "2026-11-09" and list(out.index) == list(idx[:2])
    # the same instant seen from Bangkok (23:00) is still before the New York close
    bkk = datetime(2026, 11, 9, 23, 0, tzinfo=ZoneInfo("Asia/Bangkok"))
    assert rv.drop_unfinished_bar(closes, bkk)[1] == "2026-11-09"
    for now in (
        datetime(2026, 11, 9, 16, 0, tzinfo=NY),  # session closed
        datetime(2026, 11, 10, 9, 0, tzinfo=NY),  # a later day: the bar is complete
    ):
        same, none = rv.drop_unfinished_bar(closes, now)
        assert none is None and same.equals(closes)
    assert rv.drop_unfinished_bar(closes.iloc[:0], intraday)[1] is None


def test_condition_error_labels_name_role_and_error():
    conds = {
        ("IBB", "wait_for"): _c(False),
        ("IBB", "exit_if"): {**_c(None), "error": "fewer_than_200_bars"},
        ("SKYY", "exit_if"): {**_c(None), "error": None},
    }
    assert rv.condition_error_labels(conds) == [
        "IBB exit_if: fewer_than_200_bars",
        "SKYY exit_if: not evaluated",
    ]


def _sample_actions():
    cols = [
        "target_pct",
        "effective_pct",
        "current_pct",
        "gap_pp",
        "action",
        "reasons",
        "primary_reason",
        "from_pct",
        "to_pct",
        "trade_usd",
        "trade_shares",
    ]
    rows = {
        "URAA": [
            np.nan,
            0.0,
            20.0,
            -20.0,
            "SELL",
            ["not_in_target", "gate_fail_trend"],
            "not_in_target",
            20.0,
            0.0,
            -200.0,
            -4.0,
        ],
        "AIS": [10.0, 12.0, 12.0, 0.0, "FROZEN", ["frozen"], "frozen", 12.0, 12.0, 0.0, 0.0],
        "IBB": [35.0, 0.0, 0.0, 0.0, "WAIT", ["waiting"], "waiting", 0.0, 0.0, 0.0, 0.0],
        "CASH": [np.nan, 88.0, 68.0, 20.0, None, [], "", 68.0, 88.0, 0.0, 0.0],
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).rename_axis("ticker")


@pytest.fixture
def sample_inputs():
    gates = pd.DataFrame(
        {"verdict": ["FAIL", "PASS"], "close_vs_sma200": [-0.1, 0.05]},
        index=pd.Index(["URAA", "AIS"], name="ticker"),
    )
    chall = pd.DataFrame(
        {"group": ["a", "b", "c"], "metric": [0.1, 0.2, 0.3]},
        index=pd.Index(["IGV", "CIBR", "PHO"], name="ticker"),
    )
    return dict(
        price_date="2026-11-06",
        pack_date="2026-11-08",
        holdings_as_of="2026-10-02",
        warnings=["holdings.yaml as_of 2026-10-02 เก่า"],
        held_gates=gates,
        challengers=chall,
        n_passing=12,
        actions=_sample_actions(),
        options={"URAA": ["IGV", "CIBR", "PHO"]},
        risk_summary=None,
        risk_per_mix=None,
    )


def test_review_md_layout(sample_inputs):
    md = rv.review_md(**sample_inputs)
    heads = [ln for ln in md.splitlines() if ln.startswith("#")]
    assert heads[:7] == [
        "# Port review",
        "## 1. ตัวที่ถือ: ผ่าน gate ไหม",
        "## 2. ตัวท้าชิง",
        "## 3. Drift จากเป้า",
        "## 4. การปรับตามกฎของคุณ",
        "## 5. Risk: พอร์ตตอนนี้ vs พอร์ตตามกฎ",
        "## 6. ข้อจำกัด",
    ]
    assert "ผลของกฎในไฟล์ของคุณ ไม่ใช่คำแนะนำ" in md
    assert md.index("- **") < md.index("## 1.")
    assert "options, not chosen: IGV, CIBR, PHO" in md
    assert "12 funds pass the gate; top 3 shown." in md


def test_review_md_wait_shows_condition_and_distance(sample_inputs):
    conds = {
        ("IBB", "wait_for"): {
            "met": False,
            "distance": 0.008,
            "level": 212.0,
            "error": None,
            "when": "close_below",
        }
    }
    md = rv.review_md(**sample_inputs, conds=conds)
    assert "waiting: close_below 212.00 (now +0.8%)" in md
    plain = rv.review_md(**sample_inputs)
    assert "close_below" not in plain and "(now" not in plain


def test_review_md_wait_shows_condition_error(sample_inputs):
    conds = {
        ("IBB", "wait_for"): {
            "met": None,
            "distance": None,
            "level": 212.0,
            "error": "no_price_data",
            "when": "close_below",
        }
    }
    md = rv.review_md(**sample_inputs, conds=conds)
    assert "waiting: close_below 212.00 (not evaluated: no_price_data)" in md


def test_review_md_in_stop_zone_shows_exit_condition(sample_inputs):
    sample_inputs["actions"].at["IBB", "reasons"] = ["in_stop_zone"]
    sample_inputs["actions"].at["IBB", "primary_reason"] = "in_stop_zone"
    conds = {
        ("IBB", "exit_if"): {
            "met": True,
            "distance": -0.02,
            "level": 196.04,
            "error": None,
            "when": "close_below",
        }
    }
    md = rv.review_md(**sample_inputs, conds=conds)
    assert "in_stop_zone: close_below 196.04 (now -2.0%)" in md


def test_review_md_sell_without_options_and_risk_sections(sample_inputs):
    sample_inputs["options"] = {}
    sample_inputs["risk_summary"] = pd.DataFrame(
        {"vol": [0.2]}, index=pd.Index(["now"], name="mix")
    )
    sample_inputs["risk_per_mix"] = {
        "now": pd.DataFrame({"w": [1.0]}, index=pd.Index(["A"], name="t"))
    }
    md = rv.review_md(**sample_inputs)
    assert "options, not chosen: none passing" in md and "### now" in md


def _thai(text):
    return any("฀" <= ch <= "๿" for ch in text)


def test_review_md_each_section_has_a_thai_explanation(sample_inputs):
    lines = rv.review_md(**sample_inputs).splitlines()
    heads = [i for i, ln in enumerate(lines) if ln.startswith("## ")]
    assert len(heads) == 6
    expl = {}
    for i in heads:
        nxt = next(ln for ln in lines[i + 1 :] if ln.strip())
        assert _thai(nxt) and not nxt.startswith(("|", "#", "-")), lines[i]
        expl[lines[i][3]] = nxt
    assert "0.099 = 9.9%" in expl["1"] and "0.099 = 9.9%" in expl["2"]
    assert "เป้าตอนนี้: ส่วนที่ยังรอสัญญาณนับเป็นเงินสด" in expl["3"]
    assert "จุดเปอร์เซ็นต์" in expl["3"] and "จุดเปอร์เซ็นต์" in expl["4"]
    assert "ไม่ใช่คำแนะนำ" in expl["4"] and "CASH" in expl["4"]


def test_review_md_wait_keeps_secondary_reasons(sample_inputs):
    sample_inputs["actions"].at["IBB", "reasons"] = ["waiting", "gate_fail_trend", "dust"]
    conds = {
        ("IBB", "wait_for"): {
            "met": False,
            "distance": 0.125,
            "level": 185.76,
            "error": None,
            "when": "close_above_sma200",
        }
    }
    md = rv.review_md(**sample_inputs, conds=conds)
    assert "| waiting: close_above_sma200 185.76 (now +12.5%); gate_fail_trend, dust |" in md
    plain = rv.review_md(**sample_inputs)
    assert "| waiting; gate_fail_trend, dust |" in plain


def test_review_md_marks_sell_shares_as_all(sample_inputs):
    md = rv.review_md(**sample_inputs)
    row = next(ln for ln in md.splitlines() if ln.startswith("| URAA | SELL"))
    assert row.endswith("| -4.0 (all) |")


def _cli_files(tmp_path, held_ticker="AAA"):
    t = tmp_path / "t.yaml"
    t.write_text("targets:\n- {ticker: AAA, weight: 60}\n")
    h = tmp_path / "h.yaml"
    h.write_text(
        'as_of: "2026-10-02"\ncash_usd: 50\nholdings:\n'
        f"- {{ticker: {held_ticker}, shares: 2, avg_cost_usd: 10}}\n"
    )
    return t, h


FAKE_IDX = pd.bdate_range("2025-01-01", periods=300)  # last bar 2026-02-24 (Tue)
FAKE_LAST = f"{FAKE_IDX[-1]:%Y-%m-%d}"


def _fake_closes(tickers, period):
    return pd.DataFrame({t: np.linspace(10, 20, len(FAKE_IDX)) for t in tickers}, index=FAKE_IDX)


def _clock(monkeypatch, *args):
    monkeypatch.setattr(rv, "_now", lambda: datetime(*args, tzinfo=NY))


def _pack(root, date="2026-11-08", fundamentals=True):
    d = root / date
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text("{}")
    pd.DataFrame(
        {
            "ticker": ["HELD", "CHAL"],
            "group": ["g", "g"],
            "letf_leverage": [np.nan, np.nan],
            "letf_underlying": [None, None],
        }
    ).to_csv(d / "facts.csv", index=False)
    if fundamentals:
        pd.DataFrame(
            {
                "etf": ["HELD", "CHAL"],
                "est_rev_growth_1y_lookthru": [0.2, 0.2],
                "est_rev_growth_1y_lookthru_cov": [0.9, 0.9],
                "weight_covered": [0.9, 0.9],
            }
        ).to_csv(d / "fundamentals.csv", index=False)
    pd.DataFrame({"ticker": ["HELD", "CHAL"], "HELD": [1.0, 0.1], "CHAL": [0.1, 1.0]}).to_csv(
        d / "correlation_1y.csv", index=False
    )


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    import etf_universe
    import runs

    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setattr(runs, "RUNS_DIR", root)
    monkeypatch.setattr(etf_universe, "universe_tickers", lambda: ["HELD", "CHAL", "AAA"])
    monkeypatch.setattr(rv, "_download_closes", _fake_closes)
    last = FAKE_IDX[-1]
    _clock(monkeypatch, last.year, last.month, last.day, 20, 0)  # after that day's close
    return tmp_path, root


def _run(tmp_path, t, h, *extra):
    stem = tmp_path / "out" / "review"
    rc = rv.main(["--target", str(t), "--holdings", str(h), "--stem", str(stem), *extra])
    return rc, stem.with_suffix(".md")


def test_main_writes_review_md_and_sidecar(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    text = md.read_text()
    assert "## 4. การปรับตามกฎของคุณ" in text and f"ราคา (yfinance) ณ: {FAKE_LAST}" in text
    assert "dropped today" not in text and "วันทำการ (เกิน" not in text  # fresh, complete bar
    assert (tmp_path / "out" / "review.md.meta.json").exists()


def test_main_unpriced_held_ticker_returns_1_and_writes_nothing(cli_env, monkeypatch):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path, held_ticker="ZZZ")
    monkeypatch.setattr(
        rv, "_download_closes", lambda tk, p: _fake_closes([x for x in tk if x != "ZZZ"], p)
    )
    rc, md = _run(tmp_path, t, h)
    assert rc == 1 and not md.exists()


def test_main_bad_shares_returns_1_with_clean_message(cli_env, capsys):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    h.write_text(h.read_text().replace("shares: 2", "shares: abc"))
    rc, md = _run(tmp_path, t, h)
    assert rc == 1 and not md.exists()
    assert "shares must be a finite number >= 0 for: ['AAA']" in capsys.readouterr().err


def test_main_drops_todays_unfinished_bar(cli_env, monkeypatch):
    tmp_path, root = cli_env
    last, prev = FAKE_IDX[-1], f"{FAKE_IDX[-2]:%Y-%m-%d}"
    _clock(monkeypatch, last.year, last.month, last.day, 11, 30)  # session still open
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0 and f"ราคา (yfinance) ณ: {prev}" in text
    assert f"dropped today's unfinished bar ({FAKE_LAST}); using the {prev} close" in text


def test_main_warns_on_old_prices_and_stale_ticker(cli_env, monkeypatch):
    tmp_path, root = cli_env
    _clock(monkeypatch, 2026, 3, 10, 12, 0)  # 10 business days after the last bar

    def stale_aaa(tickers, period):
        df = _fake_closes(tickers, period)
        df.loc[df.index[-1], "AAA"] = np.nan  # AAA's own last bar is a day older
        return df

    monkeypatch.setattr(rv, "_download_closes", stale_aaa)
    t, h = _cli_files(tmp_path)
    t.write_text("targets:\n- {ticker: AAA, weight: 60}\n- {ticker: BBB, weight: 10}\n")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    assert f"ราคาล่าสุด {FAKE_LAST} เก่า 10 วันทำการ" in text
    assert f"AAA: ราคาล่าสุดของตัวนี้ {FAKE_IDX[-2]:%Y-%m-%d}" in text
    assert "BBB: ราคาล่าสุด" not in text


def test_main_dust_position_warns_and_waits(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    h.write_text(h.read_text().replace("shares: 2", "shares: 0.01"))  # $0.20 at 20.0
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    assert "AAA: dust position $0.20 < dust_usd 5.00 — treated as not held" in text
    assert "| AAA | WAIT | gate_unknown; dust |" in text


def test_main_condition_error_warning_names_role_and_error(cli_env, monkeypatch):
    tmp_path, root = cli_env
    monkeypatch.setattr(rv, "_download_closes", lambda tk, p: _fake_closes(tk, p).tail(50))
    t, h = _cli_files(tmp_path)
    t.write_text("targets:\n- {ticker: AAA, weight: 60, exit_if: {when: close_below_sma200}}\n")
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and "ประเมินเงื่อนไขไม่ได้: AAA exit_if: fewer_than_200_bars" in md.read_text()


def test_main_pack_without_fundamentals_warns(cli_env):
    tmp_path, root = cli_env
    _pack(root, fundamentals=False)
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and "evidence pack 2026-11-08 ไม่มี fundamentals" in md.read_text()


def test_main_sell_path_lists_options(cli_env):
    tmp_path, root = cli_env
    _pack(root)
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    t.write_text("targets: []\n")
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    text = md.read_text()
    assert "SELL" in text and "options, not chosen: CHAL" in text


def test_main_mix_only_ticker_is_downloaded(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h, "--mix", "MIXONLY=50,CASH=50")
    assert rc == 0
    assert "### MIXONLY=50,CASH=50" in md.read_text()


def test_main_mix_ticker_without_prices_returns_1(cli_env, monkeypatch):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    monkeypatch.setattr(
        rv, "_download_closes", lambda tk, p: _fake_closes([x for x in tk if x != "NOPE"], p)
    )
    rc, md = _run(tmp_path, t, h, "--mix", "NOPE=50,CASH=50")
    assert rc == 1 and not md.exists()


def test_main_bad_mix_returns_1_before_download(cli_env, monkeypatch):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    calls = []
    monkeypatch.setattr(rv, "_download_closes", lambda tk, p: calls.append(tk))
    rc, md = _run(tmp_path, t, h, "--mix", "garbage")
    assert rc == 1 and not calls and not md.exists()


def test_main_no_pack_warns(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    assert "ไม่มี evidence pack" in md.read_text()


def test_main_all_cash_account(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    h.write_text('as_of: "2026-10-02"\ncash_usd: 500\nholdings: []\n')
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and "## 4. การปรับตามกฎของคุณ" in md.read_text()


# ---- golden: the spec section 8 worked example on the committed 2026-11-08 pack ----------

# (bar position, close) anchors over 500 sessions to 2026-11-06, shaped after the pack's
# 11-06 facts: URAA ~57% below its SMA200 with a death cross 114 sessions back, IBB at
# 213.63 above its SMA200, SKYY 146.45 (< 155.76) above its SMA200, SMH below its SMA200.
_GOLD_SHAPES = {
    "URAA": [(0, 20), (335, 49), (499, 13.24)],
    "IBB": [(0, 150), (499, 213.63)],
    "SKYY": [(0, 80), (470, 160), (499, 146.45)],
    "SMH": [(0, 300), (470, 600), (499, 463.96)],
    "TTXU": [(0, 20), (499, 27.197)],
    "AIS": [(0, 40), (499, 50.34)],
}
_GOLD_OTHER = [(0, 35), (499, 50)]  # every other pack ticker: a steady rise (trend pass)

GOLD_HOLDINGS = """\
as_of: "2026-10-02"
holdings:
- {ticker: URAA, shares: 113.2021985, avg_cost_usd: 24.2928, cost_usd: 2750.00}
- {ticker: TTXU, shares: 4.0, avg_cost_usd: 37.50, cost_usd: 150.00}
- {ticker: AIS, shares: 1.9722662, avg_cost_usd: 75.72, cost_usd: 149.34}
"""


def _gold_closes(tickers, period):
    return pd.DataFrame({t: _path(_GOLD_SHAPES.get(t, _GOLD_OTHER), 500) for t in tickers})


def _section(md, n):
    lines = md.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"## {n}."))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return lines[start:end]


def _table(lines):
    rows = [ln for ln in lines if ln.startswith("| ")]
    head = [c.strip() for c in rows[0].strip("|").split("|")]
    out = {}
    for ln in rows[1:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        out[cells[0]] = dict(zip(head[1:], cells[1:], strict=True))
    return out


@pytest.fixture
def golden_md(tmp_path, monkeypatch):
    import etf_universe
    import runs

    root = tmp_path / "runs"
    root.mkdir()
    (root / "2026-11-08").symlink_to(PACK_1108, target_is_directory=True)  # read-only use
    monkeypatch.setattr(runs, "RUNS_DIR", root)
    pack_tickers = list(pd.read_csv(PACK_1108 / "facts.csv", usecols=["ticker"])["ticker"])
    monkeypatch.setattr(etf_universe, "universe_tickers", lambda: pack_tickers)
    monkeypatch.setattr(rv, "_download_closes", _gold_closes)
    _clock(monkeypatch, 2026, 11, 7, 10, 0)  # Saturday morning: 11-06 is the last close
    t, h = tmp_path / "t.yaml", tmp_path / "h.yaml"
    t.write_text(SPEC_TARGET)
    h.write_text(GOLD_HOLDINGS)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    return md.read_text()


def test_golden_spec_worked_example(golden_md):
    md = golden_md
    assert "- ราคา (yfinance) ณ: 2026-11-06" in md and "- evidence pack: 2026-11-08" in md
    s1 = _table(_section(md, 1))
    assert s1["URAA"]["via"] == "URA" and s1["URAA"]["verdict"] == "fail"
    assert float(s1["URAA"]["close_vs_sma200"]) == pytest.approx(-0.57, abs=0.005)
    assert s1["URAA"]["cross_dir"] == "down" and s1["URAA"]["cross_days"] == "114"

    s4 = _table(_section(md, 4))
    assert list(s4) == ["URAA", "TTXU", "AIS", "IBB", "SKYY", "SMH", "CASH"]
    uraa = s4["URAA"]
    assert uraa["action"] == "SELL"
    assert {"not_in_target", "gate_fail_trend"} <= set(uraa["reasons"].split(", "))
    assert uraa["trade_shares"] == "-113.2021985 (all)" and uraa["to_pct"] == "0.00"
    opts = [ln for ln in md.splitlines() if ln.startswith("URAA: options, not chosen: ")]
    assert len(opts) == 1 and "none passing" not in opts[0]
    assert s4["TTXU"]["action"] == "FROZEN" and s4["AIS"]["action"] == "FROZEN"
    assert s4["IBB"]["action"] == "WAIT"
    assert s4["IBB"]["reasons"] == "waiting: close_below 212.00 (now +0.8%)"
    assert s4["SKYY"]["action"] == "WAIT"
    assert s4["SKYY"]["reasons"].startswith("waiting: close_above 155.76 (now -6.0%)")
    assert s4["SMH"]["action"] == "WAIT"
    assert s4["SMH"]["reasons"].startswith("waiting: close_above_sma200 ")
    assert s4["SMH"]["reasons"].endswith("; gate_fail_trend")
    assert s4["CASH"]["action"] == "" and s4["CASH"]["from_pct"] == "0.00"  # no cash_usd
    s3 = _table(_section(md, 3))
    cells = [v for tbl in (s3, s4) for row in tbl.values() for v in row.values()]
    assert not any(v in ("-0.0", "-0.00") for v in cells)


# ---- look-through quality tiers and worst-case bound (Task 2) ----


def _one(fc, metric=0.1, **kw):
    # fund_cov = weight_covered x cov; cov fixed at 1.0 so weight_covered is fund_cov
    return _fund(
        F={
            "est_rev_growth_1y_lookthru": metric,
            "est_rev_growth_1y_lookthru_cov": 1.0,
            "weight_covered": fc,
            **kw,
        }
    )


@pytest.mark.parametrize(
    "fc,tier",
    [
        (0.60, "ok"),
        (0.5999, "weak"),
        (0.35, "weak"),
        (0.3499, "unreliable"),
        (float("nan"), "unknown"),
    ],
)
def test_lookthru_quality_tiers(fc, tier):
    assert rv.business_gate("F", _one(fc), None, R)["lookthru_quality"] == tier


def _cons(etf, growths):
    return pd.DataFrame(
        {"etf": etf, "symbol": [f"S{i}" for i in range(len(growths))], "est_rev_growth_1y": growths}
    )


def test_metric_lo_blends_worst_case_for_the_unseen_part():
    b = rv.business_gate("F", _one(0.34), None, R, _cons("F", [0.3, -0.2, 0.1]))
    assert b["metric_lo"] == pytest.approx(0.34 * 0.1 + 0.66 * -0.2)


def test_metric_lo_floors_worst_at_zero_when_all_positive():
    b = rv.business_gate("F", _one(0.34), None, R, _cons("F", [0.3, 0.05]))
    assert b["metric_lo"] == pytest.approx(0.34 * 0.1)


def test_metric_lo_missing_inputs_are_none():
    assert rv.business_gate("F", _one(0.34), None, R)["metric_lo"] is None
    other = _cons("Z", [-0.1])
    assert rv.business_gate("F", _one(0.34), None, R, other)["metric_lo"] is None
    nan_cons = _cons("F", [np.nan])
    assert rv.business_gate("F", _one(0.34), None, R, nan_cons)["metric_lo"] is None
    nan_fc = rv.business_gate("F", _one(float("nan")), None, R, _cons("F", [-0.1]))
    assert nan_fc["metric_lo"] is None


def test_metric_lo_via_underlying_uses_underlying_constituents():
    f = _fund(
        URAA={
            "est_rev_growth_1y_lookthru": np.nan,
            "est_rev_growth_1y_lookthru_cov": 0.0,
            "weight_covered": 0.2,
        },
        URA={
            "est_rev_growth_1y_lookthru": 0.1,
            "est_rev_growth_1y_lookthru_cov": 1.0,
            "weight_covered": 0.5,
        },
    )
    x = pd.DataFrame(
        {"letf_underlying": ["URA", np.nan]}, index=pd.Index(["URAA", "URA"], name="ticker")
    )
    cons = pd.concat([_cons("URAA", [-0.9]), _cons("URA", [-0.4, 0.2])])
    b = rv.business_gate("URAA", f, x, R, cons)
    assert b["via"] == "URA"
    assert b["metric_lo"] == pytest.approx(0.5 * 0.1 + 0.5 * -0.4)


def test_rules_quality_defaults_and_removed_min_fund_cov(tmp_path):
    r = rv.Rules()
    assert (r.fund_cov_ok, r.fund_cov_weak, r.on_low_coverage) == (0.60, 0.35, "warn")
    for body, msg in [
        ("rules: {min_fund_cov: 0.5}\n", "min_fund_cov"),
        ("rules: {fund_cov_ok: 0.3, fund_cov_weak: 0.5}\n", "fund_cov_weak"),
        ("rules: {on_low_coverage: block}\n", "on_low_coverage"),
    ]:
        p = tmp_path / "t.yaml"
        p.write_text(body + "targets: []\n")
        with pytest.raises(ValueError, match=msg):
            rv.load_target(p)


UP = pd.Series(np.linspace(10, 20, 300), index=pd.bdate_range("2025-01-01", periods=300))


def test_unknown_mode_turns_unreliable_pass_into_unknown_and_target_waits():
    f = _one(0.2)
    warn = rv.gate("F", UP, f, None, R)
    assert warn["verdict"] == "pass" and warn["business"]["status"] == "pass"
    rules = rv.Rules(on_low_coverage="unknown")
    g = rv.gate("F", UP, f, None, rules)
    assert g["business"]["status"] == "unknown" and g["verdict"] == "unknown"
    assert "coverage" in g["business"]["flip"]
    row = rv.TargetRow("F", 50.0, False, {**_WAIT, "ticker": "F"})
    eff = rv.effective_targets(
        _cur_frame(), rv.Target(None, rules, [row]), {"F": g}, {("F", "wait_for"): _c(False)}
    )
    assert "gate_unknown" in eff.loc["F", "reasons"] and eff.loc["F", "effective_pct"] == 0


def test_unknown_mode_leaves_weak_and_ok_alone():
    rules = rv.Rules(on_low_coverage="unknown")
    assert rv.business_gate("F", _one(0.5), None, rules)["status"] == "pass"


def test_gate_table_and_challengers_carry_quality_columns():
    g = rv.gate("F", UP, _one(0.2), None, R, _cons("F", [-0.2]))
    t = rv.gate_table({"F": g}, ["F"])
    assert t.loc["F", "lookthru_quality"] == "unreliable"
    assert t.loc["F", "metric_lo"] == pytest.approx(0.2 * 0.1 + 0.8 * -0.2)
    assert "low_fund_cov" not in rv.GATE_COLS and "low_fund_cov" not in rv.CHALLENGER_COLS
    assert {"lookthru_quality", "metric_lo"} <= set(rv.CHALLENGER_COLS)


def test_low_coverage_warning_lines():
    w = rv.staleness_warnings(
        "2026-11-06",
        "2026-11-06",
        "2026-11-05",
        R,
        [],
        True,
        [],
        low_coverage=["SKYY: look-through sees 34% of the fund (unreliable); worst case -5.0%"],
    )
    assert any(x.startswith("SKYY: look-through sees 34%") for x in w)


# ---- pack fallback (Task 2) ----


def _bad_pack(root, date):
    d = root / date
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text("{}")
    pd.DataFrame({"ticker": ["HELD", "CHAL"], "group": ["g", "g"]}).to_csv(
        d / "facts.csv", index=False
    )
    pd.DataFrame(
        {
            "etf": ["HELD", "CHAL"],
            "error": ["no_holdings", "no_holdings"],
            "est_rev_growth_1y_lookthru": [np.nan, np.nan],
        }
    ).to_csv(d / "fundamentals.csv", index=False)
    pd.DataFrame(columns=["etf", "symbol"]).to_csv(d / "constituents.csv", index=False)


def test_main_falls_back_to_newest_pack_with_usable_fundamentals(cli_env):
    tmp_path, root = cli_env
    _pack(root, "2026-11-08")
    _bad_pack(root, "2026-11-09")
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    assert "- evidence pack: 2026-11-09" in text  # facts come from the latest pack
    assert (
        "latest pack 2026-11-09 has no usable fundamentals; business facts from 2026-11-08" in text
    )
    assert "ไม่มี fundamentals" not in text
    assert _table(_section(text, 1))["HELD"]["verdict"] == "pass"


def test_main_no_usable_fundamentals_anywhere_warns_as_before(cli_env):
    tmp_path, root = cli_env
    _bad_pack(root, "2026-11-09")
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and "ไม่มี fundamentals" in md.read_text()


def test_usable_fundamentals_predicate():
    ok = pd.DataFrame({"est_rev_growth_1y_lookthru": [0.1], "error": [None]}, index=["A"])
    bad = pd.DataFrame({"est_rev_growth_1y_lookthru": [np.nan], "error": ["no_holdings"]})
    no_err_col = pd.DataFrame({"est_rev_growth_1y_lookthru": [0.1]})
    assert rv.fundamentals_usable(ok) and rv.fundamentals_usable(no_err_col)
    assert not rv.fundamentals_usable(bad) and not rv.fundamentals_usable(None)
    assert not rv.fundamentals_usable(pd.DataFrame())


def test_fallback_warning_text():
    w = rv.staleness_warnings(
        "2026-11-06",
        "2026-11-09",
        "2026-11-05",
        R,
        [],
        True,
        [],
        fundamentals_from=("2026-11-09", "2026-11-08"),
    )
    assert any(
        x.startswith(
            "latest pack 2026-11-09 has no usable fundamentals; business facts from 2026-11-08"
        )
        for x in w
    )
    assert not any("older than max_pack_age_days" in x for x in w)


def test_fallback_warning_flags_an_old_fundamentals_pack():
    w = rv.staleness_warnings(
        "2026-11-06",
        "2026-11-05",
        "2026-11-05",
        R,
        [],
        True,
        [],
        fundamentals_from=("2026-11-05", "2026-10-01"),
    )
    (line,) = [x for x in w if x.startswith("latest pack 2026-11-05")]
    assert "business facts from 2026-10-01 (36 days vs prices 2026-11-06)" in line
    assert line.endswith(f"— older than max_pack_age_days {R.max_pack_age_days}")


def test_review_md_section6_names_the_fundamentals_pack(sample_inputs):
    same = "\n".join(_section(rv.review_md(**sample_inputs), 6))
    assert "ข้อมูลพื้นฐานมาจาก pack 2026-11-08;" in same
    md = rv.review_md(**sample_inputs, fundamentals_date="2026-11-01")
    sec6 = "\n".join(_section(md, 6))
    assert "ข้อมูลพื้นฐานมาจาก pack 2026-11-01" in sec6 and "2026-11-08" in sec6
    print([ln for ln in sec6.splitlines() if "pack coverage" in ln][0])


def test_main_fallback_section6_and_old_pack_age_flag(cli_env):
    tmp_path, root = cli_env  # prices end FAKE_LAST = 2026-02-24
    _pack(root, "2026-01-02")
    _bad_pack(root, "2026-02-20")
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    sec6 = "\n".join(_section(text, 6))
    assert "ข้อมูลพื้นฐานมาจาก pack 2026-01-02" in sec6 and "2026-02-20" in sec6
    line = next(ln for ln in text.splitlines() if "has no usable fundamentals" in ln)
    assert "business facts from 2026-01-02 (53 days vs prices 2026-02-24)" in line
    assert "older than max_pack_age_days 14" in line


def test_main_fallback_section6_names_fundamentals_pack(cli_env):
    tmp_path, root = cli_env
    _pack(root, "2026-11-08")
    _bad_pack(root, "2026-11-09")
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    sec6 = "\n".join(_section(md.read_text(), 6))
    assert rc == 0 and "ข้อมูลพื้นฐานมาจาก pack 2026-11-08" in sec6


def test_metric_lo_none_when_constituent_columns_missing():
    f = _one(0.34)
    for cons in (
        pd.DataFrame({"etf": ["F"], "symbol": ["S"]}),
        pd.DataFrame({"symbol": ["S"], "est_rev_growth_1y": [-0.2]}),
    ):
        b = rv.business_gate("F", f, None, R, cons)
        assert b["metric_lo"] is None and b["lookthru_quality"] == "unreliable"


def _failing_loader(monkeypatch, bad: dict):
    """runs.load_run raises bad[date] for those dates, else the real loader."""
    import runs

    real = runs.load_run

    def load(d, runs_dir=None):
        if d in bad:
            raise bad[d]
        return real(d, runs_dir)

    monkeypatch.setattr(runs, "load_run", load)


def test_main_skips_unreadable_middle_pack_and_uses_oldest_fundamentals(cli_env, monkeypatch):
    tmp_path, root = cli_env
    _pack(root, "2026-11-01")
    _pack(root, "2026-11-05")  # would be usable if it loaded
    _bad_pack(root, "2026-11-09")
    _failing_loader(monkeypatch, {"2026-11-05": pd.errors.ParserError("bad csv")})
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    assert "skipped unreadable pack 2026-11-05 (ParserError)" in text
    assert "business facts from 2026-11-01" in text and "business facts from 2026-11-05" not in text


def test_main_unreadable_latest_pack_uses_next_pack_for_facts_and_warns(cli_env, monkeypatch):
    tmp_path, root = cli_env
    _pack(root, "2026-11-01")
    _pack(root, "2026-11-08")
    _failing_loader(monkeypatch, {"2026-11-08": KeyError("ticker")})
    t, h = _cli_files(tmp_path, held_ticker="HELD")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    assert "- evidence pack: 2026-11-01" in text
    assert "skipped unreadable pack 2026-11-08 (KeyError)" in text
    assert _table(_section(text, 1))["HELD"]["verdict"] == "pass"


def test_main_every_pack_unreadable_behaves_as_no_pack(cli_env, monkeypatch):
    tmp_path, root = cli_env
    _pack(root, "2026-11-08")
    _failing_loader(monkeypatch, {"2026-11-08": ValueError("x")})
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0 and "- evidence pack: ไม่มี" in text and "skipped unreadable pack" in text


# ---- concentration: clusters, effective number of bets, theme cap ----


def _corr(pairs, names):
    m = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for (a, b), v in pairs.items():
        m.loc[a, b] = m.loc[b, a] = v
    m.index.name = "ticker"
    return m


def test_clusters_chain_is_one_cluster_and_missing_is_isolated():
    corr = _corr({("A", "B"): 0.85, ("B", "C"): 0.82, ("A", "C"): 0.5}, ["A", "B", "C", "D"])
    out = rv.clusters(["A", "B", "C", "D", "Z"], corr, 0.8)
    assert out["A"] == out["B"] == out["C"] == 0
    assert out["D"] == 1 and out["Z"] == 2
    assert rv.clusters(["X", "Y"], None, 0.8) == {"X": 0, "Y": 1}


def test_concentration_enb():
    one = rv.concentration({"A": 50, "B": 50}, {"A": 0, "B": 0})
    two = rv.concentration({"A": 50, "B": 50}, {"A": 0, "B": 1})
    assert one["enb"] == pytest.approx(1.0) and one["max_cluster_pct"] == 100.0
    assert two["enb"] == pytest.approx(2.0) and two["members"] == {0: ["A"], 1: ["B"]}
    cash = rv.concentration({"A": 30, "B": 30, "CASH": 40}, {"A": 0, "B": 1})
    assert cash["enb"] == pytest.approx(2.0) and cash["cluster_pct"] == {0: 30.0, 1: 30.0}
    assert np.isnan(rv.concentration({"CASH": 100}, {})["enb"])


def _cap_acts():
    cols = [
        "held", "shares", "value_usd", "current_pct", "target_pct", "effective_pct",
        "reasons", "primary_reason", "gap_pp", "action", "from_pct", "to_pct",
        "trade_usd", "trade_shares",
    ]  # fmt: skip
    rows = {
        "A": [False, 0, 0, 0.0, 35.0, 35.0, ["target"], "target", 35.0, "ADD", 0.0, 35.0, 350.0, 3.5],
        "B": [False, 0, 0, 0.0, 30.0, 30.0, ["target"], "target", 30.0, "ADD", 0.0, 30.0, 300.0, 3.0],
        "C": [False, 0, 0, 0.0, 20.0, 20.0, ["target"], "target", 20.0, "ADD", 0.0, 20.0, 200.0, 2.0],
        "CASH": [False, np.nan, np.nan, 100.0, np.nan, 15.0, [], None, -85.0, None, 100.0, 15.0, 0.0, 0.0],
    }  # fmt: skip
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).rename_axis("ticker")


def test_cluster_cap_waits_second_add_and_recomputes_cash():
    acts = _cap_acts()
    out = rv.apply_cluster_cap(acts, {"A": 0, "B": 0, "C": 1}, rv.Rules(), 1000.0, {})
    assert out.loc["A", "action"] == "ADD" and out.loc["C", "action"] == "ADD"
    b = out.loc["B"]
    assert b["action"] == "WAIT" and b["effective_pct"] == 0.0 and b["to_pct"] == 0.0
    assert b["trade_usd"] == 0.0 and b["trade_shares"] == 0.0 and b["gap_pp"] == 0.0
    assert b["primary_reason"] == "cluster_cap" and b["reasons"][0] == "cluster_cap"
    assert out.loc["CASH", "effective_pct"] == pytest.approx(45.0)
    assert out.loc["CASH", "to_pct"] == pytest.approx(45.0)
    assert acts.loc["B", "action"] == "ADD"  # input untouched


def test_cluster_cap_warn_mode_unchanged():
    acts = _cap_acts()
    out = rv.apply_cluster_cap(
        acts, {"A": 0, "B": 0, "C": 1}, rv.Rules(on_cluster_cap="warn"), 1000.0, {}
    )
    pd.testing.assert_frame_equal(out, acts)


def test_cluster_rules_validated():
    for bad in (
        {"cluster_rho": 1.5},
        {"max_cluster_pct": 120},
        {"min_bets": 0.5},
        {"on_cluster_cap": "x"},
    ):
        with pytest.raises(ValueError):
            rv._rules(bad)
    assert rv._rules({}).on_cluster_cap == "wait"


def test_held_cluster_over_cap_is_not_trimmed_and_noted():
    acts = _cap_acts().iloc[:0]
    acts = pd.DataFrame(
        {
            "held": [True, True],
            "shares": [6.0, 1.0],
            "value_usd": [600.0, 100.0],
            "current_pct": [60.0, 10.0],
            "target_pct": [60.0, 10.0],
            "effective_pct": [60.0, 10.0],
            "reasons": [["target"], ["target"]],
            "primary_reason": ["target", "target"],
            "gap_pp": [0.0, 0.0],
            "action": ["HOLD", "HOLD"],
            "from_pct": [60.0, 10.0],
            "to_pct": [60.0, 10.0],
            "trade_usd": [0.0, 0.0],
            "trade_shares": [0.0, 0.0],
        },
        index=pd.Index(["A", "B"], name="ticker"),
    )
    cof = {"A": 0, "B": 0}
    out = rv.apply_cluster_cap(acts, cof, rv.Rules(), 1000.0, {})
    assert list(out["action"]) == ["HOLD", "HOLD"]
    conc = rv.concentration({"A": 60.0, "B": 10.0}, cof)
    notes = rv.concentration_notes(rv.Rules(), conc, acts, out, cof)
    assert any("A, B" in n and "70.0%" in n and "ถืออยู่แล้ว ไม่ได้สั่งขาย" in n for n in notes)
    assert any("ENB" in n and "1.00 of 70.0% invested" in n for n in notes)
    waited = rv.apply_cluster_cap(_cap_acts(), {"A": 0, "B": 0, "C": 1}, rv.Rules(), 1000.0, {})
    cof2 = {"A": 0, "B": 0, "C": 1}
    notes2 = rv.concentration_notes(
        rv.Rules(), rv.concentration({"A": 35, "C": 20}, cof2), _cap_acts(), waited, cof2
    )
    assert any(n.startswith("B:") and "A, B" in n and "50%" in n for n in notes2)
    warns = rv.staleness_warnings(
        "2026-11-06",
        "2026-11-06",
        "2026-11-06",
        rv.Rules(),
        [],
        True,
        [],
        concentration_notes=notes2,
    )
    assert warns[-len(notes2) :] == notes2


def test_review_md_section5_concentration(sample_inputs):
    cof = {"IBB": 0, "SKYY": 0, "SMH": 1}
    conc = {
        "current": rv.concentration({"IBB": 20.0}, cof),
        "rule-implied": rv.concentration({"IBB": 35.0, "SKYY": 30.0, "SMH": 20.0}, cof),
    }
    md = rv.review_md(**sample_inputs, concentration_per_mix=conc)
    heads = [ln for ln in md.splitlines() if ln.startswith("## ")]
    assert heads == [
        "## 1. ตัวที่ถือ: ผ่าน gate ไหม",
        "## 2. ตัวท้าชิง",
        "## 3. Drift จากเป้า",
        "## 4. การปรับตามกฎของคุณ",
        "## 5. Risk: พอร์ตตอนนี้ vs พอร์ตตามกฎ",
        "## 6. ข้อจำกัด",
    ]
    sec = "\n".join(_section(md, 5))
    assert sec.index("### การกระจุกตัว") < sec.index("ไม่ได้คำนวณ risk")
    assert "IBB, SKYY" in sec and "- ENB: 1.56" in sec and "- max cluster: 65.0%" in sec
    assert "- ENB: 1.56 of 85.0% invested" in sec and "- ENB: 1.00 of 20.0% invested" in sec
    print(sec)


def _acts(**rows):  # ticker -> (held, current_pct, effective_pct, action, to_pct)
    recs = {}
    for t, (held, cur, eff, act, to) in rows.items():
        recs[t] = {
            "held": held,
            "shares": 1.0 if held else 0.0,
            "value_usd": cur * 10,
            "current_pct": cur,
            "target_pct": eff,
            "effective_pct": eff,
            "reasons": ["frozen"] if act == "FROZEN" else [],
            "primary_reason": "frozen" if act == "FROZEN" else None,
            "gap_pp": eff - cur,
            "action": act,
            "from_pct": cur,
            "to_pct": to,
            "trade_usd": (to - cur) * 10,
            "trade_shares": 0.0,
        }
    tick = list(recs)
    cash = rv._cash_row(
        sum(r["current_pct"] for r in recs.values()),
        sum(r["effective_pct"] for r in recs.values()),
        sum(r["to_pct"] for r in recs.values()),
    )
    recs["CASH"] = {k: v for k, v in cash.items() if k != "ticker"}
    df = pd.DataFrame.from_dict(recs, orient="index").rename_axis("ticker")
    assert list(df.index) == [*tick, "CASH"]
    return df


def test_cluster_cap_counts_frozen_holdings_in_the_cluster():
    # the owner's path: TTXU and AIS frozen inside SMH's cluster, SMH a first entry at 30
    acts = _acts(
        TTXU=(True, 6.37, 6.37, "FROZEN", 6.37),
        AIS=(True, 5.82, 5.82, "FROZEN", 5.82),
        SMH=(False, 0.0, 30.0, "ADD", 30.0),
    )
    cof = {"TTXU": 0, "AIS": 0, "SMH": 0}
    fits = rv.apply_cluster_cap(acts, cof, rv.Rules(max_cluster_pct=50), 1000.0, {})
    assert fits.loc["SMH", "action"] == "ADD"  # 6.37 + 5.82 + 30 = 42.19 <= 50
    over = rv.apply_cluster_cap(acts, cof, rv.Rules(max_cluster_pct=40), 1000.0, {})
    assert (
        over.loc["SMH", "action"] == "WAIT" and over.loc["SMH", "primary_reason"] == "cluster_cap"
    )
    assert list(over.loc[["TTXU", "AIS"], "action"]) == ["FROZEN", "FROZEN"]
    assert over.loc["CASH", "to_pct"] == pytest.approx(100 - 6.37 - 5.82)


def test_cluster_cap_counts_hold_at_its_post_trade_weight():
    # HOLD inside the band stays at 39 (to_pct), not at its 35 target
    acts = _acts(A=(True, 39.0, 35.0, "HOLD", 39.0), B=(False, 0.0, 15.0, "ADD", 15.0))
    out = rv.apply_cluster_cap(acts, {"A": 0, "B": 0}, rv.Rules(max_cluster_pct=50), 1000.0, {})
    assert out.loc["B", "action"] == "WAIT" and out.loc["B", "primary_reason"] == "cluster_cap"
    # a TRIM counts at its post-trade weight too (60 -> 40): 40 + 10 fits
    trim = _acts(A=(True, 60.0, 40.0, "TRIM", 40.0), B=(False, 0.0, 10.0, "ADD", 10.0))
    out2 = rv.apply_cluster_cap(trim, {"A": 0, "B": 0}, rv.Rules(max_cluster_pct=50), 1000.0, {})
    assert out2.loc["B", "action"] == "ADD"


def test_over_cap_note_says_whether_adds_are_in_the_excess():
    warn = rv.Rules(on_cluster_cap="warn")
    cof = {"A": 0, "B": 0}
    held = _acts(A=(True, 60.0, 60.0, "HOLD", 60.0))
    (n1,) = [
        n
        for n in rv.concentration_notes(warn, rv.concentration({"A": 60.0}, cof), held, held, cof)
        if "เกินเพดาน" in n
    ]
    assert "ถืออยู่แล้ว ไม่ได้สั่งขาย" in n1
    mixed = _acts(A=(True, 40.0, 40.0, "HOLD", 40.0), B=(False, 0.0, 20.0, "ADD", 20.0))
    conc = rv.concentration({"A": 40.0, "B": 20.0}, cof)
    (n2,) = [n for n in rv.concentration_notes(warn, conc, mixed, mixed, cof) if "เกินเพดาน" in n]
    assert "ถืออยู่แล้ว" not in n2 and "ADD B" in n2 and "on_cluster_cap: warn" in n2
    # wait mode: the cap passed B on post-trade weights (A stays at 31), the targets read 54
    wait = rv.Rules()
    below = _acts(A=(True, 31.0, 35.0, "HOLD", 31.0), B=(False, 0.0, 19.0, "ADD", 19.0))
    capped = rv.apply_cluster_cap(below, cof, wait, 1000.0, {})
    assert capped.loc["B", "action"] == "ADD"
    conc3 = rv.concentration({"A": 35.0, "B": 19.0}, cof)
    (n3,) = [n for n in rv.concentration_notes(wait, conc3, below, capped, cof) if "เกินเพดาน" in n]
    assert "ADD B" in n3 and "หลังเทรด" in n3 and "on_cluster_cap: warn" not in n3
    print(n1)
    print(n2)
    print(n3)


def test_main_mix_ticker_does_not_bridge_clusters_for_the_cap(cli_env):
    tmp_path, root = cli_env
    names = ["AAA", "BBB", "MMM"]
    d = root / "2026-11-08"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text("{}")
    pd.DataFrame(
        {"ticker": names, "group": "g", "letf_leverage": np.nan, "letf_underlying": None}
    ).to_csv(d / "facts.csv", index=False)
    pd.DataFrame(
        {
            "etf": names,
            "est_rev_growth_1y_lookthru": 0.2,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 0.9,
        }
    ).to_csv(d / "fundamentals.csv", index=False)
    m = np.array([[1, 0.2, 0.85], [0.2, 1, 0.85], [0.85, 0.85, 1]])  # MMM links AAA and BBB
    pd.DataFrame(m, index=pd.Index(names, name="ticker"), columns=names).to_csv(
        d / "correlation_1y.csv"
    )
    t = tmp_path / "t.yaml"
    t.write_text(
        "rules:\n  max_pack_age_days: 100000\n"
        "targets:\n- {ticker: AAA, weight: 35}\n- {ticker: BBB, weight: 30}\n"
    )
    h = tmp_path / "h.yaml"
    h.write_text('as_of: "2026-02-24"\ncash_usd: 1000\nholdings: []\n')
    rc, md = _run(tmp_path, t, h, "--mix", "MMM=50,CASH=50")
    assert rc == 0
    text = md.read_text()
    sec4 = "\n".join(_section(text, 4))
    assert "| AAA | ADD" in sec4 and "| BBB | ADD" in sec4 and "cluster_cap" not in text
    sec5 = "\n".join(_section(text, 5))
    rule_part = sec5.split("**rule-implied**")[1].split("**MMM=50,CASH=50**")[0]
    assert "| 0 | AAA | 35.0 |" in rule_part and "| 1 | BBB | 30.0 |" in rule_part  # two clusters
    assert "- max cluster: 35.0%" in rule_part
    mix_part = sec5.split("**MMM=50,CASH=50**")[1]
    assert "| MMM | 50.0 |" in mix_part.split("###")[0]


def _cap_cli(tmp_path, root, rule_lines=""):
    names = ["AAA", "BBB", "CCC"]
    d = root / "2026-11-08"
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text("{}")
    pd.DataFrame(
        {"ticker": names, "group": "g", "letf_leverage": np.nan, "letf_underlying": None}
    ).to_csv(d / "facts.csv", index=False)
    pd.DataFrame(
        {
            "etf": names,
            "est_rev_growth_1y_lookthru": 0.2,
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 0.9,
        }
    ).to_csv(d / "fundamentals.csv", index=False)
    m = np.array([[1, 0.85, 0.2], [0.85, 1, 0.2], [0.2, 0.2, 1]])
    pd.DataFrame(m, index=pd.Index(names, name="ticker"), columns=names).to_csv(
        d / "correlation_1y.csv"
    )
    t = tmp_path / "t.yaml"
    t.write_text(
        f"rules:\n  max_pack_age_days: 100000\n{rule_lines}"
        "targets:\n- {ticker: AAA, weight: 35}\n- {ticker: BBB, weight: 30}\n"
        "- {ticker: CCC, weight: 20}\n"
    )
    h = tmp_path / "h.yaml"
    h.write_text('as_of: "2026-02-24"\ncash_usd: 1000\nholdings: []\n')
    return t, h


def test_main_theme_cap_end_to_end(cli_env):
    tmp_path, root = cli_env
    t, h = _cap_cli(tmp_path, root)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    text = md.read_text()
    sec4 = "\n".join(_section(text, 4))
    assert "| AAA | ADD" in sec4 and "| CCC | ADD" in sec4
    assert "| BBB | WAIT | cluster_cap" in sec4
    drift = next(ln for ln in "\n".join(_section(text, 3)).splitlines() if ln.startswith("| CASH"))
    assert float(drift.split("|")[3]) == pytest.approx(45.0)  # 100 - (35 + 20)
    sec5 = "\n".join(_section(text, 5))
    assert "### การกระจุกตัว" in sec5
    rule_part = sec5.split("**rule-implied**")[1]
    assert "| AAA | 35.0 |" in rule_part and "| CCC | 20.0 |" in rule_part
    assert "BBB" not in rule_part  # waits: weight 0, not in the implied mix
    assert any(ln.startswith("- **BBB:") and "50%" in ln for ln in text.splitlines())


def test_main_theme_cap_warn_mode_keeps_add_and_notes(cli_env):
    tmp_path, root = cli_env
    t, h = _cap_cli(tmp_path, root, "  on_cluster_cap: warn\n")
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    text = md.read_text()
    sec4 = "\n".join(_section(text, 4))
    assert "| BBB | ADD" in sec4 and "cluster_cap" not in sec4
    note = next(ln for ln in text.splitlines() if "AAA, BBB" in ln and "เกินเพดาน" in ln)
    assert "65.0%" in note and "50%" in note
    assert "รวม ADD AAA, BBB; on_cluster_cap: warn" in note and "ถืออยู่แล้ว" not in note
    sec5 = "\n".join(_section(text, 5))
    assert "| 0 | AAA, BBB | 65.0 |" in sec5.split("**rule-implied**")[1]
