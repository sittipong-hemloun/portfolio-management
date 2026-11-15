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
    return _md_inputs()


def _md_inputs():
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
    # this pack has no prior.csv and no profitable / breadth columns: CHAL passes both
    # gates but cannot pass the owner's replace_* rules, and the report says which
    assert "SELL" in text and "HELD: ไม่มีตัวท้าชิงที่ผ่านกฎ replace ของคุณ" in text
    chal = next(ln for ln in _section(text, 2) if ln.startswith("| CHAL |") and "False" in ln)
    assert "prior_unknown" in chal and "profitable_unknown" in chal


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
    # the 11-08 pack predates prior.csv, so no challenger can meet replace_prior_min
    opts = [ln for ln in md.splitlines() if ln.startswith("URAA: ")]
    assert opts == ["URAA: ไม่มีตัวท้าชิงที่ผ่านกฎ replace ของคุณ (ดูเหตุผลในข้อ 2)"]
    assert "prior_unknown" in "\n".join(_section(md, 2))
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
    # the concentration block only: the loss-at-exit block after it lists waiting targets too
    rule_part = sec5.split("**rule-implied**")[1].split("### ถ้าราคาปิดหลุด exit_if")[0]
    assert "| AAA | 35.0 |" in rule_part and "| CCC | 20.0 |" in rule_part
    assert "BBB" not in rule_part  # waits: weight 0, not in the implied mix
    exit_part = sec5.split("### ถ้าราคาปิดหลุด exit_if")[1]
    assert "| BBB | 0.000 | 30.000 |" in exit_part  # waiting: no weight now, its target shown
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


# ------------------------------------------------------------------ loss at exit
def _stop_actions():
    cols = ["target_pct", "to_pct", "action"]
    rows = {
        "IBB": [35.0, 35.0, "HOLD"],  # held at target, has a stop
        "SKYY": [35.0, 0.0, "WAIT"],  # not entered yet, has a stop
        "SMH": [30.0, 30.0, "HOLD"],  # exit on the SMA200
        "AIS": [np.nan, 12.0, "FROZEN"],  # held, no exit rule
        "CASH": [np.nan, 23.0, None],
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=cols).rename_axis("ticker")


def _exit(level, when="close_below"):
    return {"met": False, "distance": None, "level": level, "error": None, "when": when}


_STOP_CONDS = {
    ("IBB", "exit_if"): _exit(196.04),
    ("IBB", "wait_for"): _exit(212.0),  # an entry condition is not a floor
    ("SKYY", "exit_if"): _exit(135.23),
    ("SMH", "exit_if"): _exit(500.0, "close_below_sma200"),
}
_STOP_PRICES = {"IBB": 210.0, "SKYY": 146.45, "SMH": 550.0, "AIS": 70.0}


def test_stop_risk_is_weight_times_the_distance_to_the_exit_level():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES)
    assert list(t.index) == ["IBB", "SKYY", "SMH", "AIS"]  # no CASH row
    assert t.loc["IBB", "dist_to_exit"] == pytest.approx(196.04 / 210 - 1)
    assert t.loc["IBB", "loss_at_exit_pp"] == pytest.approx(35 * (196.04 / 210 - 1))
    assert t.loc["SMH", "exit_level"] == 500.0  # the SMA200 level the condition resolved to
    assert t.loc["SMH", "loss_at_exit_pp"] == pytest.approx(30 * (500 / 550 - 1))


def test_a_sleeve_not_entered_yet_risks_nothing_now_but_shows_its_full_size():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES)
    assert t.loc["SKYY", "loss_at_exit_pp"] == 0.0
    assert not np.signbit(t.loc["SKYY", "loss_at_exit_pp"])  # never printed as "-0.000"
    assert t.loc["SKYY", "loss_at_target_pp"] == pytest.approx(35 * (135.23 / 146.45 - 1))


def test_a_position_without_an_exit_rule_is_named_not_given_a_loss():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES)
    assert t.loc["AIS", "note"] == "no_exit_rule"
    assert pd.isna(t.loc["AIS", "exit_level"]) and pd.isna(t.loc["AIS", "loss_at_exit_pp"])


def test_an_exit_level_already_reached_adds_no_further_loss():
    prices = {**_STOP_PRICES, "IBB": 190.0}  # closed below the 196.04 stop
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, prices)
    assert t.loc["IBB", "loss_at_exit_pp"] == 0.0 and t.loc["IBB", "note"] == "exit_level_reached"


@pytest.mark.parametrize("when", ["close_above", "breadth_below"])
def test_an_exit_that_is_not_a_price_floor_is_not_treated_as_one(when):
    conds = {**_STOP_CONDS, ("IBB", "exit_if"): _exit(196.04, when)}
    t = rv.stop_risk(_stop_actions(), conds, _STOP_PRICES)
    assert t.loc["IBB", "note"] == "exit_not_a_price_floor" and pd.isna(t.loc["IBB", "exit_level"])


def test_stop_risk_shows_the_pack_trailing_level_beside_the_owner_exit():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES, trail={"IBB": 201.5})
    assert t.loc["IBB", "trail_ref"] == 201.5 and pd.isna(t.loc["SKYY", "trail_ref"])


def test_stop_risk_totals_split_bounded_and_unbounded_weight():
    tot = rv.stop_risk_totals(rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES))
    now = 35 * (196.04 / 210 - 1) + 30 * (500 / 550 - 1)
    assert tot["loss_at_exit_pp"] == pytest.approx(now)
    assert tot["loss_at_target_pp"] == pytest.approx(now + 35 * (135.23 / 146.45 - 1))
    assert tot["bounded_pct"] == pytest.approx(65.0)
    assert tot["unbounded_pct"] == pytest.approx(12.0) and tot["unbounded"] == ["AIS"]
    assert tot["targets_without_exit"] == []


def test_a_target_without_an_exit_rule_is_named_even_before_it_is_entered():
    act = _stop_actions()
    act.loc["SMH", "to_pct"] = 0.0  # targeted at 30%, still waiting
    conds = {k: v for k, v in _STOP_CONDS.items() if k[0] != "SMH"}
    table = rv.stop_risk(act, conds, _STOP_PRICES)
    tot = rv.stop_risk_totals(table)
    assert tot["targets_without_exit"] == ["SMH (30.0%)"] and tot["unbounded"] == ["AIS"]
    md = rv.review_md(**_md_inputs(), stop_risk=table)
    assert "เป้าที่ยังไม่มี exit_if: SMH (30.0%)" in md


def test_stop_risk_of_an_all_cash_account_is_empty():
    act = _stop_actions().loc[["CASH"]]
    t = rv.stop_risk(act, {}, {})
    assert t.empty and rv.stop_risk_totals(t)["loss_at_exit_pp"] == 0.0


def test_review_md_shows_the_loss_at_exit_block_with_totals(sample_inputs):
    table = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES)
    md = rv.review_md(**sample_inputs, stop_risk=table)
    assert "### ถ้าราคาปิดหลุด exit_if" in md
    assert md.index("### ถ้าราคาปิดหลุด exit_if") > md.index("## 5.")
    assert "ไม่มี exit_if: 12.0% ของบัญชี (AIS)" in md
    assert "-5.05" in md  # 35 x -6.65% + 30 x -9.09% = -5.05 points of the account
    assert "### ถ้าราคาปิดหลุด exit_if" not in rv.review_md(**sample_inputs)


def test_main_reports_loss_at_exit_for_the_owner_rules(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    t.write_text(
        "targets:\n- {ticker: AAA, weight: 60, exit_if: {when: close_below, level: 18.0}}\n"
    )
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0 and "### ถ้าราคาปิดหลุด exit_if" in text
    row = next(ln for ln in _section(text, 5) if ln.startswith("| AAA |") and "18.000" in ln)
    assert "-0.100" in row  # last close 20 -> 18


# ------------------------------------------------------------------ trailing exit
def _flat_bars(tickers, period=None):
    close = _fake_closes(tickers, period)
    return close + 0.5, close - 0.5


def test_target_accepts_a_trailing_exit_without_a_level(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("targets:\n- {ticker: AAA, weight: 60, exit_if: {when: close_below_chandelier}}\n")
    row = rv.load_target(f).rows[0]
    assert row.exit_if == {
        "ticker": "AAA", "when": "close_below_chandelier", "level": None, "note": "exit_if"
    }  # fmt: skip


def test_trailing_exit_resolves_to_a_level_and_bounds_the_loss():
    closes = _fake_closes(["AAA"], None)
    highs, lows = _flat_bars(["AAA"])
    row = rv.TargetRow("AAA", 60.0, False, None, {
        "ticker": "AAA", "when": "close_below_chandelier", "level": None, "note": "exit_if"
    })  # fmt: skip
    target = rv.Target(None, rv.Rules(), [row])
    conds = rv.evaluate_conditions(target, closes, None, None, highs=highs, lows=lows)
    e = conds[("AAA", "exit_if")]
    assert e["met"] is False and e["level"] == pytest.approx(17.5)  # 20.5 high - 3 x ATR 1.0
    act = pd.DataFrame(
        {"target_pct": [60.0], "to_pct": [60.0]}, index=pd.Index(["AAA"], name="ticker")
    )
    risk = rv.stop_risk(act, conds, {"AAA": 20.0})
    assert risk.loc["AAA", "loss_at_exit_pp"] == pytest.approx(60 * (17.5 / 20 - 1))


def test_main_fetches_high_low_only_for_a_trailing_exit(cli_env, monkeypatch):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    calls = []

    def fake_high_low(tickers, period):
        calls.append(list(tickers))
        return _flat_bars(tickers)

    monkeypatch.setattr(rv, "_download_high_low", fake_high_low)
    rc, md = _run(tmp_path, t, h)  # no trailing exit in the target file
    assert rc == 0 and calls == []

    t.write_text("targets:\n- {ticker: AAA, weight: 60, exit_if: {when: close_below_chandelier}}\n")
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0 and calls == [["AAA"]]
    row = next(ln for ln in _section(text, 5) if ln.startswith("| AAA |") and "17.500" in ln)
    assert "-0.125" in row


# ------------------------------------------------------------------ replacement rule
def _cands(**rows):  # ticker -> (metric, lookthru_quality, breadth, profitable), best metric first
    ranked = pd.DataFrame(
        [{"metric": m, "lookthru_quality": q, "breadth": b} for m, q, b, _ in rows.values()],
        index=pd.Index(list(rows), name="ticker"),
    )
    gates = {t: {"business": {"profitable": p}} for t, (_, _, _, p) in rows.items()}
    return ranked, gates


_GOOD = (0.20, "ok", 0.8, 0.9)


def test_a_challenger_meeting_every_replacement_rule_qualifies_in_metric_order():
    ranked, gates = _cands(AAA=_GOOD, BBB=(0.10, "weak", 0.6, 0.6))
    corr = _corr({("AAA", "BBB"): 0.2}, ["AAA", "BBB"])
    out = rv.replacements(ranked, gates, rv.Rules(), {"AAA": "top", "BBB": "middle"}, corr, [])
    assert list(out.index) == ["AAA", "BBB"] and out["qualifies"].all()
    assert (out["why_not"] == "").all() and out.loc["BBB", "prior"] == "middle"
    assert rv.qualified(out) == ["AAA", "BBB"]


@pytest.mark.parametrize(
    "row,prior,reason",
    [
        (_GOOD, "bottom", "prior_bottom"),
        (_GOOD, None, "prior_unknown"),
        ((0.2, "unreliable", 0.8, 0.9), "top", "lookthru_unreliable"),
        ((0.2, None, 0.8, 0.9), "top", "lookthru_unknown"),
        ((0.2, "ok", 0.8, 0.1), "top", "profitable_low"),
        ((0.2, "ok", 0.8, None), "top", "profitable_unknown"),
        ((0.2, "ok", 0.2, 0.9), "top", "breadth_low"),
        ((0.2, "ok", None, 0.9), "top", "breadth_unknown"),
    ],
)
def test_each_replacement_rule_excludes_and_says_why(row, prior, reason):
    ranked, gates = _cands(AAA=row)
    priors = {} if prior is None else {"AAA": prior}
    out = rv.replacements(ranked, gates, rv.Rules(), priors, None, [])
    assert not out.loc["AAA", "qualifies"] and out.loc["AAA", "why_not"] == reason
    assert rv.qualified(out) == []


def test_every_failed_rule_is_listed():
    ranked, gates = _cands(AAA=(0.2, "unreliable", 0.1, 0.1))
    out = rv.replacements(ranked, gates, rv.Rules(), {"AAA": "bottom"}, None, [])
    assert (
        out.loc["AAA", "why_not"]
        == "prior_bottom, lookthru_unreliable, profitable_low, breadth_low"
    )


def test_a_replacement_must_be_a_different_theme_from_what_stays_in_the_mix():
    ranked, gates = _cands(AAA=_GOOD, BBB=_GOOD)
    corr = _corr({("AAA", "KEPT"): 0.85, ("BBB", "KEPT"): 0.30}, ["AAA", "BBB", "KEPT"])
    priors = {"AAA": "top", "BBB": "top"}
    out = rv.replacements(ranked, gates, rv.Rules(), priors, corr, ["KEPT"])
    assert out.loc["AAA", "why_not"] == "same_theme_as_KEPT" and rv.qualified(out) == ["BBB"]


def test_two_replacements_of_one_theme_count_once_and_a_rejected_fund_blocks_nobody():
    ranked, gates = _cands(BAD=(0.3, "unreliable", 0.8, 0.9), AAA=_GOOD, BBB=_GOOD, CCC=_GOOD)
    names = ["BAD", "AAA", "BBB", "CCC"]
    corr = _corr({("BAD", "AAA"): 0.95, ("AAA", "BBB"): 0.9, ("AAA", "CCC"): 0.1}, names)
    priors = dict.fromkeys(names, "top")
    out = rv.replacements(ranked, gates, rv.Rules(), priors, corr, [])
    assert out.loc["AAA", "qualifies"]  # BAD did not qualify, so it does not hold the theme
    assert out.loc["BBB", "why_not"] == "same_theme_as_AAA"
    assert rv.qualified(out) == ["AAA", "CCC"]


def test_replacement_rules_can_be_switched_off_one_by_one():
    ranked, gates = _cands(AAA=(0.2, "unreliable", None, None))
    corr = _corr({("AAA", "KEPT"): 0.9}, ["AAA", "KEPT"])
    loose = rv.Rules(
        replace_prior_min="any",
        replace_lookthru_min="any",
        replace_min_profitable=0.0,
        replace_min_breadth=0.0,
        replace_other_cluster=False,
    )
    out = rv.replacements(ranked, gates, loose, {}, corr, ["KEPT"])
    assert out.loc["AAA", "qualifies"]


def test_prior_min_top_excludes_the_middle_third():
    ranked, gates = _cands(AAA=_GOOD)
    out = rv.replacements(
        ranked, gates, rv.Rules(replace_prior_min="top"), {"AAA": "middle"}, None, []
    )
    assert out.loc["AAA", "why_not"] == "prior_middle"


def test_no_challengers_gives_an_empty_table_with_its_columns():
    ranked, gates = _cands()
    out = rv.replacements(ranked, gates, rv.Rules(), {}, None, [])
    assert out.empty and list(out.columns) == rv.REPLACEMENT_COLS


@pytest.mark.parametrize(
    "bad",
    [
        "replace_prior_min: best",
        "replace_lookthru_min: fine",
        "replace_min_profitable: 1.5",
        "replace_min_breadth: -0.1",
        "replace_other_cluster: maybe",
    ],
)
def test_replacement_rules_are_validated(tmp_path, bad):
    f = tmp_path / "t.yaml"
    f.write_text(f"rules:\n  {bad}\ntargets: []\n")
    with pytest.raises(ValueError):
        rv.load_target(f)


def test_review_md_names_the_rule_qualified_replacements(sample_inputs):
    ranked, gates = _cands(PHO=_GOOD, IGV=(0.3, "ok", 0.8, 0.9))
    corr = _corr({("IGV", "SKYY"): 0.91}, ["PHO", "IGV", "SKYY"])
    table = rv.replacements(ranked, gates, rv.Rules(), {"PHO": "top", "IGV": "top"}, corr, ["SKYY"])
    md = rv.review_md(**sample_inputs, replacements=table)
    assert "### ตัวแทนตามกฎ replace ของคุณ" in md and "same_theme_as_SKYY" in md
    assert "URAA: ตัวแทนตามกฎของคุณ: PHO" in md
    assert "options, not chosen" not in md  # the rule's list replaces the unfiltered one


def test_review_md_says_so_when_no_challenger_meets_the_rule(sample_inputs):
    ranked, gates = _cands(IGV=(0.3, "unreliable", 0.8, 0.9))
    table = rv.replacements(ranked, gates, rv.Rules(), {"IGV": "top"}, None, [])
    md = rv.review_md(**sample_inputs, replacements=table)
    assert "URAA: ไม่มีตัวท้าชิงที่ผ่านกฎ replace ของคุณ" in md


# ------------------------------------------------------------------ frozen preview
def test_frozen_preview_follows_the_gate_policy_as_if_it_were_a_target():
    rules = rv.Rules()  # on_gate_fail: cash, on_unknown: keep
    assert rv.frozen_preview(_gate("pass"), rules) == "HOLD"
    assert rv.frozen_preview(_gate("fail", ["gate_fail_trend"]), rules) == "SELL: gate_fail_trend"
    assert rv.frozen_preview(_gate("unknown"), rules) == "HOLD: gate_unknown"
    assert rv.frozen_preview(None, rules) == "HOLD: gate_unknown"


def test_frozen_preview_respects_keep_and_cash_overrides():
    fail = _gate("fail", ["gate_fail_business", "gate_fail_trend"])
    keep = rv.Rules(on_gate_fail="keep")
    assert rv.frozen_preview(fail, keep) == "HOLD: gate_fail_business, gate_fail_trend (keep)"
    assert rv.frozen_preview(_gate("unknown"), rv.Rules(on_unknown="cash")) == "SELL: gate_unknown"
    row = rv.TargetRow("X", None, True, on_gate_fail="keep")  # the row's own policy wins
    assert rv.frozen_preview(fail, rv.Rules(), row).startswith("HOLD")


def test_frozen_preview_sells_when_its_exit_is_met():
    assert rv.frozen_preview(_gate("pass"), rv.Rules(), exit_met=True) == "SELL: stop_hit"


# ------------------------------------------------------------------ changes since last review
def test_action_changes_lists_only_what_moved():
    prev = {"AAA": "WAIT", "BBB": "HOLD", "CCC": "HOLD", "OLD": "SELL"}
    now = {"AAA": "ADD", "BBB": "HOLD", "CCC": "SELL", "NEW": "WAIT"}
    assert rv.action_changes(prev, now) == [
        "AAA: WAIT → ADD",
        "CCC: HOLD → SELL",
        "NEW: (ใหม่) → WAIT",
        "OLD: SELL → (ไม่อยู่ในตารางแล้ว)",
    ]
    assert rv.action_changes(prev, prev) == []


def test_history_round_trip_keeps_the_latest_entries(tmp_path):
    path = tmp_path / "review_history.json"
    assert rv.load_history(path) == {}
    hist = {}
    for day in ("2026-11-01", "2026-11-08", "2026-11-15"):
        hist = rv.save_history(path, hist, day, {"AAA": "HOLD"}, keep=2)
    assert list(rv.load_history(path)) == ["2026-11-08", "2026-11-15"]


def test_previous_actions_is_the_latest_run_on_an_earlier_price_date():
    hist = {"2026-11-01": {"AAA": "WAIT"}, "2026-11-08": {"AAA": "ADD"}}
    assert rv.previous_actions(hist, "2026-11-11") == ("2026-11-08", {"AAA": "ADD"})
    assert rv.previous_actions(hist, "2026-11-08") == ("2026-11-01", {"AAA": "WAIT"})  # a rerun
    assert rv.previous_actions(hist, "2026-11-01") == (None, None)
    assert rv.previous_actions({}, "2026-11-11") == (None, None)


def test_an_unreadable_history_file_counts_as_no_history(tmp_path):
    path = tmp_path / "review_history.json"
    path.write_text("{not json")
    assert rv.load_history(path) == {}
    path.write_text('["a list"]')
    assert rv.load_history(path) == {}


# ------------------------------------------------------------------ decision sheet
def _decision_inputs():
    act = _sample_actions()  # URAA SELL, AIS FROZEN, IBB WAIT, CASH
    target = rv.Target(
        None,
        rv.Rules(),
        [
            rv.TargetRow("AIS", None, True),
            rv.TargetRow("IBB", 35.0, False, _WAIT | {"ticker": "IBB"}, _STOP | {"ticker": "IBB"}),
        ],
    )
    gates = {
        "URAA": {**_gate("fail", ["gate_fail_trend"]), "trend": {"flip": "close > 30.25 (SMA200)"}},
        "AIS": {**_gate("fail", ["gate_fail_trend"]), "trend": {"flip": "close > 62.45 (SMA200)"}},
        "IBB": _gate("pass"),
    }
    conds = {
        ("IBB", "wait_for"): {
            "met": False, "distance": 0.029, "level": 212.0, "error": None, "when": "close_below"
        },
        ("IBB", "exit_if"): _exit(196.04),
    }  # fmt: skip
    stop = rv.stop_risk(act, conds, {"URAA": 14.13, "AIS": 57.35, "IBB": 218.14})
    prior = {"URAA": "bottom", "AIS": "middle", "IBB": "top"}
    return dict(act=act, conds=conds, gates=gates, stop=stop, prior=prior, target=target)


def test_decision_sheet_has_one_row_per_position_and_no_cash():
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=["PHO", "IHI"])
    assert list(sheet.index) == ["URAA", "AIS", "IBB"] and list(sheet.columns) == rv.DECISION_COLS
    assert list(sheet["action"]) == ["SELL", "FROZEN", "WAIT"]


def test_decision_sheet_says_why_and_what_would_change_it():
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=["PHO", "IHI"])
    assert sheet.loc["URAA", "why"] == "not_in_target, gate_fail_trend"
    assert sheet.loc["URAA", "flip"] == "close > 30.25 (SMA200)"
    assert sheet.loc["IBB", "why"] == "waiting: close_below 212.00 (now +2.9%)"
    assert (
        sheet.loc["IBB", "flip"] == ""
    )  # a waiting target that passes its gate has nothing to flip


def test_decision_sheet_shows_weights_exit_prior_preview_and_replacement():
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=["PHO", "IHI"])
    assert sheet.loc["URAA", "weight"] == "20.0 → 0.0"
    assert sheet.loc["IBB", "weight"] == "0.0 → 0.0 (เป้า 35.0)"
    assert sheet.loc["IBB", "exit"] == "196.04 (-10.1%)"
    assert sheet.loc["AIS", "exit"] == "no_exit_rule"
    assert sheet.loc["URAA", "exit"] == ""  # sold: nothing left to protect
    assert list(sheet["prior"]) == ["bottom", "middle", "top"]
    assert sheet.loc["AIS", "if_unfrozen"] == "SELL: gate_fail_trend"
    assert sheet.loc["URAA", "if_unfrozen"] == "" and sheet.loc["IBB", "if_unfrozen"] == ""
    assert (
        sheet.loc["URAA", "replace_with"] == "PHO, IHI" and sheet.loc["IBB", "replace_with"] == ""
    )


def test_decision_sheet_without_a_qualified_replacement_or_a_prior_says_so():
    inputs = _decision_inputs() | {"prior": None}
    sheet = rv.decision_sheet(**inputs, replacement_names=[])
    assert sheet.loc["URAA", "replace_with"] == "ไม่มีตัวผ่านกฎ" and (sheet["prior"] == "").all()


def test_review_md_puts_the_decision_sheet_and_changes_before_section_1(sample_inputs):
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=["PHO"])
    md = rv.review_md(
        **sample_inputs,
        decisions=sheet,
        changes=["IBB: WAIT → ADD"],
        changes_since="2026-11-06",
    )
    top = md.split("## 1.")[0]
    assert "## สรุป: กฎของคุณให้ผลอะไรกับแต่ละกอง" in top and "| URAA | SELL |" in top
    assert "เปลี่ยนจากรอบก่อน (ราคา 2026-11-06)" in top and "- IBB: WAIT → ADD" in top
    assert "## สรุป" not in rv.review_md(**sample_inputs)


def test_review_md_says_when_nothing_changed_or_there_is_no_earlier_run(sample_inputs):
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=[])
    same = rv.review_md(**sample_inputs, decisions=sheet, changes=[], changes_since="2026-11-06")
    assert "ไม่มีกองใดเปลี่ยนผลจากรอบก่อน (ราคา 2026-11-06)" in same
    first = rv.review_md(**sample_inputs, decisions=sheet, changes=[], changes_since=None)
    assert "รอบแรก: ยังไม่มีรอบก่อนให้เทียบ" in first


# ------------------------------------------------------------------ decision sheet, end to end
def _decision_pack(root, date="2026-11-08"):
    d = root / date
    d.mkdir(parents=True)
    (d / "run_meta.json").write_text("{}")
    names = ["GOOD", "TWIN", "WEAK"]
    pd.DataFrame(
        {"ticker": names, "group": "g", "letf_leverage": np.nan, "letf_underlying": None}
    ).to_csv(d / "facts.csv", index=False)
    in_matrix = [*names, "AAA", "FRZ"]  # the held funds are in the pack's correlation file too
    pd.DataFrame(
        {
            "etf": names,
            "est_rev_growth_1y_lookthru": [0.30, 0.25, 0.20],
            "est_rev_growth_1y_lookthru_cov": 0.9,
            "weight_covered": 0.9,
            "profitable_share_of_covered": 0.9,
            "est_eps_up90_1y_share": 0.8,
        }
    ).to_csv(d / "fundamentals.csv", index=False)
    corr = _corr({("GOOD", "TWIN"): 0.9}, in_matrix)
    corr.to_csv(d / "correlation_1y.csv")
    pd.DataFrame({"ticker": names, "prior_tercile": ["top", "top", "bottom"]}).to_csv(
        d / "prior.csv", index=False
    )


def _decision_files(tmp_path):
    t = tmp_path / "t.yaml"
    t.write_text("targets:\n- {ticker: FRZ, freeze: true}\n")
    h = tmp_path / "h.yaml"
    h.write_text(
        'as_of: "2026-10-02"\ncash_usd: 50\nholdings:\n'
        "- {ticker: AAA, shares: 2, avg_cost_usd: 10}\n"
        "- {ticker: FRZ, shares: 2, avg_cost_usd: 10}\n"
    )
    return t, h


def test_main_puts_the_decision_sheet_first_with_rule_named_replacements(cli_env):
    tmp_path, root = cli_env
    _decision_pack(root)
    t, h = _decision_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0
    top = text.split("## 1.")[0]
    assert "## สรุป: กฎของคุณให้ผลอะไรกับแต่ละกอง" in top
    sell = next(ln for ln in top.splitlines() if ln.startswith("| AAA | SELL |"))
    assert sell.rstrip().endswith("| GOOD |")  # the only challenger its rules allow
    frozen = next(ln for ln in top.splitlines() if ln.startswith("| FRZ | FROZEN |"))
    assert "HOLD: gate_unknown" in frozen
    assert "รอบแรก: ยังไม่มีรอบก่อนให้เทียบ" in top
    sec2 = "\n".join(_section(text, 2))
    assert "same_theme_as_GOOD" in sec2 and "prior_bottom" in sec2
    assert "ผ่านกฎทุกข้อ (1 จาก 3 ตัวท้าชิง): GOOD" in sec2
    assert "AAA: ตัวแทนตามกฎของคุณ: GOOD" in text


def test_main_reports_what_changed_since_the_previous_review(cli_env):
    import json

    tmp_path, root = cli_env
    _decision_pack(root)
    t, h = _decision_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    hist = md.with_name("review_history.json")
    assert json.loads(hist.read_text()) == {FAKE_LAST: {"AAA": "SELL", "FRZ": "FROZEN"}}

    hist.write_text(json.dumps({"2025-12-01": {"AAA": "HOLD", "FRZ": "FROZEN"}}))
    rc, md = _run(tmp_path, t, h)
    top = md.read_text().split("## 1.")[0]
    assert "**เปลี่ยนจากรอบก่อน (ราคา 2025-12-01):**" in top and "- AAA: HOLD → SELL" in top
    assert "FRZ:" not in top.split("เปลี่ยนจากรอบก่อน")[1]
    assert list(json.loads(hist.read_text())) == ["2025-12-01", FAKE_LAST]


def test_main_without_a_prior_file_names_no_replacement_and_says_why(cli_env):
    tmp_path, root = cli_env
    _decision_pack(root)
    (root / "2026-11-08" / "prior.csv").unlink()
    t, h = _decision_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    text = md.read_text()
    assert rc == 0 and "AAA: ไม่มีตัวท้าชิงที่ผ่านกฎ replace ของคุณ" in text
    assert "prior_unknown" in "\n".join(_section(text, 2))


def test_a_slow_grower_is_not_a_replacement_unless_the_owner_allows_it():
    ranked, gates = _cands(SLOW=(0.05, "ok", 0.8, 0.9), FAST=(0.08, "ok", 0.8, 0.9))
    priors = {"SLOW": "top", "FAST": "top"}
    corr = _corr({("SLOW", "FAST"): 0.1}, ["SLOW", "FAST"])
    out = rv.replacements(ranked, gates, rv.Rules(), priors, corr, [])  # slow_growth 0.07
    assert out.loc["SLOW", "why_not"] == "slow_growth" and rv.qualified(out) == ["FAST"]
    allowed = rv.replacements(ranked, gates, rv.Rules(replace_allow_slow=True), priors, corr, [])
    assert rv.qualified(allowed) == ["SLOW", "FAST"]


def test_replace_allow_slow_must_be_a_boolean(tmp_path):
    f = tmp_path / "t.yaml"
    f.write_text("rules:\n  replace_allow_slow: sometimes\ntargets: []\n")
    with pytest.raises(ValueError):
        rv.load_target(f)


# ------------------------------------------------------------------ gate record beside each action
def test_gate_record_reads_the_replay_file_into_one_line_per_fund(tmp_path):
    f = tmp_path / "rule_replay.csv"
    pd.DataFrame(
        {
            "ticker": ["SMH", "URA", "NEW"],
            "years": [25.6, 15.2, np.nan],
            "cagr_diff": [-0.028, 0.033, np.nan],
            "dd_diff": [0.311, 0.214, np.nan],
            "error": [None, None, "fewer_than_200_bars"],
        }
    ).to_csv(f, index=False)
    rec = rv.load_gate_record(f)
    assert rec == {"SMH": "-2.8%/ปี, DD +31 จุด (26 ปี)", "URA": "+3.3%/ปี, DD +21 จุด (15 ปี)"}
    assert rv.load_gate_record(tmp_path / "missing.csv") == {}


def test_gate_record_adds_the_figure_with_interest_on_idle_cash_when_the_replay_has_it(tmp_path):
    f = tmp_path / "rule_replay.csv"
    pd.DataFrame(
        {
            "ticker": ["SMH", "URA"],
            "years": [25.6, 15.2],
            "cagr_diff": [-0.028, 0.033],
            "cagr_diff_cash": [-0.011, np.nan],
            "dd_diff": [0.311, 0.214],
        }
    ).to_csv(f, index=False)
    assert rv.load_gate_record(f) == {
        "SMH": "-2.8%/ปี (เงินสดได้ดอกเบี้ย: -1.1%), DD +31 จุด (26 ปี)",
        "URA": "+3.3%/ปี, DD +21 จุด (15 ปี)",
    }


def test_decision_sheet_puts_the_gate_record_beside_the_action():
    rec = {"URAA": "+10.1%/ปี, DD +27 จุด (2 ปี)"}
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=[], gate_record=rec)
    assert sheet.loc["URAA", "gate_record"] == rec["URAA"] and sheet.loc["IBB", "gate_record"] == ""
    assert "gate_record" in rv.DECISION_COLS


def test_main_shows_the_gate_record_when_a_replay_file_is_given(cli_env):
    tmp_path, root = cli_env
    _decision_pack(root)
    t, h = _decision_files(tmp_path)
    replay = tmp_path / "rule_replay.csv"
    pd.DataFrame(
        {
            "ticker": ["AAA"],
            "years": [12.0],
            "cagr_diff": [-0.02],
            "dd_diff": [0.18],
            "error": [None],
        }
    ).to_csv(replay, index=False)
    rc, md = _run(tmp_path, t, h, "--replay", str(replay))
    top = md.read_text().split("## 1.")[0]
    assert rc == 0 and "-2.0%/ปี, DD +18 จุด (12 ปี)" in top


# ------------------------------------------------------------------ fail policy per gate leg
def test_trend_break_alone_can_be_kept_while_a_business_fail_still_goes_to_cash():
    rules = rv.Rules(on_gate_fail="cash", on_trend_fail="keep")
    target = rv.Target(None, rules, [_row()])
    cur = _held_cur(35.0)
    trend = rv.effective_targets(cur, target, {"X": _gate("fail", ["gate_fail_trend"])}, {})
    assert (
        trend.loc["X", "effective_pct"] == 35.0 and "gate_fail_trend" in trend.loc["X", "reasons"]
    )
    business = rv.effective_targets(cur, target, {"X": _gate("fail", ["gate_fail_business"])}, {})
    assert business.loc["X", "effective_pct"] == 0.0
    both = _gate("fail", ["gate_fail_business", "gate_fail_trend"])
    assert rv.effective_targets(cur, target, {"X": both}, {}).loc["X", "effective_pct"] == 0.0


def test_leg_policies_default_to_on_gate_fail_and_the_row_policy_still_wins():
    fail = _gate("fail", ["gate_fail_death_cross"])
    assert rv.fail_policy(rv.Rules(on_gate_fail="cash"), fail["reasons"]) == "cash"
    assert rv.fail_policy(rv.Rules(on_gate_fail="keep"), fail["reasons"]) == "keep"
    assert (
        rv.fail_policy(rv.Rules(on_business_fail="keep"), fail["reasons"]) == "cash"
    )  # a trend leg
    rules = rv.Rules(on_trend_fail="keep")
    target = rv.Target(None, rules, [_row(on_gate_fail="cash")])  # the row says cash
    out = rv.effective_targets(_held_cur(35.0), target, {"X": fail}, {})
    assert out.loc["X", "effective_pct"] == 0.0


def test_a_trend_break_never_lets_an_unheld_target_in_whatever_the_policy():
    rules = rv.Rules(on_trend_fail="keep")
    target = rv.Target(None, rules, [_row()])
    out = rv.effective_targets(
        _held_cur(None), target, {"X": _gate("fail", ["gate_fail_trend"])}, {}
    )
    assert out.loc["X", "effective_pct"] == 0.0


def test_frozen_preview_uses_the_leg_policy():
    fail = _gate("fail", ["gate_fail_trend"])
    assert rv.frozen_preview(fail, rv.Rules(on_trend_fail="keep")) == "HOLD: gate_fail_trend (keep)"


@pytest.mark.parametrize("key", ["on_trend_fail", "on_business_fail"])
def test_leg_policies_are_validated(tmp_path, key):
    f = tmp_path / "t.yaml"
    f.write_text(f"rules:\n  {key}: maybe\ntargets: []\n")
    with pytest.raises(ValueError):
        rv.load_target(f)


# ------------------------------------------------------------------ weight cap from loss at exit
def test_risk_cap_is_the_weight_that_loses_the_budget_at_the_exit_level():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES, max_loss_pp=3.0)
    assert t.loc["IBB", "risk_cap_pct"] == pytest.approx(3.0 / (1 - 196.04 / 210))  # 45.1%
    assert t.loc["SKYY", "risk_cap_pct"] == pytest.approx(3.0 / (1 - 135.23 / 146.45))  # 39.2%
    assert pd.isna(t.loc["AIS", "risk_cap_pct"])  # no exit level, no cap


def test_a_target_above_its_risk_cap_is_named():
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES, max_loss_pp=2.0)
    tot = rv.stop_risk_totals(t)
    # IBB: 2 / 6.65% = 30.1% < target 35; SKYY: 2 / 7.66% = 26.1% < 35; SMH: 2 / 9.09% = 22.0% < 30
    assert tot["over_risk_cap"] == [
        "IBB (35.0% > 30.1%)",
        "SKYY (35.0% > 26.1%)",
        "SMH (30.0% > 22.0%)",
    ]
    assert (
        rv.stop_risk_totals(rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES))[
            "over_risk_cap"
        ]
        == []
    )


def test_review_md_lists_positions_above_the_risk_cap(sample_inputs):
    t = rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES, max_loss_pp=2.0)
    md = rv.review_md(**sample_inputs, stop_risk=t)
    assert "เกินเพดานความเสี่ยง (max_loss_per_position_pp): IBB (35.0% > 30.1%)" in md


@pytest.mark.parametrize("bad", ["0", "-1", "abc"])
def test_max_loss_per_position_must_be_positive(tmp_path, bad):
    f = tmp_path / "t.yaml"
    f.write_text(f"rules:\n  max_loss_per_position_pp: {bad}\ntargets: []\n")
    with pytest.raises(ValueError):
        rv.load_target(f)


def test_gate_record_flags_a_history_too_short_to_lean_on(tmp_path):
    f = tmp_path / "rule_replay.csv"
    pd.DataFrame(
        {
            "ticker": ["TTXU"],
            "years": [0.29],
            "cagr_diff": [-0.128],
            "dd_diff": [0.0],
            "error": [None],
        }
    ).to_csv(f, index=False)
    assert rv.load_gate_record(f) == {"TTXU": "-12.8%/ปี, DD +0 จุด (0.3 ปี: สั้นเกินจะใช้)"}


def test_main_writes_the_decision_sheet_as_json_for_other_tools(cli_env):
    import json

    tmp_path, root = cli_env
    _decision_pack(root)
    t, h = _decision_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    doc = json.loads(md.with_name("review_decisions.json").read_text())
    assert rc == 0 and doc["price_date"] == FAKE_LAST and doc["pack_date"] == "2026-11-08"
    assert doc["rows"]["AAA"]["action"] == "SELL" and doc["rows"]["FRZ"]["action"] == "FROZEN"
    assert set(doc["rows"]["AAA"]) == set(rv.DECISION_COLS)


# ------------------------------------------------------------------ found by an independent review
def test_a_theme_that_cannot_be_checked_does_not_pass_as_a_different_theme():
    ranked, gates = _cands(AAA=_GOOD, BBB=_GOOD)
    priors = {"AAA": "top", "BBB": "top"}
    # no correlation between the candidates and the fund that stays: unknown, not "different"
    partial = _corr({("AAA", "BBB"): 0.1}, ["AAA", "BBB"])
    out = rv.replacements(ranked, gates, rv.Rules(), priors, partial, ["KEPT"])
    assert list(out["why_not"]) == ["theme_unknown_vs_KEPT", "theme_unknown_vs_KEPT"]
    none_at_all = rv.replacements(ranked, gates, rv.Rules(), priors, None, [])
    assert rv.qualified(none_at_all) == ["AAA"]  # nothing to compare the first one with
    assert none_at_all.loc["BBB", "why_not"] == "theme_unknown_vs_AAA"
    off = rv.replacements(
        ranked, gates, rv.Rules(replace_other_cluster=False), priors, None, ["KEPT"]
    )
    assert rv.qualified(off) == ["AAA", "BBB"]


def test_totals_without_any_exit_level_say_so_instead_of_printing_zero(sample_inputs):
    act = _stop_actions().loc[["AIS", "CASH"]]  # one held fund, no exit rule
    table = rv.stop_risk(act, {}, {"AIS": 70.0})
    tot = rv.stop_risk_totals(table)
    assert tot["any_exit"] is False and tot["unbounded"] == ["AIS"]
    md = rv.review_md(**sample_inputs, stop_risk=table)
    assert "ไม่มีกองใดมี exit_if" in md and "ทุกตัวโดนพร้อมกัน: 0.00" not in md
    assert rv.stop_risk_totals(rv.stop_risk(_stop_actions(), _STOP_CONDS, _STOP_PRICES))["any_exit"]


# ------------------------------------------------------------------ second price source, evidence
def test_price_line_counts_matches_and_names_the_rest():
    import price_check as pc

    table = pd.DataFrame(
        {
            "status": ["match", "mismatch", "second_source_behind", "unavailable"],
            "diff": [0, 0.02, np.nan, np.nan],
        },
        index=pd.Index(["IBB", "SMH", "PHO", "AIS"], name="ticker"),
    )
    line, warns = rv.price_check_text(pc.summary(table), table)
    assert line == (
        "ราคาแหล่งที่สอง (Nasdaq): ตรง 1/4; ต่างกันเกินเกณฑ์: SMH; Nasdaq ยังไม่มีแท่งวันนั้น: PHO; ตรวจไม่ได้: AIS"
    )
    assert warns == ["SMH: ราคาปิดต่างจาก Nasdaq +2.00% — ตรวจราคาก่อนใช้ระดับในรายงานนี้"]
    all_ok = table.iloc[[0]]
    assert rv.price_check_text(pc.summary(all_ok), all_ok) == ("ราคาแหล่งที่สอง (Nasdaq): ตรง 1/1", [])


def test_review_md_shows_the_price_line_in_the_header(sample_inputs):
    md = rv.review_md(**sample_inputs, price_line="ราคาแหล่งที่สอง (Nasdaq): ตรง 2/2")
    assert "- ราคาแหล่งที่สอง (Nasdaq): ตรง 2/2" in md.split("## 1.")[0]


def _evidence_pack(d):
    d.mkdir(parents=True)
    pd.DataFrame(
        {"etf": ["IBB"], "flow_report_date": ["2026-06-30"], "net_flow_3m_pct": [-0.005]}
    ).to_csv(d / "flows.csv", index=False)
    pd.DataFrame({"etf": ["IBB"], "rec_chg_3m_wt": [0.04], "rec_cov": [0.6]}).to_csv(
        d / "analyst_trends.csv", index=False
    )
    pd.DataFrame(
        {"etf": ["IBB"], "earn_weight_7d": [0.2], "next_earnings": ["GILD 11-17 amc (8.9%)"]}
    ).to_csv(d / "catalysts.csv", index=False)


def test_evidence_table_gathers_what_the_pack_knows_about_each_position(tmp_path):
    _evidence_pack(tmp_path / "p")
    t = rv.evidence_table(["IBB", "AIS"], tmp_path / "p")
    assert list(t.index) == ["IBB", "AIS"] and list(t.columns) == rv.EVIDENCE_COLS
    assert (
        t.loc["IBB", "net_flow_3m_pct"] == -0.005
        and t.loc["IBB", "flow_report_date"] == "2026-06-30"
    )
    assert t.loc["IBB", "rec_chg_3m_wt"] == 0.04 and t.loc["IBB", "earn_weight_7d"] == 0.2
    assert t.loc["AIS"].isna().all()  # in no file: blank, not zero
    assert rv.evidence_table(["IBB"], tmp_path / "empty") is None  # a pack without those files


def test_review_md_puts_the_evidence_under_the_decision_sheet(sample_inputs, tmp_path):
    _evidence_pack(tmp_path / "p")
    sheet = rv.decision_sheet(**_decision_inputs(), replacement_names=[])
    md = rv.review_md(
        **sample_inputs, decisions=sheet, changes=[], changes_since=None,
        evidence=rv.evidence_table(["IBB"], tmp_path / "p"),
    )  # fmt: skip
    top = md.split("## 1.")[0]
    assert "### หลักฐานประกอบจาก pack" in top and "GILD 11-17 amc (8.9%)" in top


def test_main_reports_the_second_source_even_when_it_cannot_be_reached(cli_env):
    tmp_path, root = cli_env
    t, h = _cli_files(tmp_path)
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and "- ราคาแหล่งที่สอง (Nasdaq): ตรง 0/1; ตรวจไม่ได้: AAA" in md.read_text()


# ------------------------------------------------------------------ a fresh selection each run
def _sel_gate(verdict, metric, reasons=()):
    g = _g(verdict, metric)
    g["business"].update(lookthru_quality="ok", breadth=0.8, profitable=0.9)
    g["reasons"] = list(reasons)
    return g


def _selection_case():
    names = ["IGV", "SKYY", "IBB", "PHO", "SMH", "URAA", "AIS"]
    facts = pd.DataFrame(
        {"group": ["software", "software", "biotech", "water", "semis", "uranium", "semis"]},
        index=pd.Index(names, name="ticker"),
    )
    gates = {
        "IGV": _sel_gate("pass", 0.18),
        "SKYY": _sel_gate("pass", 0.14),
        "IBB": _sel_gate("pass", 0.10),
        "PHO": _sel_gate("pass", 0.07),
        "SMH": _sel_gate("fail", 0.33, reasons=["gate_fail_trend"]),
        "URAA": _sel_gate("pass", 0.50),  # leveraged: outside the ranking universe
        "AIS": _sel_gate("pass", 0.39),  # held and frozen: not up for re-selection
    }
    corr = pd.DataFrame(0.3, index=names, columns=names)
    corr.loc["IGV", "SKYY"] = corr.loc["SKYY", "IGV"] = 0.9
    return facts, gates, corr, dict.fromkeys(names, "top"), ["IGV", "SKYY", "IBB", "PHO", "SMH"]


def test_fresh_selection_lets_every_passing_fund_compete_and_takes_one_per_theme():
    facts, gates, corr, prior, universe = _selection_case()
    table = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, universe, kept=["AIS"], n=3)
    # no SMH (fails the gate), no URAA / AIS (not in the universe): current targets compete too
    assert list(table.index) == ["IGV", "SKYY", "IBB", "PHO"]
    assert list(table.index[table["selected"]]) == ["IGV", "IBB", "PHO"]
    assert table.loc["SKYY", "why_not"] == "same_theme_as_IGV"


def test_fresh_selection_stops_at_n_and_avoids_the_theme_of_what_is_kept():
    facts, gates, corr, prior, universe = _selection_case()
    corr.loc["IGV", "AIS"] = corr.loc["AIS", "IGV"] = 0.85
    table = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, universe, kept=["AIS"], n=2)
    assert list(table.index[table["selected"]]) == ["SKYY", "IBB"]  # IGV shares AIS's theme
    assert bool(table.loc["PHO", "qualifies"]) and not bool(table.loc["PHO", "selected"])


def test_selection_notes_compare_the_pick_with_the_target_list():
    facts, gates, corr, prior, universe = _selection_case()
    table = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, universe, kept=["AIS"], n=2)
    notes = rv.selection_notes(table, ["IBB", "SKYY", "SMH", "PHO", "URAA"], gates)
    assert notes == [
        "คัดได้วันนี้: IGV, IBB",
        "อยู่ในเป้าและยังถูกคัด: IBB",
        "อยู่ในเป้าแต่ไม่ถูกคัดวันนี้: SKYY (same_theme_as_IGV); SMH (gate_fail_trend); "
        "PHO (ผ่านกฎ แต่อันดับต่ำกว่า 2 ตัวแรก); URAA (นอก ranking universe)",
        "ถูกคัดแต่ไม่อยู่ในเป้า: IGV",
    ]
    same = rv.selection_notes(table, ["IGV", "IBB"], gates)
    assert same == ["คัดได้วันนี้: IGV, IBB", "ตรงกับเป้าใน target.yaml ทุกตัว"]


def test_review_md_shows_the_fresh_selection_above_section_one(sample_inputs):
    facts, gates, corr, prior, universe = _selection_case()
    table = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, universe, kept=["AIS"], n=2)
    notes = rv.selection_notes(table, ["IBB", "SKYY", "SMH"], gates)
    md = rv.review_md(**sample_inputs, selection=table, selection_lines=notes)
    top = md.split("## 1.")[0]
    assert "### ถ้าคัดใหม่วันนี้ด้วยกฎของคุณ" in top and "- คัดได้วันนี้: IGV, IBB" in top
    assert "| IGV |" in top and "target.yaml" in top
    assert "ถ้าคัดใหม่วันนี้" not in rv.review_md(**sample_inputs)


def test_main_prints_the_fresh_selection_from_the_ranking_universe(cli_env, monkeypatch):
    import etf_universe

    tmp_path, root = cli_env
    _decision_pack(root)
    t, h = _decision_files(tmp_path)
    monkeypatch.setattr(etf_universe, "ranking_universe", lambda: ["HELD", "CHAL", "AAA"])
    rc, md = _run(tmp_path, t, h)
    top = md.read_text().split("## 1.")[0]
    assert rc == 0 and "### ถ้าคัดใหม่วันนี้ด้วยกฎของคุณ" in top and "- คัดได้วันนี้:" in top


# ------------------------------------------------- auto_select: target.yaml follows the selection
def _auto_table(order, selected, why=None):
    """A fresh-selection table: rows in rank order, `selected` the picks."""
    why = why or {}
    return pd.DataFrame(
        {
            "metric": np.linspace(0.3, 0.1, len(order)),
            "qualifies": [t in selected or not why.get(t) for t in order],
            "why_not": [why.get(t, "") for t in order],
            "selected": [t in selected for t in order],
        },
        index=pd.Index(order, name="ticker"),
    )


def _auto_corr():
    names = ["SKYY", "IBB", "SMH", "IGV", "FDN", "XBI"]
    return _corr(
        {("SKYY", "IGV"): 0.91, ("SKYY", "FDN"): 0.84, ("IBB", "XBI"): 0.93, ("SMH", "FDN"): 0.45},
        names,
    )


def test_slot_swaps_pairs_each_outgoing_target_with_a_pick_of_its_theme_first():
    table = _auto_table(
        ["IGV", "FDN", "SKYY", "XBI", "IBB"],
        {"IGV", "FDN", "XBI"},
        {"SKYY": "same_theme_as_IGV", "IBB": "same_theme_as_XBI"},
    )
    slots = {"IBB": 35.0, "SKYY": 35.0, "SMH": 30.0}
    gates = {"SMH": {"verdict": "fail", "reasons": ["gate_fail_trend"]}}
    swaps = rv.slot_swaps(table, slots, _auto_corr(), 0.80, gates)
    assert [(s["out"], s["in"], s["weight"]) for s in swaps] == [
        ("IBB", "XBI", 35.0),
        ("SKYY", "IGV", 35.0),  # IGV (0.91) beats FDN (0.84) for SKYY's slot
        ("SMH", "FDN", 30.0),  # no theme twin left: paired by order
    ]
    assert swaps[0]["why"] == "same_theme_as_XBI" and swaps[2]["why"] == "gate_fail_trend"


def test_slot_swaps_keeps_a_target_that_is_still_picked_and_one_without_a_replacement():
    table = _auto_table(["IGV", "IBB", "SKYY"], {"IGV", "IBB"}, {"SKYY": "same_theme_as_IGV"})
    slots = {"IBB": 35.0, "SKYY": 35.0, "SMH": 30.0}
    swaps = rv.slot_swaps(table, slots, _auto_corr(), 0.80, {})
    assert [(s["out"], s["in"]) for s in swaps] == [("SKYY", "IGV")]  # SMH: no pick left for it
    same = _auto_table(["IBB", "SKYY"], {"IBB", "SKYY"})
    assert rv.slot_swaps(same, {"IBB": 50.0, "SKYY": 50.0}, _auto_corr(), 0.80, {}) == []


def test_slot_swaps_leftovers_go_heaviest_slot_first_to_the_best_ranked_pick():
    table = _auto_table(["AAA", "BBB"], {"AAA", "BBB"})
    swaps = rv.slot_swaps(table, {"OLD1": 20.0, "OLD2": 40.0}, None, 0.80, {})
    # the heavier slot gets the better pick; the list stays in slot (file) order
    assert [(s["out"], s["in"], s["weight"]) for s in swaps] == [
        ("OLD1", "BBB", 20.0),
        ("OLD2", "AAA", 40.0),
    ]
    assert swaps[0]["why"] == "นอก ranking universe"


def _level_facts(**over):
    row = {
        "close": 101.19,
        "atr14": 2.9419,
        "pivots_below": "[100.59, 99.72, 98.17]",
        "pivots_above": "[103.75, 106.75]",
        "band_low_120d": 84.29,
    }
    row.update(over)
    return pd.DataFrame([row], index=pd.Index(["IGV"], name="ticker"))


def test_auto_levels_stop_is_nearest_pivot_below_minus_atr_and_entry_the_pivot_above():
    lv = rv.auto_levels("IGV", _level_facts(), rv.Rules())
    assert lv["wait_for"] == {"when": "close_above", "level": 103.75}
    assert lv["exit_if"] == {"when": "close_below", "level": 94.71}  # 100.59 - 2 x 2.9419
    assert "100.59" in lv["how"] and "ATR14" in lv["how"]


def test_auto_levels_fallbacks_and_switches():
    no_pivot = rv.auto_levels("IGV", _level_facts(pivots_below="[]", pivots_above="[]"), rv.Rules())
    assert no_pivot["exit_if"] == {"when": "close_below", "level": 78.41}  # 120d low - 2 ATR
    assert no_pivot["wait_for"] is None  # nothing above the close: no reclaim to wait for
    off = rv.auto_levels("IGV", _level_facts(), rv.Rules(auto_entry="none", auto_stop_atr=1.0))
    assert off["wait_for"] is None and off["exit_if"]["level"] == 97.65
    blind = rv.auto_levels("IGV", _level_facts(atr14=np.nan), rv.Rules())
    assert blind["exit_if"] is None and blind["wait_for"] is not None
    assert rv.auto_levels("ZZZ", _level_facts(), rv.Rules()) == {
        "wait_for": None,
        "exit_if": None,
        "how": "no pack facts for ZZZ: no level",
    }


OWNER_TARGET = """\
# Your target and your rules. Pure data — edit freely.
as_of: "2026-11-08"
note: "path 2 — 30/35/35"

rules:
  band_pp: 5                 # act only when |current - effective target| > band
  auto_select: true          # review rewrites the targets below

targets:                     # weights in percent; the remainder to 100 is CASH
- ticker: IBB
  weight: 35
  wait_for: {when: close_below, level: 212.00}   # entry zone top
  exit_if:  {when: close_below, level: 196.04}   # stop
- ticker: SKYY
  weight: 35
  wait_for: {when: close_above, level: 155.76}   # same vocabulary as watch.yaml
- ticker: TTXU
  freeze: true               # undecided: show facts, compute no trade
"""


def test_rewrite_targets_replaces_only_the_swapped_rows_and_keeps_every_comment():
    swaps = [
        {
            "out": "SKYY",
            "in": "IGV",
            "weight": 35.0,
            "why": "same_theme_as_IGV",
            "wait_for": {"when": "close_above", "level": 103.75},
            "exit_if": {"when": "close_below", "level": 94.71},
            "how": "stop = pivot 100.59 - 2 x ATR14 2.94",
        }
    ]
    text = rv.rewrite_targets(OWNER_TARGET, swaps, "2026-11-14")
    head, _, rows = text.partition("targets:")
    assert (
        head.replace('as_of: "2026-11-14"', 'as_of: "2026-11-08"').split("note:")[0]
        == (OWNER_TARGET.split("note:")[0])
    )
    assert "# act only when |current - effective target| > band" in head
    assert 'note: "auto-selected by review 2026-11-14: SKYY -> IGV"' in head
    assert "- ticker: IBB\n  weight: 35\n  wait_for: {when: close_below, level: 212.00}" in rows
    assert "# entry zone top" in rows and "# undecided: show facts" in rows
    assert "- ticker: SKYY" not in rows
    igv = rows[rows.index("- ticker: IGV") :].split("- ticker: TTXU")[0]
    assert "weight: 35\n" in igv and "{when: close_above, level: 103.75}" in igv
    assert "{when: close_below, level: 94.71}" in igv and "replaces SKYY" in igv
    assert rows.index("IBB") < rows.index("IGV") < rows.index("TTXU")  # SKYY's place
    parsed = rv.load_target_text(text)
    assert [(r.ticker, r.weight) for r in parsed.rows] == [
        ("IBB", 35.0),
        ("IGV", 35.0),
        ("TTXU", None),
    ]
    assert parsed.rows[1].exit_if["level"] == 94.71 and parsed.rules.auto_select is True


def test_rewrite_targets_handles_flow_rows_and_a_row_without_levels():
    text = "targets:\n- {ticker: AAA, weight: 60}\n- {ticker: FRZ, freeze: true}\n"
    swap = {"out": "AAA", "in": "BBB", "weight": 60.0, "why": "x", "how": "no level"}
    out = rv.rewrite_targets(text, [{**swap, "wait_for": None, "exit_if": None}], "2026-11-14")
    parsed = rv.load_target_text(out)
    assert [(r.ticker, r.weight, r.wait_for, r.exit_if) for r in parsed.rows[:1]] == [
        ("BBB", 60.0, None, None)
    ]
    assert "- {ticker: FRZ, freeze: true}" in out


def test_auto_select_blockers_name_every_reason_not_to_rewrite():
    ok = dict(
        price_date="2026-11-13",
        today="2026-11-14",
        pack_date="2026-11-12",
        fundamentals_ok=True,
        fundamentals_from=None,
        blank_holdings_share=0.03,
        rules=rv.Rules(),
    )
    assert rv.auto_select_blockers(**ok) == []
    bad = rv.auto_select_blockers(
        **{
            **ok,
            "pack_date": "2026-10-01",
            "fundamentals_from": ("2026-11-12", "2026-10-01"),
            "blank_holdings_share": 0.19,
            "today": "2026-11-24",
        }
    )
    assert len(bad) == 4 and any("19%" in b for b in bad)
    assert rv.auto_select_blockers(**{**ok, "pack_date": None}) == ["ไม่มี evidence pack"]
    assert rv.auto_select_blockers(**{**ok, "fundamentals_ok": False})


def test_rules_validate_the_auto_select_keys():
    for bad in (
        {"auto_select": "yes"},
        {"auto_entry": "dip"},
        {"auto_stop_atr": 0},
        {"auto_max_blank_holdings": 2},
    ):
        with pytest.raises(ValueError):
            rv._rules(bad)
    assert rv.Rules().auto_select is False  # opt-in: off unless target.yaml says so


def _auto_pack(root):
    _decision_pack(root)
    facts = root / "2026-11-08" / "facts.csv"
    df = pd.read_csv(facts)
    df["close"], df["atr14"] = 20.0, 1.0
    df["pivots_below"], df["pivots_above"] = "[18.5, 17.0]", "[21.0, 22.0]"
    df["band_low_120d"] = 12.0
    df.to_csv(facts, index=False)


AUTO_TARGET = """\
# owner's comment
as_of: "2026-10-01"
rules:
  auto_select: true          # follow the selection
targets:
- ticker: WEAK
  weight: 40
  exit_if: {when: close_below, level: 15.00}   # owner's stop
- {ticker: FRZ, freeze: true}
"""


def test_main_auto_select_rewrites_target_before_the_decisions_and_logs_the_swap(
    cli_env, monkeypatch
):
    import json

    import etf_universe

    tmp_path, root = cli_env
    _auto_pack(root)
    t, h = _decision_files(tmp_path)
    t.write_text(AUTO_TARGET)
    monkeypatch.setattr(etf_universe, "ranking_universe", lambda: ["GOOD", "TWIN", "WEAK"])
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    target = rv.load_target(t)
    assert [(r.ticker, r.weight) for r in target.rows] == [("GOOD", 40.0), ("FRZ", None)]
    assert target.rows[0].wait_for["level"] == 21.0 and target.rows[0].exit_if["level"] == 16.5
    assert t.read_text().startswith("# owner's comment\n")
    decisions = json.loads(md.with_name("review_decisions.json").read_text())["rows"]
    assert "GOOD" in decisions and "WEAK" not in decisions  # same run, new targets
    top = md.read_text().split("## 1.")[0]
    assert "target.yaml เปลี่ยนอัตโนมัติ: WEAK → GOOD (40%)" in top
    log = pd.read_csv(t.with_name("target_changes.csv"))
    assert list(log[["out", "in", "weight"]].itertuples(index=False, name=None)) == [
        ("WEAK", "GOOD", 40.0)
    ]
    assert log.loc[0, "why"] == "prior_bottom" and log.loc[0, "exit_level"] == 16.5
    # a rerun on the same data finds nothing better: no rewrite, no new log row
    before = t.read_text()
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and t.read_text() == before
    assert len(pd.read_csv(t.with_name("target_changes.csv"))) == 1


def test_main_auto_select_off_or_blocked_leaves_target_alone(cli_env, monkeypatch):
    import etf_universe

    tmp_path, root = cli_env
    _auto_pack(root)
    t, h = _decision_files(tmp_path)
    monkeypatch.setattr(etf_universe, "ranking_universe", lambda: ["GOOD", "TWIN", "WEAK"])
    off = AUTO_TARGET.replace("auto_select: true", "auto_select: false")
    t.write_text(off)
    rc, _ = _run(tmp_path, t, h)
    assert rc == 0 and t.read_text() == off
    t.write_text(AUTO_TARGET)
    _clock(monkeypatch, 2026, 3, 30, 20, 0)  # prices a month old: blocked
    rc, md = _run(tmp_path, t, h)
    assert rc == 0 and t.read_text() == AUTO_TARGET
    assert "ไม่เปลี่ยน target.yaml อัตโนมัติ" in md.read_text().split("## 1.")[0]
    assert not t.with_name("target_changes.csv").exists()


def test_auto_levels_measure_from_todays_close_when_the_price_moved_since_the_pack():
    lv = rv.auto_levels("IGV", _level_facts(), rv.Rules(), close=99.0)
    # 100.59 and 99.72 were below the pack's close; under today's 99.00 they are overhead
    assert lv["wait_for"] == {"when": "close_above", "level": 99.72}
    assert lv["exit_if"] == {"when": "close_below", "level": 92.29}  # 98.17 - 2 x 2.9419
    assert rv.auto_levels("IGV", _level_facts(), rv.Rules(), close=np.nan) == rv.auto_levels(
        "IGV", _level_facts(), rv.Rules()
    )


def test_target_row_texts_keep_each_rows_own_comments():
    rows = rv.target_row_texts(OWNER_TARGET)
    assert list(rows) == ["IBB", "SKYY", "TTXU"]
    assert rows["IBB"].endswith("level: 196.04}   # stop\n") and "# entry zone top" in rows["IBB"]


def test_main_auto_select_logs_the_replaced_row_and_leads_the_page_with_the_change(
    cli_env, monkeypatch
):
    import etf_universe

    tmp_path, root = cli_env
    _auto_pack(root)
    t, h = _decision_files(tmp_path)
    t.write_text(AUTO_TARGET.replace('as_of: "2026-10-01"', 'as_of: "2026-10-01"\nnote: "mine"'))
    monkeypatch.setattr(etf_universe, "ranking_universe", lambda: ["GOOD", "TWIN", "WEAK"])
    rc, md = _run(tmp_path, t, h)
    assert rc == 0
    log = pd.read_csv(t.with_name("target_changes.csv"))
    assert log.loc[0, "out_row"] == (
        "- ticker: WEAK\n  weight: 40\n  exit_if: {when: close_below, level: 15.00}   # owner's stop\n"
    )
    assert log.loc[0, "old_note"] == "mine"
    head = md.read_text().split("## สรุป")[0]
    assert "**target.yaml เปลี่ยนอัตโนมัติ: WEAK → GOOD (40%)**" in head


# ------------------------------------------------------------------ auto_select: a minimum edge before a swap
def _edge_selection(min_edge, incumbents=("SKYY", "IBB"), n=3, **changes):
    facts, gates, corr, prior, universe = _selection_case()
    prior.update(changes)
    return rv.fresh_selection(
        facts,
        gates,
        rv.Rules(),
        prior,
        corr,
        universe,
        kept=["AIS"],
        n=n,
        incumbents=list(incumbents),
        min_edge=min_edge,
    ), gates


def test_an_incumbent_keeps_its_place_unless_a_rival_leads_by_more_than_the_edge():
    stay, _ = _edge_selection(0.05)  # IGV leads SKYY, same theme, by 4 points
    assert list(stay.index[stay["selected"]]) == ["SKYY", "IBB", "PHO"]
    assert stay.loc["IGV", "why_not"] == "same_theme_as_SKYY"
    assert bool(stay.loc["SKYY", "incumbent"]) and not bool(stay.loc["IGV", "incumbent"])
    go, _ = _edge_selection(0.03)
    assert list(go.index[go["selected"]]) == ["IGV", "IBB", "PHO"]
    assert go.loc["SKYY", "why_not"] == "same_theme_as_IGV"


def test_a_rival_that_leads_by_exactly_the_edge_does_not_take_the_place():
    names = ["NEW", "OLD"]
    facts = pd.DataFrame({"group": ["x", "x"]}, index=pd.Index(names, name="ticker"))
    gates = {"NEW": _sel_gate("pass", 0.25), "OLD": _sel_gate("pass", 0.125)}
    corr = pd.DataFrame(0.9, index=names, columns=names)
    prior = dict.fromkeys(names, "top")
    kw = dict(kept=[], n=1, incumbents=["OLD"])
    tie = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, names, min_edge=0.125, **kw)
    assert list(tie.index[tie["selected"]]) == ["OLD"]
    less = rv.fresh_selection(facts, gates, rv.Rules(), prior, corr, names, min_edge=0.12, **kw)
    assert list(less.index[less["selected"]]) == ["NEW"]


def test_the_edge_does_not_save_an_incumbent_that_fails_a_gate_or_a_rule():
    table, _ = _edge_selection(0.5, incumbents=("SKYY", "SMH"), SKYY="bottom")
    assert "SMH" not in table.index  # fails the trend gate: not a candidate at all
    assert table.loc["SKYY", "why_not"] == "prior_bottom"
    assert list(table.index[table["selected"]]) == ["IGV", "IBB", "PHO"]


def test_the_edge_also_guards_the_last_slot_and_zero_changes_nothing():
    plain, _ = _edge_selection(0.0, incumbents=("PHO",), n=2)
    assert list(plain.index[plain["selected"]]) == ["IGV", "IBB"]  # IBB leads PHO by 3 points
    assert bool(plain.loc["PHO", "incumbent"])  # marked, but no head start
    kept, _ = _edge_selection(0.05, incumbents=("PHO",), n=2)
    assert list(kept.index[kept["selected"]]) == ["IGV", "PHO"]
    assert kept.loc["IBB", "why_not"] == "" and bool(kept.loc["IBB", "qualifies"])


def test_selection_notes_name_the_incumbent_the_edge_kept_and_the_lead_it_survived():
    stay, gates = _edge_selection(0.05)
    notes = rv.selection_notes(stay, ["SKYY", "IBB", "PHO"], gates, min_edge=0.05)
    assert notes == [
        "คัดได้วันนี้: SKYY, IBB, PHO",
        "ตรงกับเป้าใน target.yaml ทุกตัว",
        "คงไว้ด้วยระยะกันสลับ 5.0 จุด (auto_min_edge): SKYY (IGV นำ +4.0 จุด)",
    ]
    go, gates = _edge_selection(0.03)
    assert not any("ระยะกันสลับ" in n for n in rv.selection_notes(go, ["SKYY", "IBB"], gates, 0.03))


def test_rules_validate_the_minimum_edge():
    assert (
        rv.Rules().auto_min_edge == 0.0 and rv._rules({"auto_min_edge": 0.04}).auto_min_edge == 0.04
    )
    for bad in (-0.01, "big", True, 1.5):
        with pytest.raises(ValueError):
            rv._rules({"auto_min_edge": bad})


def test_main_gives_the_selection_its_incumbents_and_edge_only_under_auto_select(
    cli_env, monkeypatch
):
    import etf_universe

    tmp_path, root = cli_env
    _auto_pack(root)
    t, h = _decision_files(tmp_path)
    monkeypatch.setattr(etf_universe, "ranking_universe", lambda: ["GOOD", "TWIN", "WEAK"])
    seen: dict = {}
    real = rv.fresh_selection

    def spy(*args, **kw):
        seen.update(incumbents=list(kw.get("incumbents", ())), min_edge=kw.get("min_edge", 0.0))
        return real(*args, **kw)

    monkeypatch.setattr(rv, "fresh_selection", spy)
    on = AUTO_TARGET.replace("auto_select: true", "auto_select: true\n  auto_min_edge: 0.04")
    t.write_text(on)
    rc, _ = _run(tmp_path, t, h)
    assert rc == 0 and seen == {"incumbents": ["WEAK"], "min_edge": 0.04}
    t.write_text(on.replace("auto_select: true", "auto_select: false"))
    rc, _ = _run(tmp_path, t, h)
    # without auto_select the block answers "what would the rules pick with no list": no head start
    assert rc == 0 and seen == {"incumbents": [], "min_edge": 0.0}
