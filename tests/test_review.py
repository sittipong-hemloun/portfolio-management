from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import review as rv


def test_real_target_file_loads():
    t = rv.load_target()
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


def test_own_row_used_without_underlying_and_low_fund_cov_only_flags():
    f = _fund(
        TTXU={
            "est_rev_growth_1y_lookthru": 0.1377,
            "est_rev_growth_1y_lookthru_cov": 1.0,
            "weight_covered": 0.072,
        }
    )
    b = rv.business_gate("TTXU", f, None, R)
    assert b["via"] is None and b["status"] == "pass"
    assert b["fund_cov"] == pytest.approx(0.072) and b["low_fund_cov"] is True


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


def _held_cur(pct):
    if pct is None:
        return pd.DataFrame({"shares": [], "current_pct": []}, dtype=float).rename_axis("ticker")
    return pd.DataFrame(
        {"shares": [1.0], "current_pct": [pct]}, index=pd.Index(["X"], name="ticker")
    )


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
    cur = pd.DataFrame(
        {"shares": [5.0], "current_pct": [88.0]}, index=pd.Index(["URAA"], name="ticker")
    )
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
    assert out.loc["URAA", "action"] == "SELL" and out.loc["URAA", "trade_shares"] == pytest.approx(
        -440.0
    )
    assert np.isnan(out.loc["IBB", "trade_shares"])  # no price given -> NaN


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
    cur = pd.DataFrame(
        {"shares": [1.0], "current_pct": [6.0]}, index=pd.Index(["TTXU"], name="ticker")
    )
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


# ---- challengers / replacement options (Task 5) ----


def _g(verdict, metric=None, vs=0.1):
    return {
        "business": {
            "metric": metric,
            "via": None,
            "cov": 0.9,
            "fund_cov": 0.8,
            "low_fund_cov": False,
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


def _cli_files(tmp_path, held_ticker="AAA"):
    t = tmp_path / "t.yaml"
    t.write_text("targets:\n- {ticker: AAA, weight: 60}\n")
    h = tmp_path / "h.yaml"
    h.write_text(
        'as_of: "2026-10-02"\ncash_usd: 50\nholdings:\n'
        f"- {{ticker: {held_ticker}, shares: 2, avg_cost_usd: 10}}\n"
    )
    return t, h


def _fake_closes(tickers, period):
    idx = pd.bdate_range("2025-01-01", periods=300)
    return pd.DataFrame({t: np.linspace(10, 20, len(idx)) for t in tickers}, index=idx)


def test_main_writes_review_md_and_sidecar(tmp_path, monkeypatch):
    t, h = _cli_files(tmp_path)
    monkeypatch.setattr(rv, "_download_closes", _fake_closes)
    stem = tmp_path / "out" / "review"
    rc = rv.main(["--target", str(t), "--holdings", str(h), "--stem", str(stem)])
    assert rc == 0
    md = (tmp_path / "out" / "review.md").read_text()
    assert "## 4. การปรับตามกฎของคุณ" in md
    assert (tmp_path / "out" / "review.md.meta.json").exists()


def test_main_unpriced_held_ticker_returns_1_and_writes_nothing(tmp_path, monkeypatch):
    t, h = _cli_files(tmp_path, held_ticker="ZZZ")
    monkeypatch.setattr(
        rv, "_download_closes", lambda tk, p: _fake_closes([x for x in tk if x != "ZZZ"], p)
    )
    stem = tmp_path / "out" / "review"
    rc = rv.main(["--target", str(t), "--holdings", str(h), "--stem", str(stem)])
    assert rc == 1
    assert not (tmp_path / "out" / "review.md").exists()


def _pack(root, date="2026-11-08"):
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
    return tmp_path, root


def _run(tmp_path, t, h, *extra):
    stem = tmp_path / "out" / "review"
    rc = rv.main(["--target", str(t), "--holdings", str(h), "--stem", str(stem), *extra])
    return rc, stem.with_suffix(".md")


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
