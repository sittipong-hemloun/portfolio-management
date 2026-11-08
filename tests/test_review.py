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
