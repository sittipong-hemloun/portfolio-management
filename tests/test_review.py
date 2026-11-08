from __future__ import annotations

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
