"""Retry of rate-limited yfinance calls (src/yfretry.py). Offline; sleep is stubbed."""

from __future__ import annotations

import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

import yfretry


@pytest.fixture
def waits(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(yfretry, "_sleep", slept.append)
    return slept


def _flaky(results):
    """Callable that raises / returns the next item on each call."""
    it = iter(results)

    def fn():
        r = next(it)
        if isinstance(r, Exception):
            raise r
        return r

    return fn


def test_rate_limited_call_is_retried_with_doubling_waits(waits):
    fn = _flaky([YFRateLimitError(), YFRateLimitError(), 42])
    assert yfretry.call(fn, attempts=4, backoff=5.0) == 42
    assert waits == [5.0, 10.0]


def test_gives_up_after_the_last_attempt_and_reraises(waits):
    fn = _flaky([YFRateLimitError()] * 3)
    with pytest.raises(YFRateLimitError):
        yfretry.call(fn, attempts=3, backoff=1.0)
    assert waits == [1.0, 2.0]


def test_other_errors_are_not_retried(waits):
    fn = _flaky([KeyError("no data"), 42])
    with pytest.raises(KeyError):
        yfretry.call(fn, attempts=4, backoff=1.0)
    assert waits == []


def test_retry_if_repeats_a_result_that_signals_a_swallowed_failure(waits):
    """funds_data.top_holdings is None when yfinance logged and swallowed a 429;
    a fund with no holdings returns an EMPTY frame, which must not be retried."""
    empty = pd.DataFrame()
    fn = _flaky([None, empty])
    assert yfretry.call(fn, attempts=4, backoff=1.0, retry_if=lambda r: r is None) is empty
    assert waits == [1.0]


def test_retry_if_returns_the_last_result_when_attempts_run_out(waits):
    fn = _flaky([None, None])
    assert yfretry.call(fn, attempts=2, backoff=1.0, retry_if=lambda r: r is None) is None


def test_defaults_come_from_run_yaml():
    from etf_universe import RUN_CONFIG

    cfg = RUN_CONFIG["yahoo_retry"]
    assert yfretry.ATTEMPTS == int(cfg["attempts"]) >= 1
    assert yfretry.BACKOFF == float(cfg["backoff_seconds"]) > 0
