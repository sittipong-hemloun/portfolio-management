"""Retry yfinance calls that Yahoo rate-limits (HTTP 429). Plumbing only.

A brief makes ~1,400 Yahoo calls (holdings, .info, analyst estimates per
holding). Yahoo answers bursts with 429; without a retry each one silently
dropped a holding (2026-10-05: 24 holdings and 4 funds' holdings lists).

Two shapes of failure:
  - yfinance raises YFRateLimitError (.info, analyst estimates) -> retried;
  - yfinance logs the error and returns None (funds_data.top_holdings) -> pass
    `retry_if=lambda r: r is None`. A fund with no holdings returns an EMPTY
    frame, so it is not retried.
Waits double each time: backoff, 2x, 4x ... (run.yaml `yahoo_retry`).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

from yfinance.exceptions import YFRateLimitError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
from etf_universe import RUN_CONFIG  # noqa: E402

_CFG = RUN_CONFIG.get("yahoo_retry", {})
ATTEMPTS: int = int(_CFG.get("attempts", 4))
BACKOFF: float = float(_CFG.get("backoff_seconds", 5))

_sleep = time.sleep  # tests replace this


def call[T](
    fn: Callable[[], T],
    *,
    attempts: int | None = None,
    backoff: float | None = None,
    retry_if: Callable[[T], bool] | None = None,
) -> T:
    """Run `fn`, retrying on YFRateLimitError or when `retry_if(result)` is true.

    Other exceptions propagate at once. After the last attempt the rate-limit
    error is re-raised, or the last result returned.
    """
    attempts = ATTEMPTS if attempts is None else attempts
    wait = BACKOFF if backoff is None else backoff
    attempts = max(attempts, 1)
    for i in range(attempts):
        last = i == attempts - 1
        try:
            result = fn()
        except YFRateLimitError:
            if last:
                raise
        else:
            if retry_if is None or not retry_if(result) or last:
                return result
        _sleep(wait)
        wait *= 2
    raise AssertionError("unreachable")
