"""Idea 000: Canonical QQQ 100% Baseline Reference.

Every Beat-QQQ Research Lab experiment is measured against this exact benchmark under
identical lump+DCA cash flows, trading friction, and horizons. Serves as a minimal plugin
example showing the required `IDEA` and `target_weights(panel, t)` interface.
"""

from __future__ import annotations

from collections.abc import Mapping

from lab.engine import IdeaSpec, LabPanel

IDEA = IdeaSpec(
    id="000",
    slug="qqq_baseline",
    title="Canonical QQQ 100% Baseline Reference",
    channel="other",
    hypothesis="Benchmark yardstick: buy and hold 100% QQQ (E1=0, E2=-0.50 by definition).",
    tickers=("QQQ",),
    hindsight=False,
    rebalance_mode="cashflow",
    cost_bps=15.0,
    invalidation="Reference only (no verdict).",
    trials_count=0,
)


def target_weights(panel: LabPanel, t: int) -> Mapping[str, float]:
    """Always allocate 100% to QQQ."""
    _ = panel, t
    return {"QQQ": 1.0}
