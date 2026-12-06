"""Beat-QQQ Research Lab: pluggable experiment engine, zero-look-ahead guard, and ledger.

Provides one canonical yardstick (QQQ benchmark, 20:80 lump+DCA & 100:0 lump sum, 36/60/84m
horizons with Year-7 flexible exit, 15 bp/side friction, FRED DFF cash/borrow, true TWR DD,
behavioral abandonment, THB DEXTHUS sensitivity, and cumulative multiple-testing ledger) so
any new Beat-QQQ idea across all 5 channels can be tested cleanly in one file.

Facts, diagnostics, and pre-registered stage verdicts only — never ranks today's funds or
invents target weights.
"""

from __future__ import annotations

from lab.engine import (
    CHANNELS,
    DEFAULT_COST_BPS,
    DEFAULT_HORIZONS,
    DEFAULT_RATIOS,
    VERDICTS,
    EvaluationResult,
    IdeaSpec,
    LabPanel,
    LookAheadError,
    SyntheticLeg,
    build_lab_panel,
    build_synthetic_leveraged,
    evaluate_idea,
    format_idea_report_md,
    verify_zero_lookahead,
)
from lab.registry import (
    IDEAS_DIR,
    LEDGER_PATH,
    discover_ideas,
    format_leaderboard_md,
    load_idea_module,
    load_ledger,
    scaffold_idea,
    upsert_ledger,
)

__all__ = [
    "CHANNELS",
    "DEFAULT_COST_BPS",
    "DEFAULT_HORIZONS",
    "DEFAULT_RATIOS",
    "IDEAS_DIR",
    "LEDGER_PATH",
    "VERDICTS",
    "EvaluationResult",
    "IdeaSpec",
    "LabPanel",
    "LookAheadError",
    "SyntheticLeg",
    "build_lab_panel",
    "build_synthetic_leveraged",
    "discover_ideas",
    "evaluate_idea",
    "format_idea_report_md",
    "format_leaderboard_md",
    "load_idea_module",
    "load_ledger",
    "scaffold_idea",
    "upsert_ledger",
    "verify_zero_lookahead",
]
