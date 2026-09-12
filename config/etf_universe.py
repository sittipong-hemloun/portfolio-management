"""Loader for the editable watchlist + run parameters.

The data lives in plain YAML you own and edit without touching Python:
  config/watchlist.yaml   — the ETF list + your editorial tags
  config/run.yaml         — periods, windows, benchmarks, macro proxies, cache TTL

This module just reads those files and exposes them under stable names so the
rest of the code (and older imports) keep working:
  ETF_UNIVERSE, universe_tickers(), universe_frame(), BENCHMARKS, MACRO_PROXIES,
  RUN_CONFIG, load_run_config()
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_CFG_DIR = Path(__file__).resolve().parent
_WATCHLIST_YAML = _CFG_DIR / "watchlist.yaml"
_RUN_YAML = _CFG_DIR / "run.yaml"


@lru_cache(maxsize=1)
def load_watchlist() -> list[dict]:
    data = yaml.safe_load(_WATCHLIST_YAML.read_text())
    rows = data["watchlist"] if isinstance(data, dict) else data
    out, seen = [], set()
    for r in rows:
        t = str(r["ticker"]).strip().upper()
        if not t or t in seen:
            continue
        seen.add(t)
        out.append({
            "ticker": t,
            "name": r.get("name", ""),
            "sub_sector": r.get("sub_sector", ""),
            "group": r.get("group", ""),
            "benchmark": str(r.get("benchmark", "SPY")).strip().upper(),
        })
    return out


@lru_cache(maxsize=1)
def load_run_config() -> dict:
    cfg = yaml.safe_load(_RUN_YAML.read_text()) or {}
    cfg.setdefault("price_period", "3y")
    cfg.setdefault("cache_ttl_hours", 12)
    cfg.setdefault("risk_free_annual", 0.0)
    cfg.setdefault("return_windows", {"1w": 5, "1m": 21, "3m": 63, "6m": 126, "12m": 252})
    cfg.setdefault("rs_windows", {"1m": 21, "3m": 63, "6m": 126, "12m": 252})
    cfg.setdefault("rrg", {"window": 63, "momentum_window": 10})
    cfg.setdefault("benchmarks", ["SPY", "QQQ", "IWM", "RSP"])
    cfg.setdefault("macro_proxies", {})
    return cfg


# ---- stable module-level names (evaluated once at import) --------------------
ETF_UNIVERSE: list[dict] = load_watchlist()
RUN_CONFIG: dict = load_run_config()
BENCHMARKS: list[str] = list(RUN_CONFIG["benchmarks"])
MACRO_PROXIES: dict[str, str] = dict(RUN_CONFIG["macro_proxies"])


def universe_tickers() -> list[str]:
    return [r["ticker"] for r in ETF_UNIVERSE]


def universe_frame():
    import pandas as pd

    return pd.DataFrame(ETF_UNIVERSE).drop_duplicates("ticker").set_index("ticker")
