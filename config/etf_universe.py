"""Loader for the editable watchlist + run parameters.

The data lives in plain YAML you own and edit without touching Python:
  config/watchlist.yaml   — the ETF list + your editorial tags
  config/run.yaml         — periods, windows, benchmarks, macro proxies, cache TTL

This module just reads those files and exposes them under stable names so the
rest of the code (and older imports) keep working:
  ETF_UNIVERSE, universe_tickers(), universe_frame(), BENCHMARKS, MACRO_PROXIES,
  RUN_CONFIG, load_run_config(), LETF_WINDOWS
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
        lev = r.get("leverage")
        under = r.get("underlying")
        out.append(
            {
                "ticker": t,
                "name": r.get("name", ""),
                "sub_sector": r.get("sub_sector", ""),
                "group": r.get("group", ""),
                "benchmark": str(r.get("benchmark", "SPY")).strip().upper(),
                # daily-reset leveraged / inverse funds only: multiple and what it tracks
                "leverage": float(lev) if lev is not None else None,
                "underlying": str(under).strip().upper() if under else None,
            }
        )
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
    cfg.setdefault("macro_factors", {"tnx": "^TNX", "dxy": "DX-Y.NYB", "wti": "CL=F"})
    cfg.setdefault("cmf_windows", [10, 20, 60])
    cfg.setdefault("fred_series", {})
    cfg.setdefault("letf_windows", {"3m": 63, "12m": 252})
    return cfg


# ---- stable module-level names (evaluated once at import) --------------------
ETF_UNIVERSE: list[dict] = load_watchlist()
RUN_CONFIG: dict = load_run_config()
BENCHMARKS: list[str] = list(RUN_CONFIG["benchmarks"])
MACRO_PROXIES: dict[str, str] = dict(RUN_CONFIG["macro_proxies"])
MACRO_FACTORS: dict[str, str] = dict(RUN_CONFIG.get("macro_factors", {}))
MACRO_FACTOR_DIFF: tuple[str, ...] = tuple(RUN_CONFIG.get("macro_factor_diff", []))
FRED_SERIES: dict[str, str] = dict(RUN_CONFIG.get("fred_series", {}))
FRED_RELEASE_LAG: dict[str, int] = dict(RUN_CONFIG.get("fred_release_lag_bdays", {}))
CMF_WINDOWS: tuple[int, ...] = tuple(RUN_CONFIG.get("cmf_windows", [10, 20, 60]))
LETF_WINDOWS: dict[str, int] = dict(RUN_CONFIG["letf_windows"])


def universe_tickers() -> list[str]:
    return [r["ticker"] for r in ETF_UNIVERSE]


def universe_frame():
    import pandas as pd

    return pd.DataFrame(ETF_UNIVERSE).drop_duplicates("ticker").set_index("ticker")
