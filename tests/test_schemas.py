"""pandera schemas must accept good frames and reject the known failure modes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandera.errors import SchemaErrors

import schemas


def _ohlcv(n=30):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    base = np.linspace(100, 120, n)
    return pd.DataFrame(
        {"Open": base, "High": base + 1, "Low": base - 1, "Close": base, "Volume": 1e6},
        index=idx,
    )


def test_ohlcv_accepts_valid_frame():
    schemas.validate_ohlcv(_ohlcv())


def test_ohlcv_rejects_nan_close():
    df = _ohlcv()
    df.iloc[-1, df.columns.get_loc("Close")] = np.nan
    with pytest.raises(SchemaErrors):
        schemas.validate_ohlcv(df)


def test_ohlcv_rejects_nonpositive_close():
    df = _ohlcv()
    df.iloc[0, df.columns.get_loc("Close")] = -5.0
    with pytest.raises(SchemaErrors):
        schemas.validate_ohlcv(df)


def test_etf_facts_accepts_minimal_frame():
    df = pd.DataFrame(
        {
            "quote_date": ["2026-08-27"],
            "close": [42.0],
            "rsi14": [55.0],
            "ret_3m": [0.12],
            "max_dd_1y": [-0.2],
        },
        index=pd.Index(["URA"], name="ticker"),
    )
    schemas.validate_etf_facts(df)


def test_etf_facts_rejects_rsi_out_of_range():
    df = pd.DataFrame(
        {"quote_date": ["2026-08-27"], "close": [42.0], "rsi14": [155.0]},
        index=pd.Index(["URA"], name="ticker"),
    )
    with pytest.raises(SchemaErrors):
        schemas.validate_etf_facts(df)
