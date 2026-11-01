"""pandera schemas for the frames this toolkit produces and consumes.

Purpose: fail loudly the moment yfinance changes shape (renamed columns, a
trailing all-NaN row, a flat frame where a MultiIndex was expected) instead of
letting a corrupt frame flow into the fact table. Schemas are permissive about
*extra* columns (`strict=False`) and coerce dtypes; they assert the invariants
that actually matter.
"""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema

# ---- raw OHLC(V) frame for one ticker, as returned by yfinance --------------
OHLCV_SCHEMA = DataFrameSchema(
    {
        "Open": Column(float, nullable=True),
        "High": Column(float, nullable=True),
        "Low": Column(float, nullable=True),
        "Close": Column(float, Check.gt(0), nullable=False),
        "Volume": Column(float, Check.ge(0), nullable=True, required=False),
    },
    strict=False,
    coerce=True,
    name="OHLCV",
)


# ---- the collected fact table (index = ticker) -----------------------------
_pct = Check.in_range(-0.999, 50.0, include_min=True, include_max=True)

ETF_FACTS_SCHEMA = DataFrameSchema(
    {
        "quote_date": Column(str, nullable=True),
        "close": Column(float, Check.gt(0), nullable=True),
        "ret_1m": Column(float, _pct, nullable=True, required=False),
        "ret_3m": Column(float, _pct, nullable=True, required=False),
        "ret_6m": Column(float, _pct, nullable=True, required=False),
        "ret_12m": Column(float, _pct, nullable=True, required=False),
        "ret_12_1": Column(float, _pct, nullable=True, required=False),
        "fip_id_12_1": Column(float, Check.in_range(-1.0, 1.0), nullable=True, required=False),
        "nearest_fund_corr_1y": Column(
            float, Check.in_range(-1.0, 1.0), nullable=True, required=False
        ),
        "rsi14": Column(float, Check.in_range(0, 100), nullable=True, required=False),
        "ann_vol_1y": Column(float, Check.ge(0), nullable=True, required=False),
        "max_dd_1y": Column(float, Check.le(0), nullable=True, required=False),
        "sma50_above_sma200": Column(bool, nullable=True, required=False),
        "rrg_ratio": Column(float, nullable=True, required=False),
        "rrg_momentum": Column(float, nullable=True, required=False),
        "avg_dollar_vol_20d": Column(float, Check.ge(0), nullable=True, required=False),
        "vol_ratio_21_252": Column(float, Check.ge(0), nullable=True, required=False),
        "cmf10": Column(float, Check.in_range(-1.0, 1.0), nullable=True, required=False),
        "cmf20": Column(float, Check.in_range(-1.0, 1.0), nullable=True, required=False),
        "cmf60": Column(float, Check.in_range(-1.0, 1.0), nullable=True, required=False),
        "cmf_delta_10_60": Column(float, Check.in_range(-2.0, 2.0), nullable=True, required=False),
        "beta_tnx_1y": Column(float, nullable=True, required=False),
        "beta_dxy_1y": Column(float, nullable=True, required=False),
        "beta_wti_1y": Column(float, nullable=True, required=False),
        "macro_r2_1y": Column(float, Check.in_range(0.0, 1.0), nullable=True, required=False),
    },
    strict=False,
    coerce=True,
    name="etf_facts",
    unique_column_names=True,
)


def validate_ohlcv(df):
    """Raise pa.errors.SchemaError if the OHLC frame is malformed."""
    return OHLCV_SCHEMA.validate(df, lazy=True)


def validate_etf_facts(df):
    return ETF_FACTS_SCHEMA.validate(df, lazy=True)
