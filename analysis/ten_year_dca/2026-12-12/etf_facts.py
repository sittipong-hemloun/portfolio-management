"""Facts per candidate ETF from one evidence pack (no ranking, no score).

Usage: .venv/bin/python analysis/ten_year_dca/2026-12-12/etf_facts.py analysis/runs/<date>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

TICKERS = ("DRAM", "SMH", "SOXX", "SOXQ", "XSD", "IGV")
FACT_COLS = ("quote_date", "close", "aum", "expense_ratio")
FUND_COLS = (
    "weight_covered",
    "rev_growth_lookthru",
    "rev_growth_lookthru_cov",
    "earnings_growth_lookthru",
    "earnings_growth_lookthru_cov",
    "est_rev_growth_1y_lookthru",
    "est_rev_growth_1y_lookthru_cov",
    "fwd_pe_wt",
    "fwd_pe_med",
)


def main(pack: Path) -> None:
    meta = json.loads((pack / "run_meta.json").read_text())
    print(
        f"pack {pack.name}: as_of {meta.get('as_of')}, git_dirty {meta.get('git_dirty')}, "
        f"holdings_without_data_share {meta.get('holdings_without_data_share')}, "
        f"dropped_unfinished_bar {meta.get('dropped_unfinished_bar')}"
    )
    facts = pd.read_csv(pack / "facts.csv").set_index("ticker")
    fund = pd.read_csv(pack / "fundamentals.csv")
    fund = fund.set_index(fund.columns[0])
    cons = pd.read_csv(pack / "constituents.csv")
    wcol = "weight"
    fcol = "etf"
    rows = []
    for t in TICKERS:
        if t not in facts.index:
            continue
        r = {"ticker": t, **{c: facts.at[t, c] for c in FACT_COLS if c in facts.columns}}
        r.update({c: fund.at[t, c] for c in FUND_COLS if t in fund.index and c in fund.columns})
        w = cons.loc[cons[fcol] == t, wcol].astype(float).sort_values(ascending=False)
        r["n_holdings_read"] = len(w)
        r["top10_weight"] = float(w.head(10).sum())
        rows.append(r)
    print(pd.DataFrame(rows).set_index("ticker").T.to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
