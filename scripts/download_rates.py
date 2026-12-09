"""Download the FRED DGS1MO series and save it raw and cleaned in data/rates/.

DGS1MO is the 1-month constant maturity Treasury yield, in percent, daily.
FRED serves it as a CSV with no API key. Two files are written:
  - data/rates/DGS1MO_raw.csv : exactly as downloaded
  - data/rates/DGS1MO.csv     : columns date, rate (continuously compounded,
                                0.05 = 5%), see oid.data.rates.clean_fred_series

Both are overwritten at every run: FRED revises nothing old, it only adds days.

Usage (from the repo root):
  uv run python scripts/download_rates.py
  # different start date (default 2022-05-01, one month before the first event)
  uv run python scripts/download_rates.py 2021-01-01
"""

import sys
from pathlib import Path

import pandas as pd

from oid.data.rates import clean_fred_series

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "rates"
SERIES_ID = "DGS1MO"
DEFAULT_START = "2022-05-01"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}&cosd={start}"


def main(start: str = DEFAULT_START) -> None:
    """Download, clean and save the series from `start` (YYYY-MM-DD) to today."""
    raw = pd.read_csv(URL.format(series=SERIES_ID, start=start))
    rates = clean_fred_series(raw, SERIES_ID)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw.to_csv(OUT_DIR / f"{SERIES_ID}_raw.csv", index=False)
    rates.to_csv(OUT_DIR / f"{SERIES_ID}.csv", index=False, date_format="%Y-%m-%d")

    first, last = rates["date"].min().date(), rates["date"].max().date()
    n_missing = len(raw) - len(rates)
    print(f"{SERIES_ID}: {len(rates)} days from {first} to {last}")
    print(f"  {n_missing} missing values dropped (holidays)")
    print(f"  saved in {OUT_DIR}/")


if __name__ == "__main__":
    main(*sys.argv[1:2])
