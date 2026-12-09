"""Risk-free rate from FRED: cleaning and conversion of a daily yield series.

The source is FRED DGS1MO, the 1-month constant maturity Treasury yield, in
percent, one row per business day (downloaded by ``scripts/download_rates.py``).
The pipeline wants r, the annual continuously compounded rate, so that
D = exp(-r * T) (see ``oid.interface``).

Steps:

1. missing values (``"."`` in older files, empty in newer ones, e.g. bond
   market holidays) are dropped;
2. percent -> decimal, y = value / 100;
3. continuous compounding, r = ln(1 + y).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RATE_COLUMNS = ["date", "rate"]


def clean_fred_series(raw: pd.DataFrame, series_id: str = "DGS1MO") -> pd.DataFrame:
    """Turn a FRED CSV (date, yield in percent) into continuous rates.

    Parameters
    ----------
    raw : pd.DataFrame
        FRED CSV as read by ``pd.read_csv``: first column the date
        (``observation_date`` or ``DATE``), plus a column named series_id
        with the yield in percent.
    series_id : str
        Name of the value column.

    Returns
    -------
    pd.DataFrame
        Columns RATE_COLUMNS: date (datetime64, no time zone) and rate
        (float, continuously compounded, 0.05 = 5%), sorted by date, one
        row per date, no missing values.

    Raises
    ------
    ValueError
        If series_id is not a column, a date appears twice or no value is
        left after cleaning.
    """
    if series_id not in raw.columns:
        raise ValueError(f"column {series_id!r} not found in {list(raw.columns)}")

    dates = pd.to_datetime(raw.iloc[:, 0])
    if dates.duplicated().any():
        raise ValueError("duplicated dates in the series")

    # "." or empty -> NaN
    pct = pd.to_numeric(raw[series_id], errors="coerce")
    out = pd.DataFrame(
        {"date": dates, "rate": np.log1p(pct / 100)}, columns=RATE_COLUMNS
    )
    out = out.dropna(subset=["rate"])
    if out.empty:
        raise ValueError(f"no valid values in {series_id}")

    return out.sort_values("date").reset_index(drop=True)
