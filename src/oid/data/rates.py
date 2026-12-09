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

``load_rates`` reads the cleaned file back and ``rate_at`` picks the rate to
use for a snapshot.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

RATE_COLUMNS = ["date", "rate"]
NY = ZoneInfo("America/New_York")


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


def load_rates(path: Path) -> pd.Series:
    """Read a cleaned rate file written by ``scripts/download_rates.py``.

    Parameters
    ----------
    path : Path
        CSV with columns RATE_COLUMNS, e.g. ``data/rates/DGS1MO.csv``.

    Returns
    -------
    pd.Series
        Continuously compounded rate indexed by date (DatetimeIndex, no time
        zone), sorted.

    Raises
    ------
    ValueError
        If a column of RATE_COLUMNS is missing.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    missing = [c for c in RATE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")

    return df.set_index("date")["rate"].sort_index()


def rate_at(as_of: datetime, rates: pd.Series, max_stale_days: int = 5) -> float:
    """Return the rate known at as_of: the last one dated before as_of's day.

    FRED publishes the yield of a day only after the close, so the rate of the
    New York calendar day of as_of itself is not used (no look-ahead). Days
    without a value (weekends, bond market holidays) are skipped.

    Parameters
    ----------
    as_of : datetime
        Snapshot time, timezone-aware.
    rates : pd.Series
        Rates indexed by date, as returned by ``load_rates``.
    max_stale_days : int
        Maximum calendar days between the rate's date and as_of's day. With
        the default 5 a Friday rate is still valid on the Tuesday after a
        Monday holiday.

    Returns
    -------
    float
        Annual continuously compounded rate.

    Raises
    ------
    ValueError
        If as_of is naive, if no rate is dated before as_of's day or if the
        last one is older than max_stale_days.
    """
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")

    day = pd.Timestamp(as_of.astimezone(NY).date())
    before = rates[rates.index < day].dropna()
    if before.empty:
        raise ValueError(f"no rate before {day.date()}")

    last_date = before.index[-1]
    stale = (day - last_date).days
    if stale > max_stale_days:
        raise ValueError(
            f"last rate before {day.date()} is from {last_date.date()}, "
            f"{stale} days old (max {max_stale_days}): update data/rates/"
        )

    return float(before.iloc[-1])
