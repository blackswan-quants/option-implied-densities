"""Tests for the FRED rate cleaning in oid.data.rates (fake series, no network)."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from oid.data.rates import RATE_COLUMNS, clean_fred_series, load_rates, rate_at

NY = ZoneInfo("America/New_York")

# newer FRED format: empty cell for a holiday; older format: "."
NEW_CSV = """observation_date,DGS1MO
2024-07-03,5.48
2024-07-04,
2024-07-05,5.50
"""
OLD_CSV = """DATE,DGS1MO
2024-07-05,5.50
2024-07-04,.
2024-07-03,5.48
"""


def _read(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text))


@pytest.mark.parametrize("text", [NEW_CSV, OLD_CSV])
def test_holidays_dropped_and_sorted(text: str) -> None:
    rates = clean_fred_series(_read(text))

    assert list(rates.columns) == RATE_COLUMNS
    assert rates["date"].tolist() == list(pd.to_datetime(["2024-07-03", "2024-07-05"]))
    assert rates["rate"].notna().all()


def test_percent_converted_to_continuous_rate() -> None:
    rates = clean_fred_series(_read(NEW_CSV))

    np.testing.assert_allclose(rates["rate"], np.log([1.0548, 1.0550]))
    # continuous rate is a bit below the simple yield
    assert (rates["rate"] < [0.0548, 0.0550]).all()


def test_zero_yield_gives_zero_rate() -> None:
    rates = clean_fred_series(_read("DATE,DGS1MO\n2021-03-01,0.00\n"))
    assert rates["rate"].iloc[0] == 0.0


def test_other_series_id() -> None:
    rates = clean_fred_series(_read("DATE,DGS3MO\n2024-07-03,5.40\n"), "DGS3MO")
    assert rates["rate"].iloc[0] == pytest.approx(np.log(1.054))


def test_missing_column_raises() -> None:
    with pytest.raises(ValueError, match="DGS1MO"):
        clean_fred_series(_read("DATE,DGS3MO\n2024-07-03,5.40\n"))


def test_duplicated_dates_raise() -> None:
    with pytest.raises(ValueError, match="duplicated"):
        clean_fred_series(_read("DATE,DGS1MO\n2024-07-03,5.4\n2024-07-03,5.5\n"))


def test_all_missing_raises() -> None:
    with pytest.raises(ValueError, match="no valid values"):
        clean_fred_series(_read("DATE,DGS1MO\n2024-07-04,.\n"))


# ---------- load_rates / rate_at ----------

# Fri 2024-08-30, Mon 2024-09-02 is Labor Day (no value), Tue 2024-09-03
RATES = pd.Series(
    [0.050, 0.051, 0.052],
    index=pd.to_datetime(["2024-08-29", "2024-08-30", "2024-09-03"]),
    name="rate",
)


def test_load_rates_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "DGS1MO.csv"
    clean_fred_series(_read(OLD_CSV)).to_csv(path, index=False)
    rates = load_rates(path)

    assert isinstance(rates.index, pd.DatetimeIndex)
    assert rates.index.is_monotonic_increasing
    assert rates.iloc[0] == pytest.approx(np.log(1.0548))


def test_load_rates_missing_column_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("date,value\n2024-07-03,0.05\n")
    with pytest.raises(ValueError, match="rate"):
        load_rates(path)


def test_rate_is_previous_day_not_same_day() -> None:
    # Fri 2024-08-30 15:55 ET: the Friday value is not published yet
    as_of = datetime(2024, 8, 30, 15, 55, tzinfo=NY)
    assert rate_at(as_of, RATES) == 0.050


def test_weekend_and_holiday_skipped() -> None:
    # Tue 2024-09-03: Mon is Labor Day, weekend before -> Friday's value
    as_of = datetime(2024, 9, 3, 13, 50, tzinfo=NY)
    assert rate_at(as_of, RATES) == 0.051


def test_day_is_new_york_date_not_utc() -> None:
    # 2024-09-04 01:00 UTC is still 2024-09-03 in New York -> Friday's value
    as_of = datetime(2024, 9, 4, 1, 0, tzinfo=UTC)
    assert rate_at(as_of, RATES) == 0.051
    # 2024-09-04 13:00 UTC is 2024-09-04 in New York -> Tuesday's value
    assert rate_at(datetime(2024, 9, 4, 13, 0, tzinfo=UTC), RATES) == 0.052


def test_no_rate_before_raises() -> None:
    with pytest.raises(ValueError, match="no rate before"):
        rate_at(datetime(2024, 8, 29, 15, 0, tzinfo=NY), RATES)


def test_stale_rate_raises() -> None:
    # 2024-09-10 is 7 days after the last value
    as_of = datetime(2024, 9, 10, 15, 0, tzinfo=NY)
    with pytest.raises(ValueError, match="7 days old"):
        rate_at(as_of, RATES)
    assert rate_at(as_of, RATES, max_stale_days=7) == 0.052


def test_naive_as_of_raises() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        rate_at(datetime(2024, 9, 3, 15, 0), RATES)
