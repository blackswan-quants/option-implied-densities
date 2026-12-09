"""Tests for the FRED rate cleaning in oid.data.rates (fake series, no network)."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from oid.data.rates import RATE_COLUMNS, clean_fred_series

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
