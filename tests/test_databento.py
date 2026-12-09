"""Tests for the Databento adapter in oid.data.databento.

Every test uses a small synthetic file written to tmp_path, never real data
(OPRA licence).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from oid.data.chain import time_to_expiry
from oid.data.databento import (
    expiry_from_raw,
    load_event_chain,
    read_raw_chain,
    snapshot_chain,
)
from oid.types import CHAIN_COLUMNS

NY = ZoneInfo("America/New_York")
EVENT_ID = "FOMC_2024-07-31"
# FOMC window 13:50-13:59 ET = 17:50-17:59 UTC; three bars are enough
BARS = pd.to_datetime(
    ["2024-07-31 17:50", "2024-07-31 17:51", "2024-07-31 17:52"], utc=True
)
EXPIRATION = pd.Timestamp("2024-07-31", tz="UTC")  # date-only convention


def _raw_chain() -> pd.DataFrame:
    """Return a raw chain like download_events.py saves.

    Contracts (id: strike, class):
      1: 5000 C, quoted every bar
      2: 5000 P, quoted every bar, NaN bid in the last bar
      3: 5100 C, quoted only in the first bar (skips minutes)
      4: 5100 P, appears only in the last bar
    Extra columns of the real files are included and must be ignored.
    """
    rows = [
        # ts, id, bid, ask, strike, class
        (BARS[0], 1, 10.0, 11.0, 5000.0, "C"),
        (BARS[0], 2, 8.0, 9.0, 5000.0, "P"),
        (BARS[0], 3, 2.0, 2.5, 5100.0, "C"),
        (BARS[1], 1, 12.0, 13.0, 5000.0, "C"),
        (BARS[1], 2, 7.0, 8.0, 5000.0, "P"),
        (BARS[2], 1, 14.0, 15.0, 5000.0, "C"),
        (BARS[2], 2, np.nan, 0.05, 5000.0, "P"),
        (BARS[2], 4, 50.0, 51.0, 5100.0, "P"),
    ]
    raw = pd.DataFrame(
        rows,
        columns=[
            "ts_recv",
            "instrument_id",
            "bid_px_00",
            "ask_px_00",
            "strike_price",
            "instrument_class",
        ],
    )
    raw["expiration"] = EXPIRATION
    raw["raw_symbol"] = "SPXW"
    raw["event_id"] = EVENT_ID
    # file order is not time order
    return raw.iloc[::-1].reset_index(drop=True)


@pytest.fixture
def chains_dir(tmp_path: Path) -> Path:
    _raw_chain().to_parquet(tmp_path / f"{EVENT_ID}.parquet", index=False)
    return tmp_path


def _quote(chain: pd.DataFrame, strike: float, option_type: str) -> pd.Series:
    row = chain[(chain["strike"] == strike) & (chain["option_type"] == option_type)]
    assert len(row) == 1
    return row.iloc[0]


# ---------- load_event_chain ----------


def test_load_returns_pipeline_chain(chains_dir: Path) -> None:
    snap = load_event_chain(EVENT_ID, chains_dir)

    assert list(snap.chain.columns) == CHAIN_COLUMNS
    assert len(snap.chain) == 4
    assert snap.chain["strike"].dtype == np.float64
    assert set(snap.chain["option_type"]) == {"C", "P"}
    assert snap.as_of == BARS[2].to_pydatetime()
    assert snap.expiry == datetime(2024, 7, 31, 16, 0, tzinfo=NY)
    # 13:59 ... 16:00 ET: T works directly on the output
    assert time_to_expiry(snap.as_of, snap.expiry) > 0


def test_load_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_event_chain(EVENT_ID, tmp_path)


# ---------- snapshot_chain ----------


def test_default_snapshot_is_last_bar() -> None:
    chain, as_of = snapshot_chain(_raw_chain())

    assert as_of == BARS[2].to_pydatetime()
    assert _quote(chain, 5000.0, "C")["bid"] == 14.0
    # contract 3 has no quote after the first bar: its last quote is used
    assert _quote(chain, 5100.0, "C")["bid"] == 2.0


def test_missing_bid_becomes_zero() -> None:
    chain, _ = snapshot_chain(_raw_chain())
    put = _quote(chain, 5000.0, "P")

    assert put["bid"] == 0.0
    assert put["ask"] == 0.05
    assert put["mid"] == pytest.approx(0.025)


def test_snapshot_at_chosen_minute() -> None:
    as_of = datetime(2024, 7, 31, 13, 51, tzinfo=NY)
    chain, snap_time = snapshot_chain(_raw_chain(), as_of)

    assert snap_time == as_of
    assert snap_time.tzinfo is not None
    assert _quote(chain, 5000.0, "C")["bid"] == 12.0
    # bid and ask from the same bar
    assert _quote(chain, 5000.0, "P")[["bid", "ask"]].tolist() == [7.0, 8.0]
    # contract 4 is quoted only later
    assert len(chain) == 3


def test_snapshot_between_bars_uses_previous_bar() -> None:
    as_of = datetime(2024, 7, 31, 17, 51, 30, tzinfo=UTC)
    chain, snap_time = snapshot_chain(_raw_chain(), as_of)

    assert snap_time == BARS[1].to_pydatetime()
    assert _quote(chain, 5000.0, "C")["bid"] == 12.0


def test_chain_is_sorted_and_mid_is_average() -> None:
    chain, _ = snapshot_chain(_raw_chain())

    expected = chain.sort_values(["option_type", "strike"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(chain, expected)
    np.testing.assert_allclose(chain["mid"], (chain["bid"] + chain["ask"]) / 2)


@pytest.mark.parametrize(
    "as_of",
    [
        datetime(2024, 7, 31, 13, 49, tzinfo=NY),  # before the window
        datetime(2024, 7, 31, 14, 0, tzinfo=NY),  # after the window
    ],
)
def test_as_of_outside_window_raises(as_of: datetime) -> None:
    with pytest.raises(ValueError, match="outside the window"):
        snapshot_chain(_raw_chain(), as_of)


def test_naive_as_of_raises() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        snapshot_chain(_raw_chain(), datetime(2024, 7, 31, 17, 51))


# ---------- expiry_from_raw ----------


def test_expiry_from_real_timestamp() -> None:
    # a non-midnight UTC time is read as New York time:
    # 2024-08-01 03:00 UTC = 2024-07-31 23:00 ET
    raw = pd.DataFrame({"expiration": [pd.Timestamp("2024-08-01 03:00", tz="UTC")]})
    assert expiry_from_raw(raw) == datetime(2024, 7, 31, 16, 0, tzinfo=NY)


def test_two_expiries_raise() -> None:
    raw = pd.DataFrame(
        {"expiration": pd.to_datetime(["2024-07-31", "2024-08-01"], utc=True)}
    )
    with pytest.raises(ValueError, match="one expiry"):
        expiry_from_raw(raw)


# ---------- read_raw_chain ----------


def test_read_raw_chain_rejects_missing_columns(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    _raw_chain().drop(columns="bid_px_00").to_parquet(path, index=False)

    with pytest.raises(ValueError, match="bid_px_00"):
        read_raw_chain(path)
