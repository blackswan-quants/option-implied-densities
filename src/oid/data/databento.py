"""Adapter from the downloaded Databento files to the pipeline chain format.

``scripts/download_events.py`` saves one Parquet file per event in
``data/chains/{event_id}.parquet``: Databento OPRA ``cbbo-1m`` bars (one row
per contract per minute, observation window only) joined with the
``definition`` records, event expiry only. The window is already cut there
(FOMC 13:50-13:59 ET, CPI / NFP 15:45-15:55 ET of the previous trading day).

This module turns one of those files into a snapshot: the chain in the format
``oid.types.CHAIN_COLUMNS`` plus ``as_of`` and ``expiry``, ready for
``time_to_expiry`` and ``run_pipeline``.

Snapshot rule (same as ``scripts/merge_chain.py``): for every contract take
its last bar at or before ``as_of``, because from 2025 on some contracts skip
minutes. A missing bid (0 in older files, NaN in newer ones) is stored as 0.0.
No quote is dropped here: filtering is the job of ``clean_chain``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from oid.types import CHAIN_COLUMNS

NY = ZoneInfo("America/New_York")
SETTLEMENT_TIME = time(16, 0)  # SPXW are PM-settled
RAW_COLUMNS = [
    "ts_recv",
    "instrument_id",
    "bid_px_00",
    "ask_px_00",
    "strike_price",
    "instrument_class",
    "expiration",
]


@dataclass(frozen=True)
class ChainSnapshot:
    """One chain at one time, the input of ``run_pipeline``.

    Attributes
    ----------
    chain : pd.DataFrame
        Quotes with columns CHAIN_COLUMNS, sorted by option_type and strike.
    as_of : datetime
        Time of the snapshot bar, timezone-aware (UTC).
    expiry : datetime
        Settlement time, 16:00 New York on the expiry date, timezone-aware.
    """

    chain: pd.DataFrame
    as_of: datetime
    expiry: datetime


def read_raw_chain(path: Path) -> pd.DataFrame:
    """Read a raw event chain saved by ``download_events.py``.

    Parameters
    ----------
    path : Path
        Parquet file, e.g. ``data/chains/FOMC_2024-07-31.parquet``.

    Returns
    -------
    pd.DataFrame
        The columns RAW_COLUMNS, one row per contract per minute.

    Raises
    ------
    ValueError
        If a column of RAW_COLUMNS is missing or the file is empty.
    """
    raw = pd.read_parquet(path)
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")
    if raw.empty:
        raise ValueError(f"{path.name}: no rows")

    return raw[RAW_COLUMNS]


def expiry_from_raw(raw: pd.DataFrame) -> datetime:
    """Return the settlement time of the (single) expiry in a raw chain.

    Databento stores ``expiration`` in UTC. Exactly 00:00 UTC is a date-only
    convention (the UTC date is the expiry date); any other time is converted
    to New York first, as in ``download_events.py``.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw chain with an ``expiration`` column (tz-aware, UTC).

    Returns
    -------
    datetime
        16:00 New York on the expiry date, timezone-aware.

    Raises
    ------
    ValueError
        If the chain contains more than one expiry date.
    """
    ts = pd.DatetimeIndex(raw["expiration"].unique())
    if ts.tz is None:
        raise ValueError("expiration must be timezone-aware")

    ts = ts.tz_convert("UTC")
    midnight = (ts.hour == 0) & (ts.minute == 0) & (ts.second == 0)
    dates = set(ts[midnight].date) | set(ts[~midnight].tz_convert(NY).date)
    if len(dates) != 1:
        raise ValueError(f"expected one expiry date, found {sorted(dates)}")

    return datetime.combine(dates.pop(), SETTLEMENT_TIME, tzinfo=NY)


def snapshot_chain(
    raw: pd.DataFrame,
    as_of: datetime | None = None,
) -> tuple[pd.DataFrame, datetime]:
    """Build the chain from the last bar of each contract at or before as_of.

    Parameters
    ----------
    raw : pd.DataFrame
        Raw chain with columns RAW_COLUMNS.
    as_of : datetime or None
        Snapshot time, timezone-aware, inside the window. None means the
        last bar of the window.

    Returns
    -------
    chain : pd.DataFrame
        One row per contract with columns CHAIN_COLUMNS, sorted by
        option_type and strike. Missing bids are 0.0, missing asks stay NaN.
    as_of : datetime
        Time of the snapshot bar (UTC). It equals the input as_of when that
        falls exactly on a bar.

    Raises
    ------
    ValueError
        If as_of is naive or outside the window.
    """
    ts = raw["ts_recv"]
    first, last = ts.min(), ts.max()
    if as_of is None:
        snap = last
    else:
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        snap = pd.Timestamp(as_of)
        if not first <= snap <= last:
            raise ValueError(f"as_of {snap} outside the window {first} - {last}")

    window = raw[ts <= snap]
    snap_time = window["ts_recv"].max().tz_convert("UTC").to_pydatetime()
    # whole last row of each contract: bid and ask come from the same bar
    quotes = window.sort_values("ts_recv").groupby("instrument_id").tail(1)
    quotes = quotes[quotes["instrument_class"].isin(["C", "P"])]

    bid = quotes["bid_px_00"].fillna(0.0).to_numpy(dtype=np.float64)
    ask = quotes["ask_px_00"].to_numpy(dtype=np.float64)
    chain = pd.DataFrame(
        {
            "strike": quotes["strike_price"].to_numpy(dtype=np.float64),
            "option_type": quotes["instrument_class"].to_numpy(dtype=str),
            "bid": bid,
            "ask": ask,
            "mid": (bid + ask) / 2,
        },
        columns=CHAIN_COLUMNS,
    )
    chain = chain.sort_values(["option_type", "strike"]).reset_index(drop=True)

    return chain, snap_time


def load_event_chain(
    event_id: str,
    chains_dir: Path,
    as_of: datetime | None = None,
) -> ChainSnapshot:
    """Load the chain of one event, ready for the pipeline.

    Parameters
    ----------
    event_id : str
        Event id from ``data/events.csv``, e.g. ``"FOMC_2024-07-31"``.
    chains_dir : Path
        Folder with the downloaded files, usually ``data/chains``.
    as_of : datetime or None
        Snapshot time, timezone-aware. None means the last bar of the
        window (13:59 ET for FOMC, 15:55 ET for CPI / NFP).

    Returns
    -------
    ChainSnapshot
        Chain, snapshot time and expiry.
    """
    raw = read_raw_chain(chains_dir / f"{event_id}.parquet")
    chain, snap_time = snapshot_chain(raw, as_of)

    return ChainSnapshot(chain=chain, as_of=snap_time, expiry=expiry_from_raw(raw))
