"""Chain preparation: time to expiry and quote cleaning.

Chain format: see ``oid.types.CHAIN_COLUMNS``.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd


def time_to_expiry(as_of: datetime, expiry: datetime) -> float:
    """Compute T in years (calendar time) between two tz-aware datetimes.

    Parameters
    ----------
    as_of : datetime
        Snapshot time, timezone-aware.
    expiry : datetime
        Expiry time, timezone-aware.

    Returns
    -------
    float
        Time to expiry in years.

    Raises
    ------
    ValueError
        If a datetime is naive or if expiry <= as_of.
    """
    if as_of.tzinfo is None or expiry.tzinfo is None:
        raise ValueError("datetimes must be timezone-aware")
    
    if expiry <= as_of:
        raise ValueError("expiry must be after as_of")
    
    return (expiry - as_of).total_seconds() / (365 * 24 * 3600)


def clean_chain(
    chain: pd.DataFrame,
    max_rel_spread: float = 0.5,
    min_bid: float = 0.0,
) -> pd.DataFrame:
    """Remove bad quotes from a chain.

    Drops missing or zero bids, ask < bid, spreads wider than
    max_rel_spread * mid and duplicated strikes.

    Parameters
    ----------
    chain : pd.DataFrame
        Raw chain with columns CHAIN_COLUMNS.
    max_rel_spread : float
        Maximum (ask - bid) / mid.
    min_bid : float
        Quotes with bid <= min_bid are dropped.

    Returns
    -------
    pd.DataFrame
        Cleaned chain with the same columns.
    """

    df = chain.dropna(subset=["bid", "ask"])
    df = df[(df["bid"] > min_bid) & (df["ask"] >= df["bid"])]
    df = df[(df["ask"] - df["bid"]) / df["mid"] <= max_rel_spread]
    df = df.drop_duplicates(subset=["strike", "option_type"])
    
    return df.sort_values(["option_type", "strike"]).reset_index(drop=True)

