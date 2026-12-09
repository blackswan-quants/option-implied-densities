"""Forward from put-call parity and ATM quotes."""

from __future__ import annotations

import numpy as np
import pandas as pd

_N_PAIRS = 5
"""Number of call-put pairs closest to the money used for F."""


def implied_forward(chain: pd.DataFrame, r: float, T: float) -> float:
    """Compute the forward F from put-call parity C - P = D (F - K).

    Uses the strikes where both a call and a put are quoted, closest to the
    money.

    Parameters
    ----------
    chain : pd.DataFrame
        Cleaned chain.
    r : float
        Annual continuously compounded rate.
    T : float
        Time to expiry in years.

    Returns
    -------
    float
        Forward, index points.

    Raises
    ------
    ValueError
        If no strike has both a call and a put.

    Notes
    -----
    Parity holds at every strike, so each strike with both quotes gives an
    estimate F_K = K + exp(rT) (C - P). Away from the money one of the two
    options is deep in the money, with wider spreads and staler quotes, so
    only the _N_PAIRS pairs with the smallest |C - P| = D |F - K| are kept:
    they are the strikes closest to F, found without knowing F. The median of
    their F_K is robust to a minority of bad quotes. Pairs with a missing mid
    are dropped.
    """
    calls = chain.loc[chain["option_type"] == "C", ["strike", "mid"]]
    puts = chain.loc[chain["option_type"] == "P", ["strike", "mid"]]
    pairs = calls.merge(puts, on="strike", suffixes=("_c", "_p")).dropna()
    if pairs.empty:
        raise ValueError("no strike has both a call and a put")

    diff = pairs["mid_c"] - pairs["mid_p"]
    forwards = pairs["strike"] + np.exp(r * T) * diff

    near = diff.abs().nsmallest(_N_PAIRS).index
    return float(forwards.loc[near].median())


def atm_quotes(chain: pd.DataFrame, F: float) -> pd.DataFrame:
    """Get the call and put quotes at the two strikes bracketing F.

    Both strikes must have a call and a put.

    Parameters
    ----------
    chain : pd.DataFrame
        Cleaned chain.
    F : float
        Forward, index points.

    Returns
    -------
    pd.DataFrame
        Two rows, columns as in DensityResult.atm_quotes.

    Raises
    ------
    ValueError
        If there is no strike with both a call and a put on each side of F
        (F outside the strike range, fewer than two such strikes, F NaN).

    Notes
    -----
    K1 is the largest strike <= F and K2 the smallest strike > F, so if F
    equals a strike, that strike is K1. Strikes where the call or the put
    is missing, or has a missing quote, are skipped.
    """
    cols = ["bid", "ask", "mid"]
    calls = chain.loc[chain["option_type"] == "C", ["strike", *cols]]
    puts = chain.loc[chain["option_type"] == "P", ["strike", *cols]]
    calls = calls.rename(columns={c: f"call_{c}" for c in cols})
    puts = puts.rename(columns={c: f"put_{c}" for c in cols})
    pairs = calls.merge(puts, on="strike").dropna()

    below = pairs["strike"] <= F
    above = pairs["strike"] > F
    if not below.any() or not above.any():
        raise ValueError(
            f"need a strike with both a call and a put on each side of F = {F}"
        )
    i1 = pairs.loc[below, "strike"].idxmax()
    i2 = pairs.loc[above, "strike"].idxmin()
    return pairs.loc[[i1, i2]].reset_index(drop=True)
