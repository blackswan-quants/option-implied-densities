"""Forward from put-call parity and ATM quotes."""

from __future__ import annotations

import pandas as pd


def implied_forward(chain: pd.DataFrame, r: float, T: float) -> float:  # noqa: N803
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
    """
    raise NotImplementedError


def atm_quotes(chain: pd.DataFrame, F: float) -> pd.DataFrame:  # noqa: N803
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
    """
    raise NotImplementedError
