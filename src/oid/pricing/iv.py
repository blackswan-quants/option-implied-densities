"""Black-76 implied volatilities of OTM options."""

from __future__ import annotations

import pandas as pd


def implied_vols(
    chain: pd.DataFrame,
    F: float,  # noqa: N803
    r: float,
    T: float,  # noqa: N803
    weighting: str = "inv_spread",
) -> pd.DataFrame:
    """Compute Black-76 implied vols of OTM options only.

    Puts for K < F, calls for K >= F.

    Parameters
    ----------
    chain : pd.DataFrame
        Cleaned chain.
    F : float
        Forward, index points.
    r : float
        Annual continuously compounded rate.
    T : float
        Time to expiry in years.
    weighting : str
        Weights for the SVI fit: "inv_spread" gives 1 / (ask - bid),
        "equal" gives 1.

    Returns
    -------
    pd.DataFrame
        Columns strike, k, option_type, mid, iv, w, weight. iv is annualised
        and w = iv**2 * T.
    """
    raise NotImplementedError
