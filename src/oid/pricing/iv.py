"""Black-76 implied volatilities of OTM options."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

_SIGMA_LO = 1e-6
"""Lower end of the volatility search range."""
_SIGMA_HI = 5.0
"""Upper end of the volatility search range."""


def _black76_price(
    F: float, K: float, T: float, r: float, sigma: float, is_call: bool
) -> float:
    """Discounted Black-76 price of a call or a put."""
    sd = sigma * np.sqrt(T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    d2 = d1 - sd
    if is_call:
        return float(np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2)))
    return float(np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1)))


def black76_iv(
    price: float, F: float, K: float, T: float, r: float, is_call: bool
) -> float:
    """Invert the Black-76 price for the volatility.

    Parameters
    ----------
    price : float
        Option price, index points.
    F : float
        Forward, index points.
    K : float
        Strike, index points.
    T : float
        Time to expiry in years.
    r : float
        Annual continuously compounded rate.
    is_call : bool
        True for a call, False for a put.

    Returns
    -------
    float
        Annualised implied volatility, NaN if no volatility in
        [_SIGMA_LO, _SIGMA_HI] gives the price.
    """
    f_lo = _black76_price(F, K, T, r, _SIGMA_LO, is_call) - price
    f_hi = _black76_price(F, K, T, r, _SIGMA_HI, is_call) - price
    if not f_lo < 0 < f_hi:
        return np.nan
    return float(
        brentq(
            lambda s: _black76_price(F, K, T, r, s, is_call) - price,
            _SIGMA_LO,
            _SIGMA_HI,
        )
    )


def implied_vols(
    chain: pd.DataFrame,
    F: float,
    r: float,
    T: float,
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
    if weighting not in ("inv_spread", "equal"):
        raise ValueError(f"unknown weighting {weighting!r}")

    otm_put = (chain["option_type"] == "P") & (chain["strike"] < F)
    otm_call = (chain["option_type"] == "C") & (chain["strike"] >= F)
    otm = chain.loc[otm_put | otm_call].sort_values("strike").reset_index(drop=True)

    iv = [
        black76_iv(price, F, K, T, r, is_call=(kind == "C"))
        for price, K, kind in zip(
            otm["mid"], otm["strike"], otm["option_type"], strict=True
        )
    ]
    out = pd.DataFrame(
        {
            "strike": otm["strike"],
            "k": np.log(otm["strike"] / F),
            "option_type": otm["option_type"],
            "mid": otm["mid"],
            "iv": iv,
        }
    )
    out["w"] = out["iv"] ** 2 * T
    if weighting == "equal":
        out["weight"] = 1.0
    else:
        spread = otm["ask"] - otm["bid"]
        out["weight"] = 1.0 / spread.where(spread > 0)
    return out
