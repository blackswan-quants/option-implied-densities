"""Shared types: array aliases, chain columns and pipeline dataclasses.

Kept in their own module so that every pipeline module can import them
without circular imports. Conventions are documented in ``oid.interface``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import numpy.typing as npt
import pandas as pd

from oid.density.checks import check_density

FloatArray = npt.NDArray[np.float64]
"""Array of floats."""

DistFn = Callable[[npt.ArrayLike], FloatArray]
"""Function of k (or p for ppf) returning an array, e.g. cdf, sf, ppf."""

CHAIN_COLUMNS = ["strike", "option_type", "bid", "ask", "mid"]


# ---------------------------------------------------------------------------
# Objects passed between functions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SVIParams:
    """Raw SVI parameters for one expiry.

    w(k) = a + b * (rho * (k - m) + sqrt((k - m)**2 + sigma**2))

    Constraints: b >= 0, |rho| < 1, sigma > 0,
    a + b * sigma * sqrt(1 - rho**2) >= 0.
    T is stored so that w can be turned back into implied vols.
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    T: float


@dataclass
class DensityResult:
    """Output of run_pipeline for one snapshot (one chain, one expiry).

    This is what part B uses for H1 and H2.
    """

    # snapshot
    as_of: datetime  # tz-aware time of the snapshot
    expiry: datetime  # tz-aware expiry time
    T: float  # years
    F: float  # forward, index points
    D: float  # discount factor exp(-rT)

    # density of x = ln(S_T / F)
    k_grid: FloatArray  # increasing grid of k
    q: FloatArray  # q(k) on k_grid, integrates to ~1
    cdf: DistFn  # Q(x <= k), any k, in (0, 1); NaN where the formula leaves (0, 1)
    sf: DistFn  # Q(x > k), computed directly (not 1 - cdf)
    ppf: DistFn | None  # inverse cdf, ppf(p) -> k (optional, for quantiles / IQR)

    # market data
    # 2 rows, the strikes just below and just above F. Columns: strike,
    # call_bid, call_ask, call_mid, put_bid, put_ask, put_mid
    atm_quotes: pd.DataFrame
    k_min_quoted: float  # smallest k actually used in the SVI fit
    k_max_quoted: float  # largest k actually used in the SVI fit

    # fit quality
    svi_params: SVIParams
    svi_rmse_iv: float  # RMSE fitted vs market implied vol (0.01 = 1 vol point)
    g_min: float  # min of g(k) on k_grid, must be >= 0 (no butterfly arbitrage)
    mass_in_grid: float  # integral of q over k_grid, should be close to 1
    n_quotes: int  # number of OTM quotes used in the fit

    def is_ok(
        self,
        max_rmse_iv: float = 0.01,
        min_mass: float = 0.999,
        g_tol: float = 1e-8,
    ) -> bool:
        """Check whether the snapshot passes the quality checks.

        Three checks, in this order:

        1. fit quality: svi_rmse_iv is finite and <= max_rmse_iv;
        2. butterfly arbitrage: g_min >= -g_tol;
        3. density on the grid, with check_density: finite values,
           non-negative, mass within 1 - min_mass of one (both sides).

        Since q = g * exp(-d2**2 / 2) / sqrt(2 pi w), q < 0 exactly where
        g < 0. Negative values of q accepted by check 2 are set to zero on a
        copy before check 3; the stored q is not changed. Default thresholds
        are proposals, to be reviewed after the diagnostics on real data.

        Parameters
        ----------
        max_rmse_iv : float
            Maximum allowed svi_rmse_iv.
        min_mass : float
            Minimum allowed mass_in_grid. check_density also requires
            mass_in_grid <= 2 - min_mass.
        g_tol : float
            Maximum accepted butterfly arbitrage, the check is
            g_min >= -g_tol.

        Returns
        -------
        bool
            True if all checks pass. Never raises.
        """
        if not (np.isfinite(self.svi_rmse_iv) and self.svi_rmse_iv <= max_rmse_iv):
            return False
        if not self.g_min >= -g_tol:  # also False when g_min is NaN
            return False
        # after check 2, only accepted arbitrage is set to zero (NaN is kept)
        q = np.maximum(self.q, 0.0)
        try:
            check_density(self.k_grid, q, mass_tol=1.0 - min_mass)
        except AssertionError:
            return False
        return True
