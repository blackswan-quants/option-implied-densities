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


@dataclass(frozen=True)
class MixtureParams:
    """Mixture of n lognormals for one expiry (Bahra 1997, Melick-Thomas 1997).

    x = ln(S_T / F) is a mixture of n normals (n = 2 or 3 in practice):

        x ~ sum_i weights[i] N(mus[i], sds[i]**2)

    so S_T is a mixture of lognormals, and every option price is the
    weighted average of n Black prices, one per component forward
    F_i = F exp(mus[i] + sds[i]**2 / 2). The mean of S_T is the forward,
    E[exp(x)] = 1:

        sum_i weights[i] exp(mus[i] + sds[i]**2 / 2) = 1.

    sds are total standard deviations (annual vol * sqrt(T)), not annual
    vols. Components are ordered by their forward (component 0 is the most
    "down" one), ties by sd. When the density is simpler than the model,
    components can collapse (same forward and sd) or sit at the weight
    bound: their weights are then not interpretable.
    """

    weights: tuple[float, ...]  # sum to 1, each > 0
    mus: tuple[float, ...]  # mean of x in each component
    sds: tuple[float, ...]  # sd of x in each component, > 0
    T: float  # years

    @property
    def n(self) -> int:
        """Number of components."""
        return len(self.weights)

    @property
    def log_forwards(self) -> tuple[float, ...]:
        """ln(F_i / F) = mus[i] + sds[i]**2 / 2 of each component."""
        return tuple(m + s * s / 2 for m, s in zip(self.mus, self.sds, strict=True))

    @property
    def vols(self) -> tuple[float, ...]:
        """Annual vol of each component, sds[i] / sqrt(T)."""
        return tuple(s / self.T**0.5 for s in self.sds)

    @property
    def jump(self) -> float:
        """Log-distance between the forwards of the two heaviest components.

        The size of the priced jump when the density is bimodal; the light
        components (e.g. a wide one for the left tail) are left out.
        """
        if self.n < 2:
            return 0.0
        top = sorted(range(self.n), key=lambda i: self.weights[i])[-2:]
        f = self.log_forwards
        return abs(f[top[0]] - f[top[1]])


@dataclass
class DensityResult:
    """Output of run_pipeline for one snapshot (one chain, one expiry).

    This is what part B uses for H1 and H2.

    model says which model was fitted: "svi" (default) or "mixture" (two
    lognormals). Exactly one of svi_params and mixture_params is set. The
    fit-quality fields keep their names for both models: svi_rmse_iv is the
    RMSE in vol of the fitted model, computed the same way for both. g_min
    is only defined for SVI; a mixture has no butterfly arbitrage by
    construction (its density is a sum of positive terms), so g_min is NaN
    and is_ok skips that check.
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
    k_min_quoted: float  # smallest k actually used in the fit
    k_max_quoted: float  # largest k actually used in the fit

    # fit quality
    svi_params: SVIParams | None  # None when model == "mixture"
    svi_rmse_iv: float  # RMSE fitted vs market implied vol (0.01 = 1 vol point)
    g_min: float  # min of g(k) on k_grid, >= 0 (no butterfly arb.); NaN for mixture
    mass_in_grid: float  # integral of q over k_grid, should be close to 1
    n_quotes: int  # number of OTM quotes used in the fit

    # model
    model: str = "svi"  # "svi" or "mixture"
    mixture_params: MixtureParams | None = None  # set when model == "mixture"

    def is_ok(
        self,
        max_rmse_iv: float = 0.01,
        min_mass: float = 0.999,
        g_tol: float = 1e-8,
    ) -> bool:
        """Check whether the snapshot passes the quality checks.

        Three checks, in this order:

        1. fit quality: svi_rmse_iv is finite and <= max_rmse_iv;
        2. butterfly arbitrage: g_min >= -g_tol (SVI only, skipped for the
           mixture, which has no arbitrage by construction);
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
        # also False when g_min is NaN
        if self.model != "mixture" and not self.g_min >= -g_tol:
            return False
        # after check 2, only accepted arbitrage is set to zero (NaN is kept)
        q = np.maximum(self.q, 0.0)
        try:
            check_density(self.k_grid, q, mass_tol=1.0 - min_mass)
        except AssertionError:
            return False
        return True
