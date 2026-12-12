"""Full pipeline: chain -> clean -> F -> IVs -> SVI -> density."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import brentq

from oid.data.chain import clean_chain, time_to_expiry
from oid.density.distribution import density, make_k_grid, svi_cdf, svi_sf
from oid.density.svi import fit_svi, svi_g, svi_w
from oid.pricing.forward import atm_quotes, implied_forward
from oid.pricing.iv import implied_vols
from oid.types import DensityResult, DistFn, FloatArray, SVIParams

_PPF_XTOL = 1e-12  # absolute tolerance on k of the quantiles
_PPF_MAX_WIDENINGS = 50  # how many times the bracket can be widened


def _make_ppf(params: SVIParams, k_lo: float, k_hi: float) -> DistFn:
    """Build the inverse of svi_cdf by root finding.

    For each p, solves svi_cdf(k) = p with brentq. The bracket starts at
    [k_lo, k_hi] and is widened by its own width on both sides until
    cdf(k_lo) <= p <= cdf(k_hi). brentq needs only this change of sign, not a
    monotone cdf, so it also works when the cdf decreases slightly because of
    an accepted tiny butterfly arbitrage (see DensityResult.is_ok).

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k_lo, k_hi : float
        Starting bracket, usually the ends of the k grid.

    Returns
    -------
    DistFn
        ppf(p) -> k, for p strictly in (0, 1); array in, array out.
    """
    width = k_hi - k_lo

    def cdf_at(k: float) -> float:
        return float(svi_cdf(params, k))

    def ppf_scalar(p: float) -> float:
        if not 0.0 < p < 1.0:
            raise ValueError(f"p must be strictly between 0 and 1, got {p}")
        a, b = k_lo, k_hi
        for _ in range(_PPF_MAX_WIDENINGS):
            if cdf_at(a) <= p <= cdf_at(b):
                return float(brentq(lambda k: cdf_at(k) - p, a, b, xtol=_PPF_XTOL))
            a -= width
            b += width
        raise ValueError(f"could not bracket the quantile p = {p}")

    def ppf(p: npt.ArrayLike) -> FloatArray:
        p_arr = np.asarray(p, dtype=np.float64)
        out = np.array([ppf_scalar(float(x)) for x in p_arr.ravel()], dtype=np.float64)
        return out.reshape(p_arr.shape)

    return ppf


def run_pipeline(
    chain: pd.DataFrame,
    as_of: datetime,
    expiry: datetime,
    r: float,
    max_rel_spread: float = 0.5,
    min_bid: float = 0.0,
    weighting: str = "inv_spread",
    n_sd: float = 10.0,
    n_points: int = 2001,
) -> DensityResult:
    """Run the full pipeline on one chain.

    Chain -> clean -> F -> IVs -> SVI -> density, cdf, sf, ppf, flags. The
    optional arguments are passed to clean_chain, implied_vols and
    make_k_grid; their defaults are proposals, to be tuned on the synthetic
    tests.

    Choices made here:

    - Only the OTM quotes with finite w and weight enter the SVI fit: iv is
      NaN when the mid is outside the no-arbitrage bounds, weight is NaN when
      the book is locked (ask == bid). n_quotes, k_min_quoted and
      k_max_quoted refer to these quotes.
    - svi_rmse_iv is the unweighted RMSE between the SVI vol
      sqrt(w_svi(k) / T) and the market vol, on the quotes of the fit.
    - ppf inverts svi_cdf with brentq.

    Errors are not caught: ValueError (bad inputs, fewer than 5 usable
    quotes) and SVIFitError (no convergence) reach the caller, which records
    the event as excluded.

    Parameters
    ----------
    chain : pd.DataFrame
        Raw chain with columns CHAIN_COLUMNS.
    as_of : datetime
        Snapshot time, timezone-aware.
    expiry : datetime
        Expiry time, timezone-aware.
    r : float
        Annual continuously compounded rate.
    max_rel_spread : float
        See clean_chain.
    min_bid : float
        See clean_chain.
    weighting : str
        See implied_vols.
    n_sd : float
        See make_k_grid.
    n_points : int
        See make_k_grid.

    Returns
    -------
    DensityResult
        Density, cdf, sf, ppf, market quotes and quality flags.
    """
    clean = clean_chain(chain, max_rel_spread=max_rel_spread, min_bid=min_bid)
    T = time_to_expiry(as_of, expiry)  # noqa: N806 (same names as DensityResult)
    D = float(np.exp(-r * T))  # noqa: N806
    F = implied_forward(clean, r, T)  # noqa: N806
    atm = atm_quotes(clean, F)

    # quotes usable by the fit: finite w (so finite iv) and finite weight
    ivs = implied_vols(clean, F, r, T, weighting=weighting)
    usable = np.isfinite(ivs["w"]) & np.isfinite(ivs["weight"])
    quotes = ivs.loc[usable]
    k = quotes["k"].to_numpy(dtype=np.float64)
    iv_mkt = quotes["iv"].to_numpy(dtype=np.float64)
    params = fit_svi(
        k,
        quotes["w"].to_numpy(dtype=np.float64),
        quotes["weight"].to_numpy(dtype=np.float64),
        T,
    )

    # fit quality: unweighted RMSE in vol
    iv_fit = np.sqrt(svi_w(params, k) / T)
    svi_rmse_iv = float(np.sqrt(np.mean((iv_fit - iv_mkt) ** 2)))

    # density on the grid and its checks
    k_grid = make_k_grid(params, n_sd=n_sd, n_points=n_points)
    q = density(params, k_grid)
    g_min = float(np.min(svi_g(params, k_grid)))
    mass_in_grid = float(np.trapezoid(q, k_grid))

    def cdf(x: npt.ArrayLike) -> FloatArray:
        return svi_cdf(params, x)

    def sf(x: npt.ArrayLike) -> FloatArray:
        return svi_sf(params, x)

    return DensityResult(
        as_of=as_of,
        expiry=expiry,
        T=T,
        F=F,
        D=D,
        k_grid=k_grid,
        q=q,
        cdf=cdf,
        sf=sf,
        ppf=_make_ppf(params, float(k_grid[0]), float(k_grid[-1])),
        atm_quotes=atm,
        k_min_quoted=float(k.min()),
        k_max_quoted=float(k.max()),
        svi_params=params,
        svi_rmse_iv=svi_rmse_iv,
        g_min=g_min,
        mass_in_grid=mass_in_grid,
        n_quotes=int(k.size),
    )
