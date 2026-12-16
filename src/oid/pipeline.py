"""Full pipeline: chain -> clean -> F -> IVs -> SVI or mixture -> density."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import brentq

from oid.data.chain import clean_chain, time_to_expiry
from oid.density.distribution import density, make_k_grid, svi_cdf, svi_sf
from oid.density.mixture import (
    fit_mixture,
    make_mixture_k_grid,
    mixture_cdf,
    mixture_density,
    mixture_implied_w,
    mixture_ppf,
    mixture_sf,
)
from oid.density.svi import fit_svi, svi_g, svi_w
from oid.pricing.forward import atm_quotes, implied_forward
from oid.pricing.iv import implied_vols
from oid.types import DensityResult, DistFn, FloatArray, SVIParams

_PPF_XTOL = 1e-12  # absolute tolerance on k of the quantiles
_PPF_MAX_WIDENINGS = 50  # how many times the bracket can be widened
MODELS = ("svi", "mixture")
"""Models accepted by run_pipeline."""


def _make_ppf(params: SVIParams, k_lo: float, k_hi: float) -> DistFn:
    """Build the inverse of svi_cdf by root finding.

    For each p, solves svi_cdf(k) = p with brentq. The bracket starts at
    [k_lo, k_hi], the quoted range, where the cdf is well inside (0, 1). Each
    end is widened on its own side, by the starting width, until
    cdf(k_lo) <= p <= cdf(k_hi). brentq needs only this change of sign, not a
    monotone cdf, so it also works when the cdf decreases slightly because of
    an accepted tiny butterfly arbitrage (see DensityResult.is_ok).

    svi_cdf is NaN where the formula leaves (0, 1), e.g. where it underflows
    to exactly 0 or 1 far in the wings: if the bracket reaches such a point
    before containing p, the quantile is out of reach and ValueError is
    raised.

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k_lo, k_hi : float
        Starting bracket, the smallest and largest k used in the fit.

    Returns
    -------
    DistFn
        ppf(p) -> k, for p strictly in (0, 1); array in, array out.
    """
    if not k_lo < k_hi:
        raise ValueError("k_lo must be smaller than k_hi")
    width = k_hi - k_lo

    def cdf_at(k: float) -> float:
        return float(svi_cdf(params, k))

    def widen(k: float, step: float, inside: Callable[[float], bool]) -> float:
        for _ in range(_PPF_MAX_WIDENINGS):
            c = cdf_at(k)
            if not np.isfinite(c):
                break
            if inside(c):
                return k
            k += step
        raise ValueError("could not bracket the quantile")

    def ppf_scalar(p: float) -> float:
        if not 0.0 < p < 1.0:
            raise ValueError(f"p must be strictly between 0 and 1, got {p}")
        try:
            a = widen(k_lo, -width, lambda c: c <= p)
            b = widen(k_hi, width, lambda c: c >= p)
        except ValueError:
            raise ValueError(f"could not bracket the quantile p = {p}") from None
        return float(brentq(lambda k: cdf_at(k) - p, a, b, xtol=_PPF_XTOL))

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
    model: str = "svi",
    n_components: int = 3,
) -> DensityResult:
    """Run the full pipeline on one chain.

    Chain -> clean -> F -> IVs -> SVI (or mixture of lognormals) ->
    density, cdf, sf, ppf, flags. The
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
    - The k grid covers the quoted range (see make_k_grid).
    - ppf inverts svi_cdf with brentq, starting from the quoted range.
    - model="mixture" fits a mixture of n_components lognormals
      (fit_mixture) on the same quotes and weights instead of SVI.
      svi_rmse_iv is then the RMSE of the mixture's implied vols, computed
      the same way; the grid leaves
      at most 1e-5 of mass beyond each end; cdf, sf and ppf are in closed
      form (ppf by brentq on an exact bracket); g_min is NaN.

    Errors are not caught: ValueError (bad inputs, fewer than 5 usable
    quotes), SVIFitError and MixtureFitError (no convergence) reach the
    caller, which records the event as excluded.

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
        See make_k_grid. Not used by the mixture, whose grid is set by
        its tails.
    n_points : int
        See make_k_grid.
    model : str
        "svi" (default) or "mixture".
    n_components : int
        Components of the mixture, 2 or 3 (see fit_mixture). Not used by
        SVI.

    Returns
    -------
    DensityResult
        Density, cdf, sf, ppf, market quotes and quality flags.
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}, expected one of {MODELS}")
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
    w_mkt = quotes["w"].to_numpy(dtype=np.float64)
    weights = quotes["weight"].to_numpy(dtype=np.float64)
    k_min_quoted = float(k.min())
    k_max_quoted = float(k.max())

    if model == "mixture":
        mix = fit_mixture(k, w_mkt, weights, T, n_components=n_components)
        iv_fit = np.sqrt(mixture_implied_w(mix, k) / T)
        k_grid = make_mixture_k_grid(
            mix,
            n_points=n_points,
            k_min_quoted=k_min_quoted,
            k_max_quoted=k_max_quoted,
        )
        q = mixture_density(mix, k_grid)

        def mix_cdf(x: npt.ArrayLike) -> FloatArray:
            return mixture_cdf(mix, x)

        def mix_sf(x: npt.ArrayLike) -> FloatArray:
            return mixture_sf(mix, x)

        def mix_ppf(p: npt.ArrayLike) -> FloatArray:
            return mixture_ppf(mix, p)

        return DensityResult(
            as_of=as_of,
            expiry=expiry,
            T=T,
            F=F,
            D=D,
            k_grid=k_grid,
            q=q,
            cdf=mix_cdf,
            sf=mix_sf,
            ppf=mix_ppf,
            atm_quotes=atm,
            k_min_quoted=k_min_quoted,
            k_max_quoted=k_max_quoted,
            svi_params=None,
            # NaN if a fitted vol cannot be inverted: is_ok then rejects it
            svi_rmse_iv=float(np.sqrt(np.mean((iv_fit - iv_mkt) ** 2))),
            g_min=float("nan"),
            mass_in_grid=float(np.trapezoid(q, k_grid)),
            n_quotes=int(k.size),
            model="mixture",
            mixture_params=mix,
        )

    params = fit_svi(k, w_mkt, weights, T)

    # fit quality: unweighted RMSE in vol
    iv_fit = np.sqrt(svi_w(params, k) / T)
    svi_rmse_iv = float(np.sqrt(np.mean((iv_fit - iv_mkt) ** 2)))

    # density on the grid and its checks
    k_grid = make_k_grid(
        params,
        n_sd=n_sd,
        n_points=n_points,
        k_min_quoted=k_min_quoted,
        k_max_quoted=k_max_quoted,
    )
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
        ppf=_make_ppf(params, k_min_quoted, k_max_quoted),
        atm_quotes=atm,
        k_min_quoted=k_min_quoted,
        k_max_quoted=k_max_quoted,
        svi_params=params,
        svi_rmse_iv=svi_rmse_iv,
        g_min=g_min,
        mass_in_grid=mass_in_grid,
        n_quotes=int(k.size),
    )
