"""Density, CDF and survival function of x = ln(S_T / F) implied by SVI."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from oid.density.svi import svi_g, svi_w, svi_w_derivatives
from oid.types import DistFn, FloatArray, SVIParams


def _w_and_d2(params: SVIParams, k: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Compute w(k) and d2(k) = -k / sqrt(w) - sqrt(w) / 2."""
    k = np.asarray(k, dtype=float)
    w = svi_w(params, k)
    if np.any(w <= 0):
        raise ValueError("SVI total variance w(k) must be > 0 everywhere")
    sqrt_w = np.sqrt(w)
    d2: FloatArray = -k / sqrt_w - sqrt_w / 2
    return w, d2


def _wing_term(params: SVIParams, k: npt.ArrayLike, d2: FloatArray) -> FloatArray:
    """Compute phi(d2) w'(k) / (2 sqrt(w(k))), the smile correction of cdf and sf."""
    w = svi_w(params, k)
    w1, _ = svi_w_derivatives(params, k)
    return np.asarray(norm.pdf(d2) * w1 / (2 * np.sqrt(w)), dtype=float)


_MAX_GRID_SD = 2000.0  # widest grid end, in ATM standard deviations


def _widen_to_tail(
    tail: DistFn, k_end: float, direction: float, atm_sd: float, tail_mass: float
) -> float:
    """Move k_end outwards until the mass beyond it is at most tail_mass.

    Steps start at 10 ATM sd and grow by half each time, up to _MAX_GRID_SD.
    A NaN tail (the closed form rounds to 0 in the far tail) also stops.
    """
    step = 10.0 * atm_sd
    limit = _MAX_GRID_SD * atm_sd
    while float(tail(k_end)) > tail_mass and abs(k_end) < limit:
        k_end = direction * min(abs(k_end) + step, limit)
        step *= 1.5
    return k_end


def make_k_grid(
    params: SVIParams,
    n_sd: float = 10.0,
    n_points: int = 2001,
    *,
    n_sd_down: float | None = None,
    k_min_quoted: float | None = None,
    k_max_quoted: float | None = None,
    tail_mass: float | None = 1e-5,
) -> FloatArray:
    """Uniform k grid from -n_sd_down to +n_sd ATM standard deviations.

    The ATM standard deviation is sqrt(w(0)). The SPX smile is skewed (the left
    wing is much fatter), so the grid is asymmetric: by default it goes twice as
    far on the downside, from -2 * n_sd to +n_sd ATM sd. If the quoted range is
    given, the grid is also widened to cover it with one ATM sd of margin on
    each side, so every quote used in the fit lies inside the grid.

    Each end is then moved outwards until the mass beyond it, svi_cdf at the
    left end and svi_sf at the right end, is at most tail_mass (up to 2000
    ATM sd). On short expiries the fitted wings can be steep in ATM sd units,
    and the tails then decay slowly: with wing slopes of 2 to 3 ATM sd units
    the default -20/+10 sd grid misses 0.1 to 0.5% of the mass. n_points
    stays the same, so a wider grid is coarser.

    Parameters
    ----------
    params : SVIParams
        Fitted SVI parameters.
    n_sd : float
        Upside half-width, in ATM standard deviations.
    n_points : int
        Number of grid points (uniform spacing).
    n_sd_down : float or None
        Downside half-width, in ATM standard deviations. None means 2 * n_sd.
    k_min_quoted, k_max_quoted : float or None
        Smallest and largest k used in the SVI fit (see DensityResult).
    tail_mass : float or None
        Largest mass allowed beyond each end of the grid. None keeps the
        ends given by n_sd, n_sd_down and the quoted range.

    Returns
    -------
    FloatArray
        Strictly increasing grid of k.
    """
    if n_sd_down is None:
        n_sd_down = 2.0 * n_sd
    if not (n_sd > 0 and n_sd_down > 0):
        raise ValueError("n_sd and n_sd_down must be positive")
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    if tail_mass is not None and not 0 < tail_mass < 0.5:
        raise ValueError("tail_mass must be in (0, 0.5), or None")
    for k_quoted in (k_min_quoted, k_max_quoted):
        if k_quoted is not None and not np.isfinite(k_quoted):
            raise ValueError("k_min_quoted and k_max_quoted must be finite")
    if (
        k_min_quoted is not None
        and k_max_quoted is not None
        and k_min_quoted > k_max_quoted
    ):
        raise ValueError("k_min_quoted must be <= k_max_quoted")
    w0 = float(svi_w(params, [0.0])[0])
    if not w0 > 0:
        raise ValueError("w(0) must be positive")
    atm_sd = float(np.sqrt(w0))
    k_lo = -n_sd_down * atm_sd
    k_hi = n_sd * atm_sd
    if k_min_quoted is not None:
        k_lo = min(k_lo, k_min_quoted - atm_sd)
    if k_max_quoted is not None:
        k_hi = max(k_hi, k_max_quoted + atm_sd)
    if tail_mass is not None:
        k_lo = _widen_to_tail(
            lambda k: svi_cdf(params, k), k_lo, -1.0, atm_sd, tail_mass
        )
        k_hi = _widen_to_tail(lambda k: svi_sf(params, k), k_hi, 1.0, atm_sd, tail_mass)
    return np.linspace(k_lo, k_hi, n_points)


def density(params: SVIParams, k_grid: FloatArray) -> FloatArray:
    """Density q(k) = g(k) / sqrt(2 pi w(k)) * exp(-d2(k)**2 / 2).

    Negative where g(k) < 0 (butterfly arbitrage); not clipped, so is_ok can see it.
    """
    w, d2 = _w_and_d2(params, k_grid)
    g = svi_g(params, k_grid)
    q: FloatArray = g / np.sqrt(2 * np.pi * w) * np.exp(-(d2**2) / 2)
    return q


def _nan_outside_unit_interval(p: npt.ArrayLike) -> FloatArray:
    """Replace probabilities outside the open interval (0, 1) by NaN.

    The closed-form cdf and sf leave (0, 1) only through rounding in the far
    tails or through butterfly arbitrage (g < 0). Such a value is not a
    probability, so it is returned as NaN and the event is dropped downstream.
    """
    p = np.asarray(p, dtype=float)
    return np.asarray(np.where((p > 0) & (p < 1), p, np.nan), dtype=float)


def svi_sf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Survival function Q(x > k) = N(d2) - phi(d2) w'(k) / (2 sqrt(w(k))).

    NaN where the formula falls outside (0, 1).
    """
    k = np.asarray(k, dtype=float)
    _, d2 = _w_and_d2(params, k)
    sf = norm.cdf(d2) - _wing_term(params, k, d2)
    return _nan_outside_unit_interval(sf)


def svi_cdf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """CDF Q(x <= k) = N(-d2) + phi(d2) w'(k) / (2 sqrt(w(k))).

    NaN where the formula falls outside (0, 1).
    """
    k = np.asarray(k, dtype=float)
    _, d2 = _w_and_d2(params, k)
    cdf = norm.cdf(-d2) + _wing_term(params, k, d2)
    return _nan_outside_unit_interval(cdf)
