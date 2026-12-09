"""Density, CDF and survival function of x = ln(S_T / F) implied by SVI."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

from oid.density.svi import svi_g, svi_w, svi_w_derivatives
from oid.types import FloatArray, SVIParams

# cdf and sf are clipped strictly inside (0, 1) so the PIT is never exactly 0 or 1.
_P_MIN = float(np.finfo(float).tiny)
_P_MAX = float(np.nextafter(1.0, 0.0))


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


def make_k_grid(
    params: SVIParams, n_sd: float = 10.0, n_points: int = 2001
) -> FloatArray:
    """Uniform k grid of +/- n_sd ATM standard deviations (ATM sd = sqrt(w(0)))."""
    if not n_sd > 0:
        raise ValueError("n_sd must be positive")
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    w0 = float(svi_w(params, [0.0])[0])
    if not w0 > 0:
        raise ValueError("w(0) must be positive")
    half_width = n_sd * np.sqrt(w0)
    return np.linspace(-half_width, half_width, n_points)


def density(params: SVIParams, k_grid: FloatArray) -> FloatArray:
    """Density q(k) = g(k) / sqrt(2 pi w(k)) * exp(-d2(k)**2 / 2).

    Negative where g(k) < 0 (butterfly arbitrage); not clipped, so is_ok can see it.
    """
    w, d2 = _w_and_d2(params, k_grid)
    g = svi_g(params, k_grid)
    q: FloatArray = g / np.sqrt(2 * np.pi * w) * np.exp(-(d2**2) / 2)
    return q


def svi_sf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Survival function Q(x > k) = N(d2) - phi(d2) w'(k) / (2 sqrt(w(k)))."""
    k = np.asarray(k, dtype=float)
    _, d2 = _w_and_d2(params, k)
    sf = norm.cdf(d2) - _wing_term(params, k, d2)
    return np.asarray(np.clip(sf, _P_MIN, _P_MAX), dtype=float)


def svi_cdf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """CDF Q(x <= k) = N(-d2) + phi(d2) w'(k) / (2 sqrt(w(k)))."""
    k = np.asarray(k, dtype=float)
    _, d2 = _w_and_d2(params, k)
    cdf = norm.cdf(-d2) + _wing_term(params, k, d2)
    return np.asarray(np.clip(cdf, _P_MIN, _P_MAX), dtype=float)
