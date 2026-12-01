"""Pricing models with exact densities, used to build synthetic chains."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import norm

from oid.types import FloatArray

PricesFn = Callable[..., tuple[FloatArray, FloatArray]]
DensityFn = Callable[..., FloatArray]


# ---------- Black  ----------


def black_prices(
    F: float, K: FloatArray, T: float, r: float, sigma: float
) -> tuple[FloatArray, FloatArray]:
    """Black-76 call and put prices on the forward F."""
    K = np.asarray(K, dtype=float)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call = np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
    put = np.exp(-r * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
    return call, put


# ---------- Black-Scholes ----------


def bs_prices(
    F: float, K: FloatArray, T: float, r: float, sigma: float
) -> tuple[FloatArray, FloatArray]:
    """Call and put prices under Black-Scholes."""
    return black_prices(F, K, T, r, sigma)


def bs_density(
    k: FloatArray, F: float, T: float, r: float, sigma: float
) -> FloatArray:
    """Exact density of k = ln(S_T/F) under Black-Scholes."""
    v = sigma * np.sqrt(T)
    return np.asarray(norm.pdf(k, loc=-0.5 * v**2, scale=v))
    


# ---------- Mixed lognormals ----------


def _mixture_check(
    weights: list[float], sigmas: list[float], shifts: list[float] | None
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Validate the parameters and return them as arrays."""
    w = np.asarray(weights, dtype=float)
    s = np.asarray(sigmas, dtype=float)
    h = np.asarray(shifts, dtype=float) if shifts is not None else np.zeros_like(w)

    if len(w) != len(s) or len(w) != len(h):
        raise ValueError("weights, sigmas and shifts must have the same length")
    if np.any(w < 0) or not np.isclose(np.sum(w), 1.0):
        raise ValueError("weights must be non-negative and sum to 1")
    if np.any(s <= 0):
        raise ValueError("sigmas must be positive")
    
    return w, s, h


def _mixture_forwards(
    F: float, T: float, sigmas: FloatArray, shifts: FloatArray, weights: FloatArray
) -> FloatArray:
    """Forward of each component, normalised so that sum(w_i F_i) = F."""
    F_i = F * np.exp(shifts)
    return np.asarray(F_i * F / np.sum(weights * F_i), dtype=float)
   


def mixture_prices(
    F: float,
    K: FloatArray,
    T: float,
    r: float,
    weights: list[float],
    sigmas: list[float],
    shifts: list[float] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Weighted average of Black prices of the components."""
    w, s, h = _mixture_check(weights, sigmas, shifts)
    F_i = _mixture_forwards(F, T, s, h, w)
    K = np.asarray(K, dtype=float)
    call = np.zeros_like(K)
    put = np.zeros_like(K)
    for wi, fi, si in zip(w, F_i, s, strict=True):
        c, p = black_prices(fi, K, T, r, si)
        call += wi * c
        put += wi * p
    return call, put


def mixture_density(
    k: FloatArray,
    F: float,
    T: float,
    r: float,
    weights: list[float],
    sigmas: list[float],
    shifts: list[float] | None = None,
) -> FloatArray:
    """Exact density of k = ln(S_T/F) under the mixture."""
    w, s, h = _mixture_check(weights, sigmas, shifts)
    F_i = _mixture_forwards(F, T, s, h, w)
    k = np.asarray(k, dtype=float)
    out = np.zeros_like(k)
    for wi, fi, si in zip(w, F_i, s, strict=True):
        v = si * np.sqrt(T)
        out += wi * norm.pdf(k, loc=np.log(fi / F) - 0.5 * v**2, scale=v)
    return out

# ---------- Register ----------

MODELS: dict[str, tuple[PricesFn, DensityFn]] = {
    "bs": (bs_prices, bs_density),
    "mixture": (mixture_prices, mixture_density),
}