"""Raw SVI fit of total implied variance and Gatheral-Jacquier g(k)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from oid.types import FloatArray, SVIParams


class SVIFitError(RuntimeError):
    """Raised when the SVI optimiser does not converge to a valid fit."""


def fit_svi(
    k: FloatArray,
    w: FloatArray,
    weights: FloatArray,
    T: float,
    *,
    sigma_min: float | None = None,
) -> SVIParams:
    """Fit raw SVI to total variance w(k) by weighted least squares.

    Fits in rescaled units (k/s, w/w_atm with s = sqrt(w_atm)) so the same
    initial guess and bounds work for any expiry, then maps back:
    a = w_atm*a~, b = s*b~, rho = rho~, m = s*m~, sigma = s*sigma~.

    sigma is bounded below by the strike spacing. sigma sets the width of
    the smile's vertex, and the fit only sees w at the quoted strikes: a
    vertex narrower than the spacing is not identified by the data, so on
    noisy quotes sigma could fall to ~0. That puts a kink in w at k = m and,
    since w''(m) = b / sigma, a needle in the density there.

    Parameters
    ----------
    k : FloatArray
        Log-forward-moneyness of the quotes.
    w : FloatArray
        Market total implied variance.
    weights : FloatArray
        Weight of each quote.
    T : float
        Time to expiry in years.
    sigma_min : float or None
        Lower bound on sigma, in units of k. None means the median spacing
        between consecutive quoted k, the narrowest vertex the quotes can
        resolve.

    Returns
    -------
    SVIParams
        Fitted parameters.

    Raises
    ------
    ValueError
        If the inputs cannot be fitted.
    SVIFitError
        If no start converges, or the best fit is worse than a flat smile.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not (k.ndim == 1 and k.shape == w.shape == weights.shape):
        raise ValueError("k, w and weights must be 1-D arrays of the same length")
    if k.size < 5:
        raise ValueError(f"SVI has 5 parameters, got only {k.size} quotes")
    if not np.all(np.isfinite(k) & np.isfinite(w) & np.isfinite(weights)):
        raise ValueError("k, w and weights must be finite")
    if np.any(w <= 0) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("w must be > 0, weights >= 0 and not all zero")
    if not T > 0:
        raise ValueError("T must be positive")
    if sigma_min is None:
        sigma_min = float(np.median(np.diff(np.unique(k))))
    if not (np.isfinite(sigma_min) and sigma_min > 0):
        raise ValueError("sigma_min must be positive and finite")

    # rescale: ATM total variance and ATM std dev
    order = np.argsort(k)
    w_atm = float(np.interp(0.0, k[order], w[order]))
    s = float(np.sqrt(w_atm))
    kt = k / s
    wt = w / w_atm
    wn = weights / weights.mean()

    def w_scaled(x: FloatArray) -> FloatArray:
        a, b, rho, m, sigma = x
        d = kt - m
        out: FloatArray = a + b * (rho * d + np.sqrt(d * d + sigma * sigma))
        return out

    def objective(x: FloatArray) -> float:
        return float(np.mean(wn * (w_scaled(x) - wt) ** 2))

    constraints: list[dict[str, Any]] = [
        {"type": "ineq", "fun": lambda x: x[0] + x[1] * x[4] * np.sqrt(1 - x[2] ** 2)},
        # Lee bounds on the original b = s*b~
        {"type": "ineq", "fun": lambda x: 1 - s * x[1] * (1 + x[2]) / 2},
        {"type": "ineq", "fun": lambda x: 1 - s * x[1] * (1 - x[2]) / 2},
    ]
    kt_min, kt_max = float(kt.min()), float(kt.max())
    span = kt_max - kt_min
    wt_max = float(wt.max())
    sigma_lo = sigma_min / s
    if not sigma_lo < 2.0 * span:
        raise ValueError("sigma_min must be below twice the quoted k range")
    bounds: list[tuple[float, float]] = [
        (-wt_max, wt_max),  # a~
        (0.0, 2.0 / s),  # b~
        (-0.999, 0.999),  # rho
        (kt_min - span, kt_max + span),  # m~
        (sigma_lo, 2.0 * span),  # sigma~
    ]

    best = None
    n_runs = 0
    for rho0 in (-0.7, -0.3, 0.0, 0.3):
        for sigma0 in (max(0.5, sigma_lo), max(1.5, 2 * sigma_lo)):
            for b0 in (0.2, 0.6):
                x0 = [1.0 - b0 * sigma0, b0, rho0, 0.0, sigma0]
                n_runs += 1
                res = minimize(
                    objective,
                    x0,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={"ftol": 1e-14, "maxiter": 1000},
                )
                if not (res.success and np.all(np.isfinite(res.x))):
                    continue
                if best is None or res.fun < best.fun:
                    best = res
    if best is None:
        raise SVIFitError(
            f"SVI fit did not converge from any of {n_runs} starts (T={T:.3g})"
        )

    # a real fit is never worse than a flat smile; if it is, SLSQP stopped early
    w_flat = float(np.sum(wn * wt) / np.sum(wn))
    flat_obj = float(np.mean(wn * (w_flat - wt) ** 2))
    if best.fun > flat_obj * (1 + 1e-6) + 1e-14:
        raise SVIFitError(
            f"SVI fit worse than a flat smile, did not converge (T={T:.3g})"
        )

    a, b, rho, m, sigma = best.x
    return SVIParams(
        a=float(w_atm * a),
        b=float(s * b),
        rho=float(rho),
        m=float(s * m),
        sigma=float(s * sigma),
        T=float(T),
    )


def svi_w(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Compute the total implied variance w(k).

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    FloatArray
        w(k).
    """
    k = np.asarray(k, dtype=float)
    u = k - params.m
    return params.a + params.b * (params.rho * u + np.sqrt(u**2 + params.sigma**2))


def svi_w_derivatives(
    params: SVIParams, k: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Compute the first and second derivatives of w.

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    tuple of FloatArray
        w'(k) and w''(k).
    """
    k = np.asarray(k, dtype=float)
    u = k - params.m
    R = np.sqrt(u**2 + params.sigma**2)
    w1 = params.b * (params.rho + u / R)
    w2 = params.b * params.sigma**2 / R**3
    return w1, w2


def svi_g(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Compute the Gatheral-Jacquier function g(k).

    g = (1 - k w' / (2w))**2 - (w'**2 / 4) (1/w + 1/4) + w'' / 2.
    No butterfly arbitrage <=> g(k) >= 0 for all k.

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    FloatArray
        g(k).
    """
    k = np.asarray(k, dtype=float)
    w = svi_w(params, k)
    w1, w2 = svi_w_derivatives(params, k)
    return (1 - k * w1 / (2 * w)) ** 2 - (w1**2 / 4) * (1 / w + 0.25) + w2 / 2
