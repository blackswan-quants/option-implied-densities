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
    g_floor: float | None = 1e-3,
    g_sd_range: tuple[float, float] = (-25.0, 12.0),
    g_n_points: int = 400,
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

    The fit also requires g(k) >= g_floor (no butterfly arbitrage) on a
    fixed grid of g_n_points points over g_sd_range ATM standard deviations,
    widened to cover the quotes with a margin of one ATM sd. Without it the
    fit is free outside the quotes: it extrapolates the wings, and when a
    wing is steep in ATM sd units (slope b(1 +/- rho) / sqrt(w_atm) above
    about 2) g goes negative just past the last quote. The grid is wider
    than make_k_grid's (k_grid is built after the fit), and g_floor > 0
    keeps g from dipping below 0 between grid points. Lee's bound
    b(1 + |rho|) <= 2 alone does not prevent this: at expiries of hours or
    days it allows wing slopes of hundreds of ATM sd units.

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
    g_floor : float or None
        Lower bound on g on the constraint grid. None turns the constraint
        off (the fit can then have butterfly arbitrage).
    g_sd_range : tuple of float
        Range of the constraint grid, in ATM standard deviations sqrt(w_atm).
    g_n_points : int
        Number of points of the constraint grid.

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
    if g_floor is not None and not (np.isfinite(g_floor) and g_floor >= 0):
        raise ValueError("g_floor must be finite and >= 0, or None")
    if not g_sd_range[0] < 0 < g_sd_range[1]:
        raise ValueError("g_sd_range must contain 0")
    if g_n_points < 2:
        raise ValueError("g_n_points must be at least 2")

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

    def g_scaled(x: FloatArray, kg: FloatArray) -> FloatArray:
        # g in rescaled units, with wt' and wt'' derivatives in kt: every
        # term is scale-free except w'**2 / 16, which becomes s**2 wt'**2 / 16
        a, b, rho, m, sigma = x
        d = kg - m
        r = np.sqrt(d * d + sigma * sigma)
        # w <= 0 can only happen at infeasible iterates; flooring it makes g
        # very negative there, which pushes the optimiser back
        wg = np.maximum(a + b * (rho * d + r), 1e-12)
        w1 = b * (rho + d / r)
        w2 = b * sigma * sigma / r**3
        out: FloatArray = (
            (1 - kg * w1 / (2 * wg)) ** 2
            - w1 * w1 / (4 * wg)
            - s * s * w1 * w1 / 16
            + w2 / 2
        )
        return out

    constraints: list[dict[str, Any]] = [
        {"type": "ineq", "fun": lambda x: x[0] + x[1] * x[4] * np.sqrt(1 - x[2] ** 2)},
        # Lee bounds on the original b = s*b~
        {"type": "ineq", "fun": lambda x: 1 - s * x[1] * (1 + x[2]) / 2},
        {"type": "ineq", "fun": lambda x: 1 - s * x[1] * (1 - x[2]) / 2},
    ]
    kt_min, kt_max = float(kt.min()), float(kt.max())
    span = kt_max - kt_min
    if g_floor is not None:
        kg = np.linspace(
            min(g_sd_range[0], kt_min - 1.0),
            max(g_sd_range[1], kt_max + 1.0),
            g_n_points,
        )
        floor = float(g_floor)
        constraints.append({"type": "ineq", "fun": lambda x: g_scaled(x, kg) - floor})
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
