"""Raw SVI fit of total implied variance and Gatheral-Jacquier g(k)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from oid.types import FloatArray, SVIParams


def fit_svi(
    k: FloatArray,
    w: FloatArray,
    weights: FloatArray,
    T: float,
) -> SVIParams:
    """Fit raw SVI to total variance w(k) by weighted least squares.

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

    Returns
    -------
    SVIParams
        Fitted parameters.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    weights = np.asarray(weights, dtype=float)
    scale = float(np.mean(w**2))

    def to_params(x: FloatArray) -> SVIParams:
        a, b, rho, m, sigma = x
        return SVIParams(a=a, b=b, rho=rho, m=m, sigma=sigma, T=T)

    def objective(x: FloatArray) -> float:
        resid = svi_w(to_params(x), k) - w
        return float(np.sum(weights * resid**2) / scale)

    constraints = [
        # minimum of w is a + b*sigma*sqrt(1 - rho^2) >= 0
        {"type": "ineq", "fun": lambda x: x[0] + x[1] * x[4] * np.sqrt(1 - x[2] ** 2)},
        # Roger Lee wing bounds: b(1 + rho) <= 2 and b(1 - rho) <= 2
        {"type": "ineq", "fun": lambda x: 2 - x[1] * (1 + x[2])},
        {"type": "ineq", "fun": lambda x: 2 - x[1] * (1 - x[2])},
    ]
    w_max = float(np.max(w))
    bounds = [
        (-w_max, w_max),  # a
        (0.0, 2.0),  # b
        (-0.999, 0.999),  # rho
        (float(k.min()) - 1, float(k.max()) + 1),  # m
        (1e-4, 2.0),  # sigma
    ]

    best = None
    for rho0 in (-0.7, -0.3, 0.0, 0.3):
        for sigma0 in (0.05, 0.2):
            x0 = [float(np.min(w)) / 2, 0.1, rho0, 0.0, sigma0]
            res = minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-14, "maxiter": 1000},
            )
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        raise RuntimeError("SVI fit failed: no optimisation was run")

    return to_params(best.x)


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
