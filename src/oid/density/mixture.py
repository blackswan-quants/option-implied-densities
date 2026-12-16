"""Mixture of lognormals: prices, density, cdf, ppf and fit.

Alternative to SVI for the event snapshots (Bahra 1997, Melick-Thomas 1997).
x = ln(S_T / F) is a mixture of n normals (see MixtureParams), so:

- every option price is the weighted average of n Black prices, in closed
  form and free of arbitrage by construction (the density is positive);
- density, cdf and sf are in closed form, and the ppf is bracketed exactly
  by the quantiles of the components;
- with two components the smile can have a concave hump around the money,
  the shape of a priced jump (bimodal density), which a convex SVI smile
  cannot follow; a third, wide and light component gives the fat left tail
  of the steep SPX put skew, which two lognormals alone cannot produce.

All prices here are undiscounted and in units of the forward: an option of
log-moneyness k is worth C / (D F). The fit uses the out-of-the-money
quotes, puts for k < 0 and calls for k >= 0, as implied_vols does.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize
from scipy.stats import norm, qmc

from oid.types import FloatArray, MixtureParams

N_COMPONENTS = (2, 3)
"""Numbers of components accepted by fit_mixture."""
_MIN_WEIGHT = 1e-3
"""Default lower bound of each weight. Low on purpose: on the real smiles the
wide component that makes the put wing weighs 0.1-0.3%, and a bound of 1%
leaves the far put wing 3-5 vol points off."""
_S_MAX = 10.0
"""Upper bound of the component sds, in ATM standard deviations."""
_N_STARTS = 256
"""Quasi-random starting points evaluated by fit_mixture (multi-start)."""
_N_REFINE = 16
"""Number of starting points refined by the optimiser."""
_VEGA_FLOOR = 1e-12
"""Floor of the vega that divides the price errors (far wings)."""
_IV_SD_LO = 1e-8
"""Lower end of the total sd search range of mixture_implied_w."""
_IV_SD_HI = 10.0
"""Upper end of the total sd search range of mixture_implied_w."""
_IV_ITER = 200
"""Bisection steps of mixture_implied_w (in log sd)."""


class MixtureFitError(RuntimeError):
    """Raised when the mixture fit does not converge to a valid fit."""


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def mixture_from_forwards(
    weights: Sequence[float] | FloatArray,
    log_forwards: Sequence[float] | FloatArray,
    sds: Sequence[float] | FloatArray,
    T: float,
) -> MixtureParams:
    """Build MixtureParams from weights, component forwards and sds.

    The weights are normalised to sum to one and the log-forwards are all
    shifted by the same constant so that the mean is the forward,
    sum_i w_i exp(u_i) = 1: only their differences matter. Components are
    then ordered by forward, ties by sd.

    Parameters
    ----------
    weights : sequence of float
        Positive weights, normalised here.
    log_forwards : sequence of float
        ln(F_i / F) up to a common constant.
    sds : sequence of float
        Total sds, > 0.
    T : float
        Time to expiry in years.

    Returns
    -------
    MixtureParams
        Parameters with E[exp(x)] = 1.
    """
    w = np.asarray(weights, dtype=np.float64)
    u = np.asarray(log_forwards, dtype=np.float64)
    s = np.asarray(sds, dtype=np.float64)
    if not (w.ndim == 1 and w.shape == u.shape == s.shape and w.size >= 1):
        raise ValueError("weights, log_forwards and sds must have the same length")
    if not np.all(np.isfinite(w) & np.isfinite(u) & np.isfinite(s)):
        raise ValueError("weights, log_forwards and sds must be finite")
    if np.any(w <= 0) or np.any(s <= 0):
        raise ValueError("weights and sds must be positive")
    w = w / w.sum()
    # log(sum w exp(u)), written to avoid overflow
    u_max = float(u.max())
    u = u - (u_max + np.log(np.sum(w * np.exp(u - u_max))))
    order = np.lexsort((s, u))
    w, u, s = w[order], u[order], s[order]
    return MixtureParams(
        weights=tuple(float(x) for x in w),
        mus=tuple(float(x) for x in u - s * s / 2),
        sds=tuple(float(x) for x in s),
        T=float(T),
    )


def mixture_from_split(
    p: float, s1: float, s2: float, jump: float, T: float
) -> MixtureParams:
    """Two-component mixture from weight, sds and distance of the forwards.

    Parameters
    ----------
    p : float
        Weight of the component with forward F1, in (0, 1).
    s1, s2 : float
        Total sds of the two components, > 0.
    jump : float
        ln(F2 / F1).
    T : float
        Time to expiry in years.

    Returns
    -------
    MixtureParams
        Parameters with E[exp(x)] = 1, ordered by forward.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    return mixture_from_forwards([p, 1.0 - p], [0.0, jump], [s1, s2], T)


def _components(params: MixtureParams) -> zip[tuple[float, float, float]]:
    """(weight, mean, sd) of each component."""
    return zip(params.weights, params.mus, params.sds, strict=True)


# ---------------------------------------------------------------------------
# Prices and implied vols
# ---------------------------------------------------------------------------


def _black_otm(u: npt.ArrayLike, s: npt.ArrayLike, k: npt.ArrayLike) -> FloatArray:
    """Undiscounted OTM Black price in units of F.

    Forward exp(u), total sd s, strike exp(k): put for k < 0, call for
    k >= 0. Arrays broadcast.
    """
    u = np.asarray(u, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    d1 = (u - k) / s + s / 2
    d2 = d1 - s
    call = np.exp(u) * norm.cdf(d1) - np.exp(k) * norm.cdf(d2)
    put = np.exp(k) * norm.cdf(-d2) - np.exp(u) * norm.cdf(-d1)
    return np.asarray(np.where(k < 0, put, call), dtype=np.float64)


def mixture_otm_prices(params: MixtureParams, k: npt.ArrayLike) -> FloatArray:
    """Undiscounted OTM option prices of the mixture, in units of F.

    Puts for k < 0, calls for k >= 0: the price of the option is
    D * F * mixture_otm_prices(k).

    Parameters
    ----------
    params : MixtureParams
        Mixture parameters.
    k : array_like
        Log-forward-moneyness ln(K / F).

    Returns
    -------
    FloatArray
        sum_i w_i * Black(F_i), same shape as k.
    """
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros(k.shape, dtype=np.float64)
    for wi, mi, si in _components(params):
        out += wi * _black_otm(mi + si**2 / 2, si, k)
    return out


def black_otm_from_w(k: npt.ArrayLike, w: npt.ArrayLike) -> FloatArray:
    """Undiscounted OTM Black price in units of F from total variance w.

    Parameters
    ----------
    k : array_like
        Log-forward-moneyness.
    w : array_like
        Total implied variance, > 0.

    Returns
    -------
    FloatArray
        Put price for k < 0, call price for k >= 0.
    """
    k = np.asarray(k, dtype=np.float64)
    s = np.sqrt(np.asarray(w, dtype=np.float64))
    return _black_otm(np.zeros_like(k), s, k)


def black_vega_from_w(k: npt.ArrayLike, w: npt.ArrayLike) -> FloatArray:
    """Compute the vega of the OTM Black price (units of F) by the total sd.

    Same for puts and calls: phi(d1), with d1 = -k / sqrt(w) + sqrt(w) / 2.

    Parameters
    ----------
    k : array_like
        Log-forward-moneyness.
    w : array_like
        Total implied variance, > 0.

    Returns
    -------
    FloatArray
        Vega with respect to the total sd sqrt(w).
    """
    k = np.asarray(k, dtype=np.float64)
    s = np.sqrt(np.asarray(w, dtype=np.float64))
    return np.asarray(norm.pdf(-k / s + s / 2), dtype=np.float64)


def mixture_implied_w(params: MixtureParams, k: npt.ArrayLike) -> FloatArray:
    """Total implied variance w(k) of the mixture prices.

    Inverts the Black price of each OTM option by bisection on the log of
    the total sd, vectorised over k. NaN where the price is too small to be
    inverted (far wings, price below about 1e-300) or outside the Black
    range.

    Parameters
    ----------
    params : MixtureParams
        Mixture parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    FloatArray
        w(k) = iv(k)**2 * T, same shape as k.
    """
    k = np.asarray(k, dtype=np.float64)
    target = mixture_otm_prices(params, k)
    lo = np.full(k.shape, np.log(_IV_SD_LO))
    hi = np.full(k.shape, np.log(_IV_SD_HI))
    zero = np.zeros_like(k)
    ok = (target > _black_otm(zero, np.exp(lo), k)) & (
        target < _black_otm(zero, np.exp(hi), k)
    )
    for _ in range(_IV_ITER):
        mid = (lo + hi) / 2
        above = _black_otm(zero, np.exp(mid), k) > target
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    s = np.exp((lo + hi) / 2)
    return np.asarray(np.where(ok & (target > 0), s * s, np.nan), dtype=np.float64)


# ---------------------------------------------------------------------------
# Density, cdf, sf, ppf
# ---------------------------------------------------------------------------


def mixture_density(params: MixtureParams, k: npt.ArrayLike) -> FloatArray:
    """Density q(k) of x = ln(S_T / F): sum_i w_i N(mu_i, s_i)."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros(k.shape, dtype=np.float64)
    for wi, mi, si in _components(params):
        out += wi * norm.pdf(k, loc=mi, scale=si)
    return out


def mixture_cdf(params: MixtureParams, k: npt.ArrayLike) -> FloatArray:
    """CDF Q(x <= k), in closed form."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros(k.shape, dtype=np.float64)
    for wi, mi, si in _components(params):
        out += wi * norm.cdf(k, loc=mi, scale=si)
    return out


def mixture_sf(params: MixtureParams, k: npt.ArrayLike) -> FloatArray:
    """Survival function Q(x > k), computed directly (not 1 - cdf)."""
    k = np.asarray(k, dtype=np.float64)
    out = np.zeros(k.shape, dtype=np.float64)
    for wi, mi, si in _components(params):
        out += wi * norm.sf(k, loc=mi, scale=si)
    return out


def mixture_ppf(params: MixtureParams, p: npt.ArrayLike) -> FloatArray:
    """Inverse cdf, ppf(p) -> k, for p strictly in (0, 1).

    The quantile of the mixture lies between the smallest and the largest
    quantile of the components at the same p, so brentq always has a valid
    bracket. In the lower half the root is found on the cdf, in the upper
    half on the sf, so far-tail quantiles keep their precision.

    Parameters
    ----------
    params : MixtureParams
        Mixture parameters.
    p : array_like
        Probabilities in (0, 1).

    Returns
    -------
    FloatArray
        Quantiles, same shape as p.
    """
    p_arr = np.asarray(p, dtype=np.float64)

    def scalar(pi: float) -> float:
        if not 0.0 < pi < 1.0:
            raise ValueError(f"p must be strictly between 0 and 1, got {pi}")
        ends = [float(norm.ppf(pi, loc=m, scale=s)) for _, m, s in _components(params)]
        a, b = min(ends), max(ends)
        if a == b:
            return a
        if pi <= 0.5:

            def f(x: float) -> float:
                return float(mixture_cdf(params, x)) - pi

        else:
            q = 1.0 - pi

            def f(x: float) -> float:
                return q - float(mixture_sf(params, x))

        return float(brentq(f, a, b, xtol=1e-14, rtol=4 * np.finfo(float).eps))

    out = np.array([scalar(float(x)) for x in p_arr.ravel()], dtype=np.float64)
    return out.reshape(p_arr.shape)


def make_mixture_k_grid(
    params: MixtureParams,
    n_points: int = 2001,
    *,
    k_min_quoted: float | None = None,
    k_max_quoted: float | None = None,
    tail_mass: float = 1e-5,
) -> FloatArray:
    """Uniform k grid that leaves at most tail_mass beyond each end.

    Each end is the outermost of the component quantiles at tail_mass (so
    the mass beyond it is at most tail_mass), widened to cover the quoted
    range with a margin of one ATM sd, as in make_k_grid.

    Parameters
    ----------
    params : MixtureParams
        Fitted parameters.
    n_points : int
        Number of grid points.
    k_min_quoted, k_max_quoted : float or None
        Quoted range of the fit.
    tail_mass : float
        Largest mass allowed beyond each end, in (0, 0.5).

    Returns
    -------
    FloatArray
        Strictly increasing grid of k.
    """
    if n_points < 3:
        raise ValueError("n_points must be at least 3")
    if not 0 < tail_mass < 0.5:
        raise ValueError("tail_mass must be in (0, 0.5)")
    k_lo = min(float(norm.ppf(tail_mass, m, s)) for _, m, s in _components(params))
    k_hi = max(float(norm.isf(tail_mass, m, s)) for _, m, s in _components(params))
    atm_sd = float(np.sqrt(mixture_implied_w(params, [0.0])[0]))
    if k_min_quoted is not None:
        k_lo = min(k_lo, k_min_quoted - atm_sd)
    if k_max_quoted is not None:
        k_hi = max(k_hi, k_max_quoted + atm_sd)
    return np.linspace(k_lo, k_hi, n_points)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------


def fit_mixture(
    k: FloatArray,
    w: FloatArray,
    weights: FloatArray,
    T: float,
    *,
    n_components: int = 3,
    sigma_min: float | None = None,
    min_weight: float = _MIN_WEIGHT,
    seed: int = 0,
) -> MixtureParams:
    """Fit a mixture of n lognormals to the market smile.

    Same inputs as fit_svi. The objective is the weighted mean of squared
    errors in implied vol, with the weights of implied_vols (1 / spread by
    default), as for SVI. The vol error of each quote is the price error
    divided by the Black vega at the market vol (first order), so the deep
    OTM quotes, whose prices are tiny, weigh as much as the ATM ones: a fit
    on raw price errors ignores them and misses the put skew.

    Free parameters, for n components: n - 1 weights, n - 1 differences of
    the component forwards and n sds. The forwards are shifted so that the
    mixture prices the forward exactly (see mixture_from_forwards). The fit
    works in units of the ATM sd s = sqrt(w_atm), so the same starts and
    bounds work at any expiry.

    Multi-start: the objective has many local minima, so it is evaluated
    on _N_STARTS quasi-random starts (Sobol, fixed seed: the fit is
    deterministic) plus a few single lognormals, and the best _N_REFINE
    are refined with L-BFGS-B.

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
    n_components : int
        2 (a jump: two scenarios) or 3 (also a wide, light component for
        the left tail).
    sigma_min : float or None
        Lower bound of each component sd, in units of k. None means the
        median spacing between quoted k: a component narrower than the
        strike grid is not identified by the quotes and would put a needle
        in the density.
    min_weight : float
        Lower bound of each weight, in (0, 1 / n_components).
    seed : int
        Seed of the Sobol starts.

    Returns
    -------
    MixtureParams
        Fitted parameters, components ordered by forward.

    Raises
    ------
    ValueError
        If the inputs cannot be fitted.
    MixtureFitError
        If no start converges, or the best fit is worse than one lognormal.
    """
    k = np.asarray(k, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if n_components not in N_COMPONENTS:
        raise ValueError(f"n_components must be one of {N_COMPONENTS}")
    n = n_components
    n_free = 3 * n - 2
    if not (k.ndim == 1 and k.shape == w.shape == weights.shape):
        raise ValueError("k, w and weights must be 1-D arrays of the same length")
    if k.size <= n_free:
        raise ValueError(
            f"the mixture has {n_free} free parameters, got only {k.size} quotes"
        )
    if not np.all(np.isfinite(k) & np.isfinite(w) & np.isfinite(weights)):
        raise ValueError("k, w and weights must be finite")
    if np.any(w <= 0) or np.any(weights < 0) or not np.any(weights > 0):
        raise ValueError("w must be > 0, weights >= 0 and not all zero")
    if not T > 0:
        raise ValueError("T must be positive")
    if not 0.0 < min_weight < 1.0 / n:
        raise ValueError("min_weight must be in (0, 1 / n_components)")
    if sigma_min is None:
        sigma_min = float(np.median(np.diff(np.unique(k))))
    if not (np.isfinite(sigma_min) and sigma_min > 0):
        raise ValueError("sigma_min must be positive and finite")

    order = np.argsort(k)
    w_atm = float(np.interp(0.0, k[order], w[order]))
    s = float(np.sqrt(w_atm))
    price = black_otm_from_w(k, w)
    # vol error in units of the ATM sd: d(price) / (vega * s)
    scale = np.maximum(black_vega_from_w(k, w), _VEGA_FLOOR) * s
    wn = weights / weights.mean()
    span = float(k.max() - k.min()) / s
    a_lo = sigma_min / s
    if not a_lo < 1.0:
        raise ValueError("sigma_min must be below the ATM sd")

    # x = [r_1..r_n, v_2..v_n, a_1..a_n] in ATM sd units: weights r / sum(r),
    # log-forwards v (v_1 = 0) up to a constant, sds a. r >= r_min gives
    # every weight >= min_weight.
    r_min = min_weight * (n - 1) / (1.0 - min_weight)
    v_max = max(span, 2.0)
    bounds = [(r_min, 1.0)] * n + [(-v_max, v_max)] * (n - 1) + [(a_lo, _S_MAX)] * n
    i_v, i_a = n, 2 * n - 1  # first index of v and of a in x

    def unpack(x: FloatArray) -> MixtureParams:
        v = np.concatenate([[0.0], x[i_v:i_a]])
        return mixture_from_forwards(x[:i_v], v * s, x[i_a:] * s, T)

    is_put = k < 0
    ek = np.exp(k)
    c_w = 2.0 * wn / (scale * scale * k.size)

    def objective(x: FloatArray) -> tuple[float, FloatArray]:
        # value and analytic gradient; components on the rows
        r = x[:i_v]
        big_r = float(r.sum())
        wt = r / big_r
        v = np.concatenate([[0.0], x[i_v:i_a]]) * s
        sd = x[i_a:] * s
        v_max_ = float(v.max())
        e_v = np.exp(v - v_max_)
        u = v - (v_max_ + np.log(float(np.sum(wt * e_v))))
        eu = np.exp(u)
        sd_col = sd[:, None]
        d1 = (u[:, None] - k) / sd_col + sd_col / 2
        d2 = d1 - sd_col
        # OTM side only, as in _black_otm: no cancellation in the far wings
        n1 = norm.cdf(np.where(is_put, -d1, d1))
        n2 = norm.cdf(np.where(is_put, -d2, d2))
        sign = np.where(is_put, -1.0, 1.0)
        b = sign * (eu[:, None] * n1 - ek * n2)
        db_du = sign * eu[:, None] * n1
        vega = eu[:, None] * norm.pdf(d1)
        model = wt @ b
        res = model - price
        value = float(np.sum(c_w * res * res) / 2.0)
        # dP/dc, with u = v - c
        dp_dc = -(wt @ db_du)
        dp_dw = b + np.outer(eu, dp_dc)  # through c = log sum w e^v
        dp_dr = (dp_dw - wt @ dp_dw) / big_r
        dp_dv = (wt[:, None] * db_du + np.outer(wt * eu, dp_dc)) * s
        dp_da = wt[:, None] * vega * s
        jac = np.vstack([dp_dr, dp_dv[1:], dp_da])
        grad = jac @ (c_w * res)
        return value, np.asarray(grad, dtype=np.float64)

    # starts: Sobol points (forwards within +/- 4 ATM sd, sds from
    # max(a_lo, 0.2) to 5 ATM sd on a log scale) and single lognormals
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    sob = qmc.Sobol(d=len(bounds), scramble=True, seed=seed).random(_N_STARTS)
    starts = lo + sob * (hi - lo)
    starts[:, i_v:i_a] = (2 * sob[:, i_v:i_a] - 1) * min(v_max, 4.0)
    a0 = max(a_lo, 0.2)
    starts[:, i_a:] = a0 * (5.0 / a0) ** sob[:, i_a:]
    single = np.array(
        [
            np.concatenate([np.ones(n), np.zeros(n - 1), np.full(n, a)])
            for a in np.linspace(max(0.5, a_lo), 1.5, 11)
        ]
    )
    starts = np.clip(np.vstack([starts, single]), lo, hi)
    start_obj = np.array([objective(x)[0] for x in starts])
    one_lognormal = float(start_obj[-len(single) :].min())

    best = None
    for i in np.argsort(start_obj)[:_N_REFINE]:
        res = minimize(
            objective,
            starts[i],
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 3000},
        )
        if not np.all(np.isfinite(res.x)) or not np.isfinite(res.fun):
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        raise MixtureFitError(
            f"mixture fit did not converge from any start (T={T:.3g})"
        )
    # a mixture contains one lognormal: never worse than it
    if best.fun > one_lognormal * (1 + 1e-6) + 1e-14:
        raise MixtureFitError(
            f"mixture fit worse than one lognormal, did not converge (T={T:.3g})"
        )
    return unpack(np.asarray(best.x, dtype=np.float64))
