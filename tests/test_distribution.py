"""Tests for oid.density.distribution: k grid, density, cdf and sf."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq
from scipy.stats import norm

from oid.density.checks import check_density
from oid.density.distribution import density, make_k_grid, svi_cdf, svi_sf
from oid.density.svi import fit_svi, svi_w
from oid.evaluation.models import (
    black_prices,
    bs_density,
    mixture_density,
    mixture_prices,
)
from oid.types import FloatArray, SVIParams


def realistic_params(t: float = 1 / 365, atm_vol: float = 0.15) -> SVIParams:
    """Skewed SPX-like smile, same shape as in test_svi, scaled to expiry t."""
    s = atm_vol * np.sqrt(t)  # ATM standard deviation of x = ln(S_T / F)
    b, rho, m, sig = 0.4, -0.6, 0.3, 1.2
    a = 1.0 - b * (rho * (-m) + np.sqrt(m**2 + sig**2))
    return SVIParams(a=s * s * a, b=s * b, rho=rho, m=s * m, sigma=s * sig, T=t)


def flat_params(sigma_bs: float = 0.2, t: float = 0.25) -> SVIParams:
    """SVI with b = 0: w(k) = a is flat, i.e. Black-Scholes with vol sigma_bs."""
    return SVIParams(a=sigma_bs**2 * t, b=0.0, rho=0.0, m=0.0, sigma=0.1, T=t)


REALISTIC = realistic_params()
EXPIRIES = [1 / 365, 7 / 365, 30 / 365, 0.5]


# ---------- make_k_grid ----------


def test_grid_is_symmetric_and_spans_n_sd() -> None:
    grid = make_k_grid(REALISTIC, n_sd=10.0, n_points=2001)
    atm_sd = np.sqrt(svi_w(REALISTIC, [0.0])[0])
    assert grid.shape == (2001,)
    assert np.all(np.diff(grid) > 0)
    assert grid[0] == pytest.approx(-10 * atm_sd)
    assert grid[-1] == pytest.approx(10 * atm_sd)
    assert grid[1000] == pytest.approx(0.0, abs=1e-15)  # odd n_points: k = 0 on grid


@pytest.mark.parametrize(("n_sd", "n_points"), [(0.0, 101), (-1.0, 101), (5.0, 2)])
def test_grid_rejects_bad_arguments(n_sd: float, n_points: int) -> None:
    with pytest.raises(ValueError):
        make_k_grid(REALISTIC, n_sd=n_sd, n_points=n_points)


def test_grid_rejects_non_positive_atm_variance() -> None:
    bad = SVIParams(a=-0.01, b=0.0, rho=0.0, m=0.0, sigma=0.1, T=0.1)
    with pytest.raises(ValueError):
        make_k_grid(bad)


# ---------- density ----------


def test_flat_smile_gives_black_scholes_density() -> None:
    # known density: with w constant, x = ln(S_T/F) ~ N(-w/2, w)
    sigma_bs, t = 0.2, 0.25
    p = flat_params(sigma_bs, t)
    grid = make_k_grid(p)
    expected = bs_density(grid, F=100.0, T=t, r=0.0, sigma=sigma_bs)
    np.testing.assert_allclose(density(p, grid), expected, rtol=1e-12, atol=1e-300)


@pytest.mark.parametrize("t", EXPIRIES)
def test_density_is_admissible(t: float) -> None:
    # non-negative, finite, mass ~ 1 inside the default grid
    p = realistic_params(t)
    grid = make_k_grid(p)
    mass = check_density(grid, density(p, grid), mass_tol=1e-3)
    assert mass == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("t", EXPIRIES)
def test_density_is_a_martingale(t: float) -> None:
    # E[S_T / F] = E[exp(x)] = 1: the forward is the mean of S_T under Q
    p = realistic_params(t)
    grid = make_k_grid(p)
    mean_exp = np.trapezoid(np.exp(grid) * density(p, grid), grid)
    assert mean_exp == pytest.approx(1.0, abs=1e-3)


def test_density_negative_for_arbitrage_params() -> None:
    # same parameters as test_g_negative_for_arbitrage_params: g < 0 -> q < 0
    bad = SVIParams(a=0.0, b=1.0, rho=-0.9, m=0.0, sigma=0.05, T=0.1)
    q = density(bad, np.linspace(-1, 1, 201))
    assert np.min(q) < 0


def test_density_rejects_non_positive_variance() -> None:
    bad = SVIParams(a=-0.01, b=0.0, rho=0.0, m=0.0, sigma=0.1, T=0.1)
    with pytest.raises(ValueError):
        density(bad, np.linspace(-0.1, 0.1, 11))


# ---------- svi_cdf and svi_sf ----------


def test_flat_smile_cdf_and_sf_are_normal() -> None:
    p = flat_params()
    w = p.a
    k = np.linspace(-0.5, 0.5, 101)
    np.testing.assert_allclose(svi_cdf(p, k), norm.cdf(k, -w / 2, np.sqrt(w)))
    np.testing.assert_allclose(svi_sf(p, k), norm.sf(k, -w / 2, np.sqrt(w)))


@pytest.mark.parametrize("t", EXPIRIES)
def test_cdf_plus_sf_is_one(t: float) -> None:
    p = realistic_params(t)
    k = make_k_grid(p, n_sd=6)
    np.testing.assert_allclose(svi_cdf(p, k) + svi_sf(p, k), 1.0, atol=1e-14)


@pytest.mark.parametrize("t", EXPIRIES)
def test_cdf_is_integral_of_density(t: float) -> None:
    # cdf(k) - cdf(k0) = integral of q from k0 to k
    p = realistic_params(t)
    grid = make_k_grid(p, n_points=20001)
    integral = cumulative_trapezoid(density(p, grid), grid, initial=0.0)
    cdf = svi_cdf(p, grid)
    np.testing.assert_allclose(cdf - cdf[0], integral, atol=1e-6)


def test_cdf_is_increasing() -> None:
    k = make_k_grid(REALISTIC, n_sd=8)
    assert np.all(np.diff(svi_cdf(REALISTIC, k)) > 0)
    assert np.all(np.diff(svi_sf(REALISTIC, k)) < 0)


def test_sf_accurate_in_far_right_tail() -> None:
    # sf is computed directly, so it stays accurate where 1 - cdf would be 0
    atm_sd = np.sqrt(svi_w(REALISTIC, [0.0])[0])
    k = 20 * atm_sd
    exact, _ = quad(
        lambda x: float(density(REALISTIC, np.array([x]))[0]),
        k,
        k + 40 * atm_sd,
        epsabs=0,
        epsrel=1e-12,
        limit=1000,
    )
    assert 1 - svi_cdf(REALISTIC, [k])[0] < 1e-15  # 1 - cdf has lost everything
    assert svi_sf(REALISTIC, [k])[0] == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("k", [-50.0, -5.0, 5.0, 50.0])
def test_cdf_and_sf_strictly_inside_unit_interval(k: float) -> None:
    # the PIT u = cdf(X) must never be exactly 0 or 1, even for huge moves
    for value in (svi_cdf(REALISTIC, [k])[0], svi_sf(REALISTIC, [k])[0]):
        assert 0.0 < value < 1.0


def test_cdf_accepts_scalars_and_lists() -> None:
    assert svi_cdf(REALISTIC, 0.0).shape == ()
    assert svi_cdf(REALISTIC, [0.0, 0.01]).shape == (2,)


# ---------- end to end: known model -> IV -> SVI fit -> density ----------


def _black_total_variance(
    price: float, fwd: float, strike: float, t: float, is_call: bool
) -> float:
    """Invert Black-76 (r = 0) for the total variance w = sigma**2 * t."""

    def error(sigma: float) -> float:
        call, put = black_prices(fwd, np.array([strike]), t, 0.0, sigma)
        return float((call if is_call else put)[0]) - price

    sigma = brentq(error, 1e-4, 5.0, xtol=1e-14)
    return float(sigma**2 * t)


MIXTURE = {"weights": [0.8, 0.2], "sigmas": [0.12, 0.20], "shifts": [0.001, -0.004]}


def _mixture_q(k: FloatArray, fwd: float, t: float) -> FloatArray:
    return mixture_density(k, fwd, t, 0.0, **MIXTURE)


def test_fit_then_density_recovers_mixture_density() -> None:
    # 2-day SPX-like chain from a known model: calm regime + wider "news" regime
    fwd, t = 5000.0, 2 / 365
    strikes = np.arange(4750.0, 5201.0, 5.0)
    calls, puts = mixture_prices(fwd, strikes, t, 0.0, **MIXTURE)
    # out-of-the-money options only: puts below the forward, calls above
    w = np.array(
        [
            _black_total_variance(c, fwd, strike, t, is_call=True)
            if strike >= fwd
            else _black_total_variance(p, fwd, strike, t, is_call=False)
            for strike, c, p in zip(
                strikes.tolist(), calls.tolist(), puts.tolist(), strict=True
            )
        ]
    )
    params = fit_svi(np.log(strikes / fwd), w, np.ones_like(w), t)

    grid = make_k_grid(params)
    q_true = _mixture_q(grid, fwd, t)
    # raw SVI cannot follow a mixture exactly: allow 10% of the peak
    assert np.max(np.abs(density(params, grid) - q_true)) < 0.1 * q_true.max()

    # probabilities of a 1% fall and a 1% rise, as used by part B, within 1 point
    def true_q(x: float) -> float:
        return float(_mixture_q(np.array([x]), fwd, t)[0])

    k_down, k_up = np.log(0.99), np.log(1.01)
    p_down = quad(true_q, -1.0, k_down)[0]
    p_up = quad(true_q, k_up, 1.0)[0]
    assert svi_cdf(params, [k_down])[0] == pytest.approx(p_down, abs=0.01)
    assert svi_sf(params, [k_up])[0] == pytest.approx(p_up, abs=0.01)
