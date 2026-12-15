"""Tests for the raw SVI functions in oid.density.svi."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

import oid.density.svi as svi_module
from oid.data.chain import clean_chain, time_to_expiry
from oid.density.distribution import density, make_k_grid
from oid.density.svi import SVIFitError, fit_svi, svi_g, svi_w, svi_w_derivatives
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pricing.forward import implied_forward
from oid.pricing.iv import implied_vols
from oid.types import FloatArray, SVIParams

T = 0.1
TRUE = SVIParams(a=0.01, b=0.1, rho=-0.5, m=0.0, sigma=0.1, T=T)
K_GRID = np.linspace(-0.4, 0.3, 50)


def as_array(p: SVIParams) -> np.ndarray:
    return np.array([p.a, p.b, p.rho, p.m, p.sigma])


# ---------- svi_w ----------


def test_svi_w_at_the_money() -> None:
    # at k = m: w = a + b * sigma
    assert svi_w(TRUE, [0.0])[0] == pytest.approx(TRUE.a + TRUE.b * TRUE.sigma)


def test_svi_w_known_values() -> None:
    expected = [0.04236068, 0.02, 0.02236068]
    np.testing.assert_allclose(svi_w(TRUE, [-0.2, 0.0, 0.2]), expected, rtol=1e-7)


def test_svi_w_negative_rho_gives_left_skew() -> None:
    w = svi_w(TRUE, [-0.2, 0.2])
    assert w[0] > w[1]


# ---------- svi_w_derivatives ----------


def test_derivatives_match_finite_differences() -> None:
    k = np.linspace(-0.5, 0.5, 2001)
    w = svi_w(TRUE, k)
    w1, w2 = svi_w_derivatives(TRUE, k)
    w1_fd = np.gradient(w, k)
    w2_fd = np.gradient(w1_fd, k)
    inner = slice(5, -5)  # finite differences are less accurate at the edges
    np.testing.assert_allclose(w1[inner], w1_fd[inner], atol=1e-5)
    np.testing.assert_allclose(w2[inner], w2_fd[inner], atol=1e-3)


def test_second_derivative_is_positive() -> None:
    _, w2 = svi_w_derivatives(TRUE, np.linspace(-2, 2, 101))
    assert np.all(w2 > 0)


# ---------- svi_g ----------


def test_g_positive_for_good_params() -> None:
    assert np.all(svi_g(TRUE, np.linspace(-1, 1, 201)) > 0)


def test_g_negative_for_arbitrage_params() -> None:
    # very steep wings and a sharp minimum close to zero variance -> butterfly arbitrage
    bad = SVIParams(a=0.0, b=1.0, rho=-0.9, m=0.0, sigma=0.05, T=T)
    assert np.min(svi_g(bad, np.linspace(-1, 1, 201))) < 0


# ---------- fit_svi ----------


def test_fit_recovers_known_params() -> None:
    w = svi_w(TRUE, K_GRID)
    fitted = fit_svi(K_GRID, w, np.ones_like(K_GRID), T)
    np.testing.assert_allclose(as_array(fitted), as_array(TRUE), atol=1e-3)
    assert fitted.T == T


def test_fit_low_rmse_with_noise() -> None:
    rng = np.random.default_rng(0)
    noise = 1e-4
    w = svi_w(TRUE, K_GRID) + rng.normal(0, noise, K_GRID.size)
    fitted = fit_svi(K_GRID, w, np.ones_like(K_GRID), T)
    rmse = np.sqrt(np.mean((svi_w(fitted, K_GRID) - w) ** 2))
    assert rmse < 2 * noise


def test_fit_respects_constraints() -> None:
    rng = np.random.default_rng(1)
    w = svi_w(TRUE, K_GRID) + rng.normal(0, 1e-4, K_GRID.size)
    p = fit_svi(K_GRID, w, np.ones_like(K_GRID), T)
    assert p.b >= 0
    assert -1 < p.rho < 1
    assert p.sigma > 0
    assert p.a + p.b * p.sigma * np.sqrt(1 - p.rho**2) >= -1e-12  # min w >= 0
    assert p.b * (1 + abs(p.rho)) <= 2 + 1e-9  # Roger Lee bound


def _short_smile(
    t: float, atm_vol: float = 0.15
) -> tuple[SVIParams, FloatArray, FloatArray]:
    """Realistic skewed smile at expiry t; k range scales with sqrt(t)."""
    s = atm_vol * np.sqrt(t)
    b, rho, m, sig = 0.4, -0.6, 0.3, 1.2
    a = 1.0 - b * (rho * (-m) + np.sqrt(m**2 + sig**2))
    p = SVIParams(a=s * s * a, b=s * b, rho=rho, m=s * m, sigma=s * sig, T=t)
    k = np.linspace(-5 * s, 3 * s, 40)
    return p, k, svi_w(p, k)


@pytest.mark.parametrize("t_short", [d / 365 for d in range(1, 8)] + [1e-4])
def test_fit_converges_at_realistic_expiries(t_short: float) -> None:
    _, k, w = _short_smile(t_short)
    fitted = fit_svi(k, w, np.ones_like(k), t_short)
    np.testing.assert_allclose(svi_w(fitted, k), w, rtol=1e-4)
    assert fitted.T == t_short


def test_fit_raises_if_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    def failed(fun: Any, x0: Any, **kwargs: Any) -> OptimizeResult:
        return OptimizeResult(
            x=np.asarray(x0), fun=fun(np.asarray(x0)), success=False, message="failed"
        )

    monkeypatch.setattr(svi_module, "minimize", failed)
    _, k, w = _short_smile(2 / 365)
    with pytest.raises(SVIFitError):
        fit_svi(k, w, np.ones_like(k), 2 / 365)


# ---------- sigma floor (needle at k = m on noisy quotes) ----------


def _noisy_flat_smile(
    k: FloatArray, seed: int = 0
) -> tuple[FloatArray, FloatArray, float]:
    """Flat 1-day smile (Black-Scholes, vol 15%) with 0.2% noise on w."""
    t = 1 / 365
    s = 0.15 * np.sqrt(t)
    rng = np.random.default_rng(seed)
    w = s * s * (1 + 2e-3 * rng.standard_normal(k.size))
    return k, w, t


K_NOISY = np.arange(-0.018, 0.0185, 0.001)  # 1-day SPX: 0.001 ~ 5 points


def test_sigma_floor_defaults_to_median_spacing() -> None:
    # dense near the money, sparse in the wings: the median spacing is 0.001
    k = np.concatenate(
        [np.arange(-0.03, -0.018, 0.003), K_NOISY, np.arange(0.021, 0.03, 0.003)]
    )
    k, w, t = _noisy_flat_smile(k, seed=11)  # a seed where sigma collapses
    dk = float(np.median(np.diff(k)))
    assert dk == pytest.approx(0.001)
    unbounded = fit_svi(k, w, np.ones_like(k), t, sigma_min=1e-5)
    assert unbounded.sigma == pytest.approx(1e-5)
    p = fit_svi(k, w, np.ones_like(k), t)
    assert p.sigma == pytest.approx(dk)


def _noisy_bs_quotes() -> tuple[FloatArray, FloatArray, FloatArray, float, Any]:
    """OTM quotes of a 1-day Black-Scholes chain with 0.02 points of noise.

    The case Francesco found: without the floor sigma ends on ~0, rho on
    -0.999, and the density has a needle about 24 times the true one.
    """
    ny = ZoneInfo("America/New_York")
    as_of = datetime(2026, 12, 9, 15, 55, tzinfo=ny)
    expiry = datetime(2026, 12, 10, 16, 0, tzinfo=ny)
    r = 0.05
    model = {"name": "bs", "S0": 5000.0, "sigma": 0.15}
    strikes = np.arange(4800.0, 5201.0, 5.0)
    chain, true_q = make_synthetic_chain(model, strikes, as_of, expiry, r, 0.02, 1)
    t = time_to_expiry(as_of, expiry)
    chain = clean_chain(chain)
    iv = implied_vols(chain, implied_forward(chain, r, t), r, t)
    iv = iv[np.isfinite(iv["w"]) & np.isfinite(iv["weight"])]
    k, w, weight = (iv[c].to_numpy(dtype=float) for c in ("k", "w", "weight"))
    return k, w, weight, t, true_q


def _needle_and_masses(
    p: SVIParams, k: FloatArray, true_q: Any
) -> tuple[float, list[float]]:
    """Max of q / q_true around the vertex, and the grid mass for 2001, 2002 points."""
    fine = np.linspace(p.m - 5 * p.sigma, p.m + 5 * p.sigma, 2001)
    needle = float(np.max(density(p, fine) / true_q(fine)))
    masses = []
    for n in (2001, 2002):
        grid = make_k_grid(p, k_min_quoted=k.min(), k_max_quoted=k.max(), n_points=n)
        masses.append(float(np.trapezoid(density(p, grid), grid)))
    return needle, masses


def test_noisy_chain_has_needle_without_floor() -> None:
    k, w, weight, t, true_q = _noisy_bs_quotes()
    tiny = 1e-3 * np.sqrt(np.interp(0.0, k, w))
    p = fit_svi(k, w, weight, t, sigma_min=tiny)
    needle, masses = _needle_and_masses(p, k, true_q)
    assert p.sigma == pytest.approx(tiny, rel=1e-6)
    assert needle > 10
    assert abs(masses[0] - masses[1]) > 1e-3  # mass depends on the grid


def test_sigma_floor_removes_density_needle() -> None:
    k, w, weight, t, true_q = _noisy_bs_quotes()
    p = fit_svi(k, w, weight, t)
    needle, masses = _needle_and_masses(p, k, true_q)
    assert p.sigma >= float(np.median(np.diff(k))) * (1 - 1e-9)
    assert needle < 1.5
    assert masses[0] == pytest.approx(masses[1], abs=1e-9)
    assert masses[0] == pytest.approx(1.0, abs=1e-6)


def test_sigma_floor_inactive_fit_unchanged() -> None:
    # when the data identify sigma (here 0.1 >> spacing 0.014), the floor
    # changes nothing
    w = svi_w(TRUE, K_GRID)
    p_default = fit_svi(K_GRID, w, np.ones_like(K_GRID), T)
    p_tiny = fit_svi(K_GRID, w, np.ones_like(K_GRID), T, sigma_min=1e-6)
    np.testing.assert_allclose(as_array(p_default), as_array(p_tiny), atol=1e-9)


def test_explicit_sigma_min_is_respected() -> None:
    k, w, t = _noisy_flat_smile(K_NOISY)
    p = fit_svi(k, w, np.ones_like(k), t, sigma_min=0.004)
    assert p.sigma >= 0.004 * (1 - 1e-9)


@pytest.mark.parametrize("bad", [0.0, -0.001, np.nan, np.inf, 1.0])
def test_invalid_sigma_min_raises(bad: float) -> None:
    # 1.0 is above twice the quoted k range
    k, w, t = _noisy_flat_smile(K_NOISY)
    with pytest.raises(ValueError, match="sigma_min"):
        fit_svi(k, w, np.ones_like(k), t, sigma_min=bad)


# ---------- g >= 0 constraint (butterfly arbitrage outside the quotes) ----------


def _arbitrage_outside_quotes() -> tuple[SVIParams, FloatArray, FloatArray, float]:
    """1-day smile with g >= 0 on the quotes but g < 0 just past them.

    In ATM sd units: b = 1, rho = -0.7, m = 0.5, sigma = 1.5 and a < 0. Quotes
    from -4 to +3 sd; g dips to about -0.011 between +3.6 and +5.7 sd, where
    an unconstrained fit is free.
    """
    t = 1 / 365
    s = 0.15 * np.sqrt(t)
    b, rho, m, sig = 1.0, -0.7, 0.5, 1.5
    a = 1.0 - b * (rho * (-m) + np.sqrt(m**2 + sig**2))
    p = SVIParams(a=s * s * a, b=s * b, rho=rho, m=s * m, sigma=s * sig, T=t)
    k = np.linspace(-4 * s, 3 * s, 36)
    return p, k, svi_w(p, k), t


def test_arbitrage_case_is_outside_the_quotes() -> None:
    p, k, _, _ = _arbitrage_outside_quotes()
    s = np.sqrt(float(svi_w(p, 0.0)))
    assert np.min(svi_g(p, k)) > 0
    assert np.min(svi_g(p, np.linspace(3.6 * s, 5.7 * s, 50))) < -0.005


def test_unconstrained_fit_copies_the_arbitrage() -> None:
    _, k, w, t = _arbitrage_outside_quotes()
    fitted = fit_svi(k, w, np.ones_like(k), t, g_floor=None)
    grid = make_k_grid(fitted, k_min_quoted=k.min(), k_max_quoted=k.max())
    assert np.min(svi_g(fitted, grid)) < -0.005


def test_g_constraint_removes_arbitrage_outside_quotes() -> None:
    _, k, w, t = _arbitrage_outside_quotes()
    fitted = fit_svi(k, w, np.ones_like(k), t)
    grid = make_k_grid(fitted, k_min_quoted=k.min(), k_max_quoted=k.max())
    assert np.min(svi_g(fitted, grid)) >= 0.0
    # also far beyond k_grid: no grid point is needed there
    s = np.sqrt(float(svi_w(fitted, 0.0)))
    assert np.min(svi_g(fitted, np.linspace(-500 * s, 500 * s, 100001))) >= 0.0
    # the price: a slightly worse fit, here about 0.1 vol point
    rmse_iv = np.sqrt(np.mean((np.sqrt(svi_w(fitted, k) / t) - np.sqrt(w / t)) ** 2))
    assert rmse_iv < 0.002


def test_g_constraint_matches_svi_g() -> None:
    # the floor holds on the fit's own grid points, so the rescaled g used in
    # the constraint is the same function as svi_g
    _, k, w, t = _arbitrage_outside_quotes()
    floor = 0.05
    fitted = fit_svi(k, w, np.ones_like(k), t, g_floor=floor, g_n_points=200)
    s = np.sqrt(float(np.interp(0.0, k, w)))
    kg = np.linspace(-25 * s, 12 * s, 200)
    assert np.min(svi_g(fitted, kg)) >= floor - 1e-6


def test_g_constraint_inactive_fit_unchanged() -> None:
    # no arbitrage in the data (g >= 0.24 everywhere): the constraint is slack
    w = svi_w(TRUE, K_GRID)
    p_default = fit_svi(K_GRID, w, np.ones_like(K_GRID), T)
    p_free = fit_svi(K_GRID, w, np.ones_like(K_GRID), T, g_floor=None)
    np.testing.assert_allclose(as_array(p_default), as_array(p_free), atol=1e-6)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"g_floor": -1e-3},
        {"g_floor": np.nan},
        {"g_sd_range": (1.0, 12.0)},
        {"g_sd_range": (-25.0, -1.0)},
        {"g_n_points": 1},
    ],
)
def test_invalid_g_constraint_args_raise(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="g_"):
        fit_svi(K_GRID, svi_w(TRUE, K_GRID), np.ones_like(K_GRID), T, **kwargs)
