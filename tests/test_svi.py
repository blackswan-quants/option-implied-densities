"""Tests for the raw SVI functions in oid.density.svi."""

from __future__ import annotations

import numpy as np
import pytest

from oid.density.svi import fit_svi, svi_g, svi_w, svi_w_derivatives
from oid.types import SVIParams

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
