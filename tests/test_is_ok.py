"""Unit tests of DensityResult.is_ok on hand-built results.

The base case is the Black-Scholes density, which on the k axis is normal
with mean -w/2 and variance w. Each test changes one field at a time.
"""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
from scipy.stats import norm

from oid.types import DensityResult, SVIParams

T = 1.0 / 365.0
VOL = 0.15
W = VOL**2 * T  # total variance
SD = float(np.sqrt(W))


def _result(**changes: object) -> DensityResult:
    """Return a valid Black-Scholes DensityResult; ``changes`` overrides fields."""
    k_grid = np.linspace(-10 * SD, 10 * SD, 2001)
    dist = norm(loc=-W / 2, scale=SD)
    q = np.asarray(dist.pdf(k_grid), dtype=np.float64)
    as_of = datetime(2024, 7, 31, 18, 0, tzinfo=UTC)
    base = DensityResult(
        as_of=as_of,
        expiry=as_of + timedelta(days=1),
        T=T,
        F=5500.0,
        D=1.0,
        k_grid=k_grid,
        q=q,
        cdf=lambda k: np.asarray(dist.cdf(k), dtype=np.float64),
        sf=lambda k: np.asarray(dist.sf(k), dtype=np.float64),
        ppf=None,
        atm_quotes=pd.DataFrame(),
        k_min_quoted=-5 * SD,
        k_max_quoted=5 * SD,
        # b = 0: flat smile, w(k) = a, g(k) = 1
        svi_params=SVIParams(a=W, b=0.0, rho=0.0, m=0.0, sigma=0.1, T=T),
        svi_rmse_iv=0.002,
        g_min=1.0,
        mass_in_grid=float(np.trapezoid(q, k_grid)),
        n_quotes=40,
    )
    return replace(base, **changes)  # type: ignore[arg-type]


def test_valid_result_is_ok() -> None:
    assert _result().is_ok()


def test_poor_fit_is_rejected() -> None:
    assert not _result(svi_rmse_iv=0.02).is_ok()


def test_nan_rmse_is_rejected() -> None:
    assert not _result(svi_rmse_iv=np.nan).is_ok()


def test_butterfly_arbitrage_is_rejected() -> None:
    res = _result()
    q = res.q.copy()
    q[900:950] = -1e-3
    assert not replace(res, q=q, g_min=-0.5).is_ok()


def test_nan_g_min_is_rejected() -> None:
    assert not _result(g_min=np.nan).is_ok()


def test_tiny_arbitrage_is_accepted() -> None:
    # decision week3-02: g_min >= -g_tol is accepted. g close to 0 means q
    # close to 0, so the negative value goes in the tail (k = -9 sd), where
    # it changes the mass by a negligible amount. The stored q keeps it.
    res = _result()
    q = res.q.copy()
    q[100] = -1e-12
    tiny = replace(res, q=q, g_min=-1e-12)
    assert tiny.is_ok()
    assert tiny.q[100] == -1e-12


def test_narrow_grid_is_rejected() -> None:
    # +/- 2 standard deviations: mass about 0.954
    k_grid = np.linspace(-W / 2 - 2 * SD, -W / 2 + 2 * SD, 2001)
    q = np.asarray(norm.pdf(k_grid, loc=-W / 2, scale=SD), dtype=np.float64)
    res = _result(k_grid=k_grid, q=q, mass_in_grid=float(np.trapezoid(q, k_grid)))
    assert not res.is_ok()


def test_mass_above_one_is_rejected() -> None:
    res = _result()
    assert not replace(res, q=1.01 * res.q).is_ok()


def test_nan_in_density_is_rejected() -> None:
    res = _result()
    q = res.q.copy()
    q[500] = np.nan
    assert not replace(res, q=q).is_ok()


def test_thresholds_are_arguments() -> None:
    res = _result(svi_rmse_iv=0.02, g_min=-1e-6)
    assert not res.is_ok()
    assert res.is_ok(max_rmse_iv=0.03, g_tol=1e-5)


def test_mixture_skips_the_g_check() -> None:
    # a mixture has no butterfly arbitrage by construction: g_min is NaN
    res = _result(svi_params=None, model="mixture", g_min=np.nan)
    assert res.is_ok()
    assert not replace(res, svi_rmse_iv=0.02).is_ok()
    assert not replace(res, svi_rmse_iv=np.nan).is_ok()
