"""Tests of the mixture of lognormals (oid.density.mixture).

Synthetic chains come from make_synthetic_chain with the "mixture" model,
an independent implementation of the same prices. Scales are those of the
event snapshots: T from 2 hours to 1 day, implied vols from 15% to 150%,
bimodal densities whose smile has a concave hump around the money and, for
three components, a steep put skew (fat left tail) on top of it.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from oid.data.chain import clean_chain
from oid.density.mixture import (
    MixtureFitError,
    black_otm_from_w,
    black_vega_from_w,
    fit_mixture,
    make_mixture_k_grid,
    mixture_cdf,
    mixture_density,
    mixture_from_forwards,
    mixture_from_split,
    mixture_implied_w,
    mixture_otm_prices,
    mixture_ppf,
    mixture_sf,
)
from oid.density.svi import fit_svi, svi_w
from oid.evaluation.models import mixture_prices
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pipeline import run_pipeline
from oid.pricing.forward import implied_forward
from oid.pricing.iv import implied_vols
from oid.types import FloatArray, MixtureParams

AS_OF = datetime(2024, 7, 31, 18, 0, tzinfo=UTC)
R = 0.05
S0 = 5000.0
YEAR_H = 365 * 24


def _t(hours: float) -> float:
    return hours / YEAR_H


# a priced jump one day ahead: two scenarios at -1.2% / +1.2%, ATM vol ~29%
BIMODAL = mixture_from_split(
    0.5, 0.12 * np.sqrt(_t(24)), 0.12 * np.sqrt(_t(24)), 0.024, _t(24)
)


# a priced jump plus a steep put skew: a light, wide component at -3%
SKEW_HUMP = mixture_from_forwards(
    [0.05, 0.45, 0.5],
    [-0.03, -0.01, 0.012],
    [0.8 * np.sqrt(_t(24)), 0.12 * np.sqrt(_t(24)), 0.12 * np.sqrt(_t(24))],
    _t(24),
)

FIELDS = ("weights", "mus", "sds")


def _model(params: MixtureParams) -> dict[str, object]:
    """Synthetic-chain model with the same distribution as params."""
    return {
        "name": "mixture",
        "S0": S0,
        "weights": list(params.weights),
        "sigmas": list(params.vols),
        "shifts": list(params.log_forwards),
    }


def _assert_params_close(
    fit: MixtureParams, true: MixtureParams, rel: float = 1e-3
) -> None:
    assert fit.n == true.n
    for name in FIELDS:
        np.testing.assert_allclose(
            getattr(fit, name), getattr(true, name), rtol=rel, atol=1e-6, err_msg=name
        )


def _quotes(
    params: MixtureParams, step: float, width: float, noise: float = 0.0, seed: int = 0
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """OTM quotes (k, w, weight, iv) of a synthetic chain, as run_pipeline uses."""
    hours = params.T * YEAR_H
    expiry = AS_OF + timedelta(hours=hours)
    strikes = np.arange(S0 * (1 - width), S0 * (1 + width) + 1.0, step)
    chain, _ = make_synthetic_chain(
        _model(params), strikes, AS_OF, expiry, R, noise, seed
    )
    chain = clean_chain(chain)
    fwd = implied_forward(chain, R, params.T)
    iv = implied_vols(chain, fwd, R, params.T)
    iv = iv.loc[np.isfinite(iv["w"]) & np.isfinite(iv["weight"])]
    return (
        iv["k"].to_numpy(dtype=np.float64),
        iv["w"].to_numpy(dtype=np.float64),
        iv["weight"].to_numpy(dtype=np.float64),
        iv["iv"].to_numpy(dtype=np.float64),
    )


def _rmse_iv(params: MixtureParams, k: FloatArray, iv: FloatArray) -> float:
    fit = np.sqrt(mixture_implied_w(params, k) / params.T)
    return float(np.sqrt(np.mean((fit - iv) ** 2)))


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("jump", [-0.05, -0.01, 0.0, 0.01, 0.3])
def test_mean_is_the_forward(jump: float) -> None:
    p = mixture_from_split(0.3, 0.01, 0.02, jump, _t(24))
    mean = sum(w * np.exp(f) for w, f in zip(p.weights, p.log_forwards, strict=True))
    assert mean == pytest.approx(1.0, abs=1e-14)
    assert sum(p.weights) == pytest.approx(1.0, abs=1e-15)
    assert p.jump == pytest.approx(abs(jump), abs=1e-14)


def test_components_are_ordered_by_forward() -> None:
    a = mixture_from_split(0.3, 0.01, 0.02, 0.02, _t(24))
    b = mixture_from_split(0.7, 0.02, 0.01, -0.02, _t(24))
    # same distribution, same labels
    for name in FIELDS:
        np.testing.assert_allclose(getattr(a, name), getattr(b, name), atol=1e-15)
    assert np.all(np.diff(a.log_forwards) > 0)
    three = mixture_from_forwards([1, 2, 3], [0.02, -0.01, 0.0], [0.01] * 3, 1.0)
    assert np.all(np.diff(three.log_forwards) > 0)
    assert three.weights == pytest.approx((2 / 6, 3 / 6, 1 / 6))


def test_jump_is_between_the_two_heaviest_components() -> None:
    assert SKEW_HUMP.jump == pytest.approx(0.022, abs=1e-12)
    assert SKEW_HUMP.n == 3
    assert SKEW_HUMP.vols[0] == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("p", "s1", "s2"), [(0.0, 0.01, 0.01), (1.0, 0.01, 0.01), (0.5, 0.0, 0.01)]
)
def test_bad_parameters_raise(p: float, s1: float, s2: float) -> None:
    with pytest.raises(ValueError):
        mixture_from_split(p, s1, s2, 0.01, _t(24))


def test_bad_lengths_raise() -> None:
    with pytest.raises(ValueError, match="same length"):
        mixture_from_forwards([0.5, 0.5], [0.0], [0.01, 0.01], 1.0)


# ---------------------------------------------------------------------------
# Prices and implied vols
# ---------------------------------------------------------------------------


def test_prices_match_the_synthetic_model() -> None:
    t = BIMODAL.T
    fwd = S0 * np.exp(R * t)
    strikes = np.arange(4800.0, 5200.0, 5.0)
    calls, puts = mixture_prices(fwd, strikes, t, R, **_params_of(BIMODAL))
    k = np.log(strikes / fwd)
    otm = np.where(k < 0, puts, calls) / (np.exp(-R * t) * fwd)
    np.testing.assert_allclose(mixture_otm_prices(BIMODAL, k), otm, atol=1e-13)


def _params_of(params: MixtureParams) -> dict[str, list[float]]:
    return {
        "weights": list(params.weights),
        "sigmas": list(params.vols),
        "shifts": list(params.log_forwards),
    }


def test_no_arbitrage_in_call_prices() -> None:
    # calls decreasing and convex in the strike; Breeden-Litzenberger gives
    # back the density: d2C/dK2 = q_S(K) = q(k) / K (undiscounted, F = 1)
    k = np.linspace(-0.08, 0.08, 4001)
    strike = np.exp(k)
    otm = mixture_otm_prices(BIMODAL, k)
    call = np.where(k < 0, otm + 1 - strike, otm)
    dk = np.diff(strike)
    slope = np.diff(call) / dk
    assert np.all(slope < 0) and np.all(slope >= -1 - 1e-9)
    second = np.diff(slope) / ((strike[2:] - strike[:-2]) / 2)
    assert np.all(second > -1e-6)
    q_s = mixture_density(BIMODAL, k[1:-1]) / strike[1:-1]
    np.testing.assert_allclose(second, q_s, atol=1e-3 * q_s.max())


def test_one_lognormal_has_a_flat_smile() -> None:
    sd = 0.15 * np.sqrt(_t(24))
    one = mixture_from_split(0.4, sd, sd, 0.0, _t(24))
    k = np.linspace(-6 * sd, 6 * sd, 41)
    np.testing.assert_allclose(mixture_implied_w(one, k), sd**2, rtol=1e-10)


def test_implied_w_inverts_black() -> None:
    k = np.linspace(-0.05, 0.05, 21)
    w = mixture_implied_w(BIMODAL, k)
    np.testing.assert_allclose(
        black_otm_from_w(k, w), mixture_otm_prices(BIMODAL, k), rtol=1e-10
    )


def test_bimodal_smile_has_a_concave_hump() -> None:
    # the shape seen on FOMC_2022-09-21: w''(0) < 0, which SVI cannot do
    h = 1e-3
    w = mixture_implied_w(BIMODAL, np.array([-h, 0.0, h]))
    assert w[0] - 2 * w[1] + w[2] < 0


# ---------------------------------------------------------------------------
# Density, cdf, sf, ppf
# ---------------------------------------------------------------------------


def test_three_components_mass_and_mean() -> None:
    grid = make_mixture_k_grid(SKEW_HUMP, n_points=20001)
    q = mixture_density(SKEW_HUMP, grid)
    assert np.trapezoid(q, grid) == pytest.approx(1.0, abs=2e-5)
    assert np.trapezoid(np.exp(grid) * q, grid) == pytest.approx(1.0, abs=2e-5)
    p = np.array([1e-6, 0.01, 0.5, 0.99])
    np.testing.assert_allclose(
        mixture_cdf(SKEW_HUMP, mixture_ppf(SKEW_HUMP, p)), p, rtol=1e-8
    )


@pytest.fixture(scope="module")
def grid() -> FloatArray:
    return make_mixture_k_grid(BIMODAL, n_points=20001)


def test_mass_is_one_and_mean_is_the_forward(grid: FloatArray) -> None:
    q = mixture_density(BIMODAL, grid)
    assert np.all(q >= 0)
    # the grid leaves at most 1e-5 of mass beyond each end
    assert np.trapezoid(q, grid) == pytest.approx(1.0, abs=2e-5)
    assert np.trapezoid(np.exp(grid) * q, grid) == pytest.approx(1.0, abs=2e-5)


def test_grid_tails(grid: FloatArray) -> None:
    assert float(mixture_cdf(BIMODAL, grid[0])) <= 1e-5
    assert float(mixture_sf(BIMODAL, grid[-1])) <= 1e-5


def test_grid_covers_the_quoted_range() -> None:
    k_grid = make_mixture_k_grid(BIMODAL, k_min_quoted=-0.5, k_max_quoted=0.4)
    assert k_grid[0] < -0.5 and k_grid[-1] > 0.4


def test_cdf_is_the_integral_of_the_density(grid: FloatArray) -> None:
    q = mixture_density(BIMODAL, grid)
    cum = np.concatenate([[0.0], np.cumsum((q[1:] + q[:-1]) / 2 * np.diff(grid))])
    cdf = mixture_cdf(BIMODAL, grid)
    np.testing.assert_allclose(cum + cdf[0], cdf, atol=1e-6)
    np.testing.assert_allclose(cdf + mixture_sf(BIMODAL, grid), 1.0, atol=1e-14)


def test_ppf_inverts_cdf_and_sf() -> None:
    p = np.array([[1e-12, 1e-4, 0.1], [0.5, 0.9, 1 - 1e-9]])
    k = mixture_ppf(BIMODAL, p)
    assert k.shape == (2, 3)
    assert np.all(np.diff(k.ravel()) > 0)
    lower = p <= 0.5
    np.testing.assert_allclose(mixture_cdf(BIMODAL, k[lower]), p[lower], rtol=1e-8)
    np.testing.assert_allclose(mixture_sf(BIMODAL, k[~lower]), 1 - p[~lower], rtol=1e-6)


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1])
def test_ppf_rejects_p_outside_zero_one(p: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        mixture_ppf(BIMODAL, p)


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------

CASES = {
    # FOMC-like, one day: symmetric jump, ATM vol ~29%
    "1d_symmetric": (mixture_from_split(0.5, 0.0063, 0.0063, 0.024, _t(24)), 5, 0.06),
    # one day, asymmetric: crash scenario with prob 0.3
    "1d_asymmetric": (mixture_from_split(0.3, 0.0079, 0.0052, 0.028, _t(24)), 5, 0.06),
    # two hours to expiry, ATM vol ~50%
    "2h": (mixture_from_split(0.5, 0.0015, 0.0015, 0.012, _t(2)), 5, 0.03),
    # high vol, ATM ~150%
    "1d_high_vol": (mixture_from_split(0.4, 0.042, 0.063, 0.10, _t(24)), 5, 0.3),
    # jump + steep put skew (vols 23% to 72%), three components
    "1d_skew_hump": (SKEW_HUMP, 5, 0.1),
    # same at two hours: hump +/- 0.45%, tail component at 90% vol
    "2h_skew_hump": (
        mixture_from_forwards(
            [0.04, 0.48, 0.48],
            [-0.01, -0.004, 0.005],
            [0.9 * np.sqrt(_t(2)), 0.1 * np.sqrt(_t(2)), 0.1 * np.sqrt(_t(2))],
            _t(2),
        ),
        5,
        0.05,
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_fit_recovers_a_known_mixture(case: str) -> None:
    true, step, width = CASES[case]
    k, w, weight, iv = _quotes(true, step, width)
    fit = fit_mixture(k, w, weight, true.T, n_components=true.n)
    _assert_params_close(fit, true)
    assert fit.T == true.T
    assert _rmse_iv(fit, k, iv) < 1e-4  # 0.01 vol points


@pytest.mark.parametrize("case", ["1d_symmetric", "1d_asymmetric"])
def test_three_components_fit_two(case: str) -> None:
    # with a component too many the fit is still exact (one is redundant)
    true, step, width = CASES[case]
    k, w, weight, iv = _quotes(true, step, width)
    assert _rmse_iv(fit_mixture(k, w, weight, true.T), k, iv) < 1e-4


def test_two_components_miss_the_skew() -> None:
    # the shape of the real 2022-2025 smiles: hump + steep put skew
    k, w, weight, iv = _quotes(SKEW_HUMP, 5, 0.1)
    two = fit_mixture(k, w, weight, SKEW_HUMP.T, n_components=2)
    three = fit_mixture(k, w, weight, SKEW_HUMP.T, n_components=3)
    assert _rmse_iv(two, k, iv) > 0.01
    assert _rmse_iv(three, k, iv) < 1e-4


def test_mixture_fits_the_hump_that_svi_misses() -> None:
    true, step, width = CASES["1d_skew_hump"]
    k, w, weight, iv = _quotes(true, step, width)
    svi = fit_svi(k, w, weight, true.T)
    svi_rmse = float(np.sqrt(np.mean((np.sqrt(svi_w(svi, k) / true.T) - iv) ** 2)))
    assert svi_rmse > 0.01  # fails is_ok
    assert _rmse_iv(fit_mixture(k, w, weight, true.T), k, iv) < 1e-4


def test_vega_turns_price_errors_into_vol_errors() -> None:
    k = np.linspace(-0.05, 0.03, 9)
    w = np.full(9, 0.3**2 * _t(24))
    h = 1e-7
    up = black_otm_from_w(k, (np.sqrt(w) + h) ** 2)
    down = black_otm_from_w(k, (np.sqrt(w) - h) ** 2)
    np.testing.assert_allclose(
        (up - down) / (2 * h), black_vega_from_w(k, w), rtol=1e-6
    )


@pytest.mark.parametrize("n", [2, 3])
@pytest.mark.parametrize("vol", [0.15, 0.6])
def test_unimodal_density_is_recovered(vol: float, n: int) -> None:
    # one lognormal: the components collapse, the weights are not identified,
    # but the density must be the normal one
    sd = vol * np.sqrt(_t(24))
    true = mixture_from_split(0.5, sd, sd, 0.0, _t(24))
    k, w, weight, iv = _quotes(true, 5, 0.05 + 0.1 * vol)
    fit = fit_mixture(k, w, weight, true.T, n_components=n)
    assert _rmse_iv(fit, k, iv) < 1e-5
    x = np.linspace(-6 * sd, 6 * sd, 101)
    expected = norm.pdf(x, loc=-(sd**2) / 2, scale=sd)
    np.testing.assert_allclose(
        mixture_density(fit, x), expected, atol=1e-3 * expected.max()
    )


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noisy_quotes_quantiles(seed: int) -> None:
    true, step, width = CASES["1d_skew_hump"]
    k, w, weight, _ = _quotes(true, step, width, noise=0.02, seed=seed)
    fit = fit_mixture(k, w, weight, true.T)
    p = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95])
    atm_sd = float(np.sqrt(mixture_implied_w(true, [0.0])[0]))
    np.testing.assert_allclose(
        mixture_ppf(fit, p), mixture_ppf(true, p), atol=0.05 * atm_sd
    )


def test_fit_is_deterministic() -> None:
    true, step, width = CASES["1d_skew_hump"]
    k, w, weight, _ = _quotes(true, step, width, noise=0.02, seed=1)
    assert fit_mixture(k, w, weight, true.T) == fit_mixture(k, w, weight, true.T)


@pytest.mark.parametrize("n", [2, 3])
def test_weights_stay_above_min_weight(n: int) -> None:
    true = mixture_from_split(0.02, 0.003, 0.006, 0.03, _t(24))
    k, w, weight, _ = _quotes(true, 5, 0.08)
    fit = fit_mixture(k, w, weight, true.T, n_components=n, min_weight=0.05)
    assert min(fit.weights) >= 0.05 - 1e-12


def test_sigma_min_is_respected() -> None:
    true, step, width = CASES["1d_symmetric"]
    k, w, weight, _ = _quotes(true, step, width)
    fit = fit_mixture(k, w, weight, true.T, sigma_min=0.004)
    assert min(fit.sds) >= 0.004 * (1 - 1e-9)


def test_bad_inputs_raise() -> None:
    k = np.linspace(-0.02, 0.02, 7)
    w = np.full(7, 1e-4)
    with pytest.raises(ValueError, match="7 free parameters"):
        fit_mixture(k, w, np.ones(7), _t(24))
    k = np.linspace(-0.02, 0.02, 9)
    w = np.full(9, 1e-4)
    with pytest.raises(ValueError, match="positive"):
        fit_mixture(k, w, np.ones(9), 0.0)
    with pytest.raises(ValueError, match="w must be > 0"):
        fit_mixture(k, -w, np.ones(9), _t(24))
    with pytest.raises(ValueError, match="n_components"):
        fit_mixture(k, w, np.ones(9), _t(24), n_components=4)
    with pytest.raises(ValueError, match="min_weight"):
        fit_mixture(k, w, np.ones(9), _t(24), min_weight=0.4)


def test_fit_error_is_a_runtime_error() -> None:
    assert issubclass(MixtureFitError, RuntimeError)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _chain(params: MixtureParams) -> tuple[pd.DataFrame, datetime]:
    expiry = AS_OF + timedelta(hours=params.T * YEAR_H)
    strikes = np.arange(4700.0, 5300.0 + 1.0, 5.0)
    chain, _ = make_synthetic_chain(_model(params), strikes, AS_OF, expiry, R, 0.0)
    return chain, expiry


@pytest.mark.parametrize("true", [SKEW_HUMP, BIMODAL], ids=["3", "2"])
def test_pipeline_with_the_mixture(true: MixtureParams) -> None:
    chain, expiry = _chain(true)
    res = run_pipeline(chain, AS_OF, expiry, R, model="mixture", n_components=true.n)
    assert res.model == "mixture"
    assert res.svi_params is None
    assert res.mixture_params is not None
    _assert_params_close(res.mixture_params, true)
    assert res.F == pytest.approx(S0 * np.exp(R * res.T), rel=1e-9)
    assert res.svi_rmse_iv < 1e-4
    assert np.isnan(res.g_min)
    assert res.mass_in_grid == pytest.approx(1.0, abs=1e-4)
    assert res.k_grid[0] <= res.k_min_quoted and res.k_grid[-1] >= res.k_max_quoted
    assert res.is_ok()
    assert res.ppf is not None
    p = np.array([0.01, 0.5, 0.99])
    np.testing.assert_allclose(res.cdf(res.ppf(p)), p, rtol=1e-8)
    np.testing.assert_allclose(res.sf(res.ppf(p)), 1 - p, rtol=1e-8)


def test_pipeline_default_is_still_svi() -> None:
    chain, expiry = _chain(BIMODAL)
    res = run_pipeline(chain, AS_OF, expiry, R)
    assert res.model == "svi"
    assert res.svi_params is not None and res.mixture_params is None
    # the hump: SVI misses it by more than 1 vol point
    assert res.svi_rmse_iv > 0.01
    assert not res.is_ok()


def test_pipeline_rejects_an_unknown_model() -> None:
    chain, expiry = _chain(BIMODAL)
    with pytest.raises(ValueError, match="unknown model"):
        run_pipeline(chain, AS_OF, expiry, R, model="sabr")
