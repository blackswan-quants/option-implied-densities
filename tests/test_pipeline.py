"""Tests of run_pipeline on synthetic chains with a known density.

Chains come from make_synthetic_chain: a Black-Scholes chain (SVI contains
it exactly, with b = 0) and a mixture of two lognormals (SVI can only
approximate it). Snapshot one day before a 16:00 New York expiry.
"""

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from oid.evaluation.synthetic import make_synthetic_chain
from oid.pipeline import run_pipeline
from oid.types import DensityResult, DistFn, FloatArray

AS_OF = datetime(2024, 7, 31, 19, 55, tzinfo=UTC)  # 15:55 New York
EXPIRY = AS_OF + timedelta(hours=24, minutes=5)  # 16:00 New York, next day
R = 0.05
S0 = 5000.0
VOL = 0.15
STRIKES = np.arange(4800.0, 5200.0 + 1.0, 5.0)
BS = {"name": "bs", "S0": S0, "sigma": VOL}
MIXTURE = {"name": "mixture", "S0": S0, "weights": [0.7, 0.3], "sigmas": [0.12, 0.25]}


def _run(model: dict[str, object], noise: float = 0.0, seed: int = 0) -> DensityResult:
    chain, _ = make_synthetic_chain(model, STRIKES, AS_OF, EXPIRY, R, noise, seed)
    return run_pipeline(chain, AS_OF, EXPIRY, R)


def _bs_moments(t: float) -> tuple[float, float]:
    """Mean and standard deviation of x = ln(S_T / F) under Black-Scholes."""
    w = VOL**2 * t
    return -w / 2, float(np.sqrt(w))


def _ppf(res: DensityResult) -> DistFn:
    """Return res.ppf; the assert is only for mypy (run_pipeline always sets it)."""
    assert res.ppf is not None
    return res.ppf


@pytest.fixture(scope="module")
def bs() -> DensityResult:
    return _run(BS)


# ---------------------------------------------------------------------------
# Black-Scholes without noise: everything is known exactly
# ---------------------------------------------------------------------------


def test_bs_snapshot_fields(bs: DensityResult) -> None:
    t = (EXPIRY - AS_OF).total_seconds() / (365 * 24 * 3600)
    assert bs.T == pytest.approx(t)
    assert bs.D == pytest.approx(np.exp(-R * t))
    assert bs.F == pytest.approx(S0 * np.exp(R * t), rel=1e-9)
    assert list(bs.atm_quotes["strike"]) == [5000.0, 5005.0]


def test_bs_fit_quality(bs: DensityResult) -> None:
    assert bs.n_quotes >= 5
    assert bs.k_min_quoted < 0.0 < bs.k_max_quoted
    assert bs.svi_rmse_iv < 1e-6
    assert bs.g_min == pytest.approx(1.0, abs=1e-6)  # flat smile: g = 1
    assert bs.mass_in_grid == pytest.approx(1.0, abs=1e-6)
    assert bs.is_ok()


def test_bs_density_cdf_sf_match_the_normal(bs: DensityResult) -> None:
    # the fit recovers Black-Scholes exactly; cdf and sf are wired to its params
    mu, sd = _bs_moments(bs.T)
    true_q = norm.pdf(bs.k_grid, loc=mu, scale=sd)
    assert np.max(np.abs(bs.q - true_q)) < 1e-6 * true_q.max()
    k = np.linspace(-5 * sd, 5 * sd, 11)
    np.testing.assert_allclose(bs.cdf(k), norm.cdf(k, loc=mu, scale=sd), atol=1e-9)
    np.testing.assert_allclose(bs.sf(k), norm.sf(k, loc=mu, scale=sd), atol=1e-9)


def test_bs_ppf_matches_normal_quantiles(bs: DensityResult) -> None:
    # 2x2 input: also checks that the output keeps the shape of the input
    mu, sd = _bs_moments(bs.T)
    p = np.array([[0.01, 0.1], [0.9, 0.99]])
    k = _ppf(bs)(p)
    assert k.shape == (2, 2)
    np.testing.assert_allclose(k, norm.ppf(p, loc=mu, scale=sd), atol=1e-9)


def test_ppf_widens_the_bracket_beyond_the_quoted_range(bs: DensityResult) -> None:
    # the quotes end at about -5 sd, the quantile of 1e-30 is at about -11 sd
    k = _ppf(bs)(1e-30)
    assert k < bs.k_min_quoted
    assert bs.cdf(k) == pytest.approx(1e-30, rel=1e-6)


def test_ppf_raises_where_the_cdf_underflows(bs: DensityResult) -> None:
    # the cdf is NaN (exactly 0) before the bracket can reach this quantile
    with pytest.raises(ValueError, match="could not bracket"):
        _ppf(bs)(1e-320)


def test_k_grid_covers_the_quoted_range(bs: DensityResult) -> None:
    assert bs.k_grid[0] <= bs.k_min_quoted
    assert bs.k_grid[-1] >= bs.k_max_quoted


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_ppf_rejects_p_outside_zero_one(bs: DensityResult, p: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        _ppf(bs)(p)


# ---------------------------------------------------------------------------
# Quotes that the fit cannot use
# ---------------------------------------------------------------------------


def test_unusable_quotes_are_dropped(bs: DensityResult) -> None:
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, 0.0)
    put_4975 = (chain["option_type"] == "P") & (chain["strike"] == 4975.0)
    call_5050 = (chain["option_type"] == "C") & (chain["strike"] == 5050.0)
    # OTM put priced above any Black-76 price with vol <= 5: iv is NaN
    chain.loc[put_4975, ["bid", "ask", "mid"]] = [999.5, 1000.5, 1000.0]
    # locked book (ask == bid): weight is NaN
    mid = float(chain.loc[call_5050, "mid"].iloc[0])
    chain.loc[call_5050, ["bid", "ask"]] = [mid, mid]

    res = run_pipeline(chain, AS_OF, EXPIRY, R)
    assert res.n_quotes == bs.n_quotes - 2
    assert res.svi_rmse_iv < 1e-6
    assert res.is_ok()


def test_too_few_quotes_raise() -> None:
    chain, _ = make_synthetic_chain(
        BS, np.array([4995.0, 5000.0, 5005.0]), AS_OF, EXPIRY, R, 0.0
    )
    with pytest.raises(ValueError, match="5 parameters"):
        run_pipeline(chain, AS_OF, EXPIRY, R)


# ---------------------------------------------------------------------------
# Noisy quotes and a density that SVI can only approximate
# ---------------------------------------------------------------------------


def _true_quantiles(model: dict[str, object], p: FloatArray) -> FloatArray:
    """Quantiles of the true density, from its cdf integrated on a fine grid."""
    _, true_q = make_synthetic_chain(model, STRIKES, AS_OF, EXPIRY, R, 0.0)
    k = np.linspace(-0.2, 0.2, 400_001)
    d = true_q(k)
    cdf = np.concatenate([[0.0], np.cumsum((d[1:] + d[:-1]) / 2 * np.diff(k))])
    return np.asarray(np.interp(p, cdf, k), dtype=np.float64)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_noisy_bs_quantiles(seed: int) -> None:
    # Noise of 0.02 index points on the mids. The density can show a local
    # spike (fits with a very small SVI sigma), so the test is on quantiles,
    # which come from the closed-form cdf.
    res = _run(BS, noise=0.02, seed=seed)
    mu, sd = _bs_moments(res.T)
    p = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(
        _ppf(res)(p), norm.ppf(p, loc=mu, scale=sd), atol=0.05 * sd
    )


def test_mixture_quantiles_and_iqr() -> None:
    res = _run(MIXTURE)
    assert res.is_ok()
    _, sd = _bs_moments(res.T)
    p = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    true_k = _true_quantiles(MIXTURE, p)
    ppf = _ppf(res)
    np.testing.assert_allclose(ppf(p), true_k, atol=0.1 * sd)
    iqr = ppf(0.9) - ppf(0.1)
    assert iqr == pytest.approx(true_k[-1] - true_k[0], rel=0.05)


def test_chain_is_not_modified() -> None:
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, 0.0)
    before = chain.copy()
    run_pipeline(chain, AS_OF, EXPIRY, R)
    pd.testing.assert_frame_equal(chain, before)
