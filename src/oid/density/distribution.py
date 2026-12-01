"""Density, CDF and survival function of x = ln(S_T / F) implied by SVI."""

from __future__ import annotations

import numpy.typing as npt

from oid.types import FloatArray, SVIParams


def make_k_grid(
    params: SVIParams, n_sd: float = 10.0, n_points: int = 2001
) -> FloatArray:
    """Build a uniform k grid of +/- n_sd ATM standard deviations.

    The ATM standard deviation is sqrt(w(0)).

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    n_sd : float
        Half-width of the grid in ATM standard deviations.
    n_points : int
        Number of grid points.

    Returns
    -------
    FloatArray
        Increasing grid of k.
    """
    raise NotImplementedError


def density(params: SVIParams, k_grid: FloatArray) -> FloatArray:
    """Compute the density q(k) of x = ln(S_T / F).

    q(k) = g(k) / sqrt(2 pi w(k)) * exp(-d2(k)**2 / 2), with
    d2(k) = -k / sqrt(w(k)) - sqrt(w(k)) / 2.

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k_grid : FloatArray
        Grid of k.

    Returns
    -------
    FloatArray
        q(k) on k_grid.
    """
    raise NotImplementedError


def svi_sf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Compute the analytic survival function Q(x > k).

    sf(k) = N(d2) - phi(d2) w'(k) / (2 sqrt(w(k))). Valid at any k, not only
    on the grid.

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    FloatArray
        Q(x > k).
    """
    raise NotImplementedError


def svi_cdf(params: SVIParams, k: npt.ArrayLike) -> FloatArray:
    """Compute the analytic CDF Q(x <= k).

    cdf(k) = N(-d2) + phi(d2) w'(k) / (2 sqrt(w(k))).

    Parameters
    ----------
    params : SVIParams
        SVI parameters.
    k : array_like
        Log-forward-moneyness.

    Returns
    -------
    FloatArray
        Q(x <= k).
    """
    raise NotImplementedError
