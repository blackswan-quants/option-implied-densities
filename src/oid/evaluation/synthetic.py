"""Synthetic chains priced under a known model (validation)."""

from __future__ import annotations

from ctypes import Array
from datetime import datetime
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
import pandas as pd

from oid.data.chain import time_to_expiry
from oid.evaluation.models import MODELS
from oid.types import DistFn, FloatArray


def make_synthetic_chain(
    model: dict[str, Any],
    strikes: FloatArray,
    as_of: datetime,
    expiry: datetime,
    r: float,
    noise: float,
    seed: int = 0,
) -> tuple[pd.DataFrame, DistFn]:
    """Price a chain under a known model and add quote noise.

    Parameters
    ----------
    model : dict
        Model and its parameters, e.g.
        {"name": "bs", "S0": 5000.0, "sigma": 0.15, "div_yield": 0.0}.
    strikes : FloatArray
        Strikes, index points.
    as_of : datetime
        Snapshot time, timezone-aware.
    expiry : datetime
        Expiry time, timezone-aware.
    r : float
        Annual continuously compounded rate.
    noise : float
        Standard deviation of the noise added to the mid prices, index points.
    seed : int
        Seed of the random generator.

    Returns
    -------
    tuple
        (chain, true_density), where true_density(k) is the exact q(k).
    """
    # Model choice
    name = model["name"]
    if name not in MODELS:
        raise ValueError(f"Unknown model {name}")

    prices_fn, density_fn = MODELS[name]
    params = {k: v for k, v in model.items() if k not in {"name", "S0", "div_yield"}}

    # Forward price computation
    T = time_to_expiry(as_of, expiry)

    q = model.get("div_yield", 0.0)

    F = model["S0"] * np.exp((r - q) * T)

    # Calls & puts price computation
    calls, puts = prices_fn(F, strikes, T, r, **params)

    # Add noise to the mid prices
    rng = np.random.default_rng(seed)
    call_mid = calls + rng.normal(0, noise, size=calls.shape)
    put_mid = puts + rng.normal(0, noise, size=puts.shape)
    if np.any(call_mid < 0) or np.any(put_mid < 0):
        call_mid = np.maximum(call_mid, 0)
        put_mid = np.maximum(put_mid, 0)

    # Compute bid/ask quotes
    call_half = np.maximum(0.05, 0.02 * call_mid) / 2
    call_bid = np.maximum(call_mid - call_half, 0.0)
    call_ask = np.maximum(call_mid + call_half, 0.0)
    put_half = np.maximum(0.05, 0.02 * put_mid) / 2
    put_bid = np.maximum(put_mid - put_half, 0.0)
    put_ask = np.maximum(put_mid + put_half, 0.0)

    # Build the chain
    chain = pd.DataFrame(
        {
            "option_type": ["call"] * len(strikes) + ["put"] * len(strikes),
            "strike": np.concatenate([strikes, strikes]),
            "bid": np.concatenate([call_bid, put_bid]),
            "ask": np.concatenate([call_ask, put_ask]),
            "mid": np.concatenate([call_mid, put_mid]),
        }
    )

    # True density computation
    def true_density(k: ArrayLike) -> FloatArray:
        return density_fn(np.asarray(k, dtype=float), F, T, r, **params)

    return chain, true_density
