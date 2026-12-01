"""Synthetic chains priced under a known model (validation)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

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
    raise NotImplementedError
