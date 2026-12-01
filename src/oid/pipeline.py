"""Full pipeline: chain -> clean -> F -> IVs -> SVI -> density."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from oid.types import DensityResult


def run_pipeline(
    chain: pd.DataFrame,
    as_of: datetime,
    expiry: datetime,
    r: float,
    max_rel_spread: float = 0.5,
    min_bid: float = 0.0,
    weighting: str = "inv_spread",
    n_sd: float = 10.0,
    n_points: int = 2001,
) -> DensityResult:
    """Run the full pipeline on one chain.

    Chain -> clean -> F -> IVs -> SVI -> density, cdf, sf, flags. The optional
    arguments are passed to clean_chain, implied_vols and make_k_grid; their
    defaults are proposals, to be tuned on the synthetic tests.

    Parameters
    ----------
    chain : pd.DataFrame
        Raw chain with columns CHAIN_COLUMNS.
    as_of : datetime
        Snapshot time, timezone-aware.
    expiry : datetime
        Expiry time, timezone-aware.
    r : float
        Annual continuously compounded rate.
    max_rel_spread : float
        See clean_chain.
    min_bid : float
        See clean_chain.
    weighting : str
        See implied_vols.
    n_sd : float
        See make_k_grid.
    n_points : int
        See make_k_grid.

    Returns
    -------
    DensityResult
        Density, cdf, sf, market quotes and quality flags.
    """
    raise NotImplementedError
