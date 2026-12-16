"""Pipeline interface for P4, option-implied densities around news (Part C).

Thin re-export of the pipeline. Each function lives in its own module
(see the imports below); signatures only, no implementation yet.

Conventions (used by every module):

- k = ln(K / F): log-forward-moneyness. Densities, CDFs and the realised move
  X = ln(S_T / F) all live on this axis.
- Timestamps are timezone-aware (naive datetimes are rejected).
  SPXW are PM-settled: expiry = 16:00 America/New_York on the expiry date.
- T is in years, calendar time:
  T = (expiry - as_of).total_seconds() / (365 * 24 * 3600).
- r is the annual continuously compounded risk-free rate, D = exp(-r * T).
- F is the forward implied by put-call parity: C - P = D * (F - K).
- w(k) = sigma_impl(k)**2 * T is the total implied variance.
- Prices are in index points.
- The pipeline knows nothing about events: it takes a chain, as_of, expiry
  and r. The link with the event calendar is done downstream (part B).

Chain format (pandas DataFrame, one row per option):

- strike: float, strike K in index points
- option_type: str, "C" or "P"
- bid, ask: float, quotes in index points
- mid: float, (bid + ask) / 2
"""

from oid.data.chain import clean_chain, time_to_expiry
from oid.density.distribution import density, make_k_grid, svi_cdf, svi_sf
from oid.density.mixture import (
    fit_mixture,
    make_mixture_k_grid,
    mixture_cdf,
    mixture_density,
    mixture_implied_w,
    mixture_otm_prices,
    mixture_ppf,
    mixture_sf,
)
from oid.density.svi import fit_svi, svi_g, svi_w, svi_w_derivatives
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pipeline import run_pipeline
from oid.pricing.forward import atm_quotes, implied_forward
from oid.pricing.iv import implied_vols
from oid.types import (
    CHAIN_COLUMNS,
    DensityResult,
    DistFn,
    FloatArray,
    MixtureParams,
    SVIParams,
)

__all__ = [
    "CHAIN_COLUMNS",
    "DensityResult",
    "DistFn",
    "FloatArray",
    "MixtureParams",
    "SVIParams",
    "atm_quotes",
    "clean_chain",
    "density",
    "fit_mixture",
    "fit_svi",
    "implied_forward",
    "implied_vols",
    "make_k_grid",
    "make_mixture_k_grid",
    "make_synthetic_chain",
    "mixture_cdf",
    "mixture_density",
    "mixture_implied_w",
    "mixture_otm_prices",
    "mixture_ppf",
    "mixture_sf",
    "run_pipeline",
    "svi_cdf",
    "svi_g",
    "svi_sf",
    "svi_w",
    "svi_w_derivatives",
    "time_to_expiry",
]
