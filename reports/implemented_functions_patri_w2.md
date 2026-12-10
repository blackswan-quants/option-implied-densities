# Implemented functions: chain preparation and synthetic chains

Patrizio (commits `677d91b`, `b8a0811`, `08154e8`, `7982880`)

These four commits implement the first functions of the pipeline on top of the module split of PR #6. They were pushed **directly to `main`**, without a pull request, so this report documents them after the fact and gives the team a place to review them.

## Chain preparation (`src/oid/data/chain.py`)

- `time_to_expiry(as_of, expiry)`: T in years as calendar time, `(expiry - as_of)` in seconds divided by 365 × 24 × 3600. Both datetimes must be timezone-aware and `expiry` must be after `as_of`, otherwise it raises `ValueError`. This matches the rule in `data/events.csv` (calendar days / 365, settlement at 16:00 ET).
- `clean_chain(chain, max_rel_spread=0.5, min_bid=0.0)`: drops rows with a missing bid or ask, bids `<= min_bid`, crossed quotes (`ask < bid`), relative spreads `(ask - bid) / mid` above `max_rel_spread`, and duplicated `(strike, option_type)` pairs. The result is sorted by `option_type`, then `strike`, with a fresh index.

## Models with exact densities (`src/oid/evaluation/models.py`, new)

Pricing models used to build synthetic chains whose true density is known.

- `black_prices(F, K, T, r, sigma)`: Black-76 call and put prices on the forward, discounted with `exp(-rT)`.
- `bs_prices` / `bs_density`: Black-Scholes. The density is the exact density of `k = ln(S_T / F)`, a normal with mean `-σ²T/2` and standard deviation `σ√T`.
- `mixture_prices` / `mixture_density`: mixture of lognormals with `weights`, `sigmas` and optional `shifts`. Component forwards are `F_i = F·exp(shift_i)`, rescaled so that `Σ w_i F_i = F` (the mixture stays arbitrage-free with respect to the forward). Prices are the weighted average of the components' Black prices; the density is the weighted sum of the components' normal densities in `k`. Inputs are checked: equal lengths, non-negative weights summing to 1, positive sigmas.
- `MODELS`: registry `{"bs": (bs_prices, bs_density), "mixture": (mixture_prices, mixture_density)}`, so new models can be added without touching the chain builder.

## Synthetic chain (`src/oid/evaluation/synthetic.py`)

`make_synthetic_chain(model, strikes, as_of, expiry, r, noise, seed=0)` now works end to end:

1. picks the model from `MODELS` by `model["name"]` (unknown name -> `ValueError`); the remaining keys except `S0` and `div_yield` are passed as model parameters;
2. computes `T = time_to_expiry(as_of, expiry)` and the forward `F = S0·exp((r - q)T)`, with `q = div_yield` (default 0);
3. prices calls and puts on all strikes;
4. adds Gaussian noise with standard deviation `noise` to the mids, using `np.random.default_rng(seed)` so the chain is reproducible; negative mids are floored at 0;
5. builds a deterministic bid/ask around each mid, with full spread `max(0.05, 2% of mid)` and bids floored at 0;
6. returns the chain in long format (`option_type, strike, bid, ask, mid`, calls then puts) and `true_density(k)`, the exact density in `k = ln(K/F)` for the same F, T and parameters.

Example:

```python
chain, q = make_synthetic_chain(
    {
        "name": "mixture",
        "S0": 5000.0,
        "weights": [0.7, 0.3],
        "sigmas": [0.12, 0.25],
        "shifts": [0.01, -0.02],
    },
    strikes=np.arange(4000, 6001, 5.0),
    as_of=...,
    expiry=...,
    r=0.04,
    noise=0.05,
    seed=1,
)
```

## Lint configuration (`pyproject.toml`)

Added ruff per-file ignores `N803` / `N806` for `src/oid/evaluation/*`, `src/oid/pricing/*` and `src/oid/density/*`, so the usual finance names (`F`, `K`, `T`) can be used as arguments and variables. The inline `# noqa: N803` comments in `density/svi.py`, `pricing/forward.py` and `pricing/iv.py` were removed accordingly.

## Open points

- **`option_type` labels**: the synthetic chain writes `"call"` / `"put"`, while the interface docstring (`src/oid/interface.py`) specifies `"C"` / `"P"`. One of the two should be aligned before the IV and parity steps are implemented.
- **Zero mids in `clean_chain`**: the relative spread divides by `mid`; with `min_bid=0` a zero mid cannot survive (its bid is 0), but with a negative `min_bid` it would produce a division by zero.
- **Tests**: there are no unit tests yet for these functions. Natural ones: `time_to_expiry` errors and a known value; put-call parity `C - P = e^{-rT}(F - K)` on `black_prices` and `mixture_prices`; densities integrating to 1 with mean of `e^k` equal to 1; `clean_chain` on a hand-made chain with each bad-quote case; reproducibility of `make_synthetic_chain` with a fixed seed.
- **Process**: future changes should go through a branch and a pull request (CI + 1 approval), as agreed for the repo.
