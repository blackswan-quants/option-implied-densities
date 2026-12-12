# Week 3 – final report (Francesco, pipeline)

*Week of 3 – 10 Dec 2026. Project 4: Option Implied Densities.*

## Summary

- Implemented the two pieces assigned in the third call: **`DensityResult.is_ok`** and **`run_pipeline`**, with their tests.
- 10 new tests for `is_ok` and 14 for `run_pipeline`, including the "known density" tests on synthetic Black–Scholes and mixture chains.
- Branch `feat/pipeline-week3`, built on `main`. `run_pipeline` uses Kamil's `make_k_grid`, `density`, `svi_cdf` and `svi_sf`, which are not on `main` yet, so **this PR must be merged after Kamil's `feat/svi-density`**.
- On a temporary merge of the two branches, the full suite (138 tests) passes, and `ruff`, `ruff format` and `mypy --strict` are clean.
- Found an issue in the SVI fit on noisy synthetic chains: $\sigma$ ends on its lower bound and the density gets a needle. Details and a proposed fix in the open points.

---

## What was assigned (third call)

| Task | File | What the call asked |
|---|---|---|
| `is_ok` | `src/oid/types.py` | checks on the density (non-negative, integrates to about 1, test on a known density) using `density/checks.py` |
| `run_pipeline` | `src/oid/pipeline.py` | forward → IV → SVI fit → density, with `r` as an input |

Both are delivered.

---

## Functions

**`DensityResult.is_ok(max_rmse_iv=0.01, min_mass=0.999, g_tol=1e-8) -> bool`**: quality checks on one snapshot. It never raises. It returns `True` only if all three checks pass, in this order:

1. **Fit quality:** `svi_rmse_iv` is finite and $\le$ `max_rmse_iv`.
2. **Butterfly arbitrage:** `g_min` $\ge -$`g_tol`. A NaN `g_min` fails.
3. **Density on the grid**, with Patrizio's `check_density` on a copy of `q` with negative values set to zero: finite values, mass within `1 - min_mass` of one (both sides).

- On the grid, $q(k) = g(k)\,\frac{e^{-d_2^2/2}}{\sqrt{2\pi w}}$ and the factor after $g$ is always positive, so $q < 0$ exactly where $g < 0$. The sign is checked on $g$, which is dimensionless, so the same tolerance works for every expiry.
- Check 2 comes first, so setting negatives to zero in check 3 only removes the tiny arbitrage already accepted by `g_tol`, never a real one.
- The stored `q` is not changed. `check_density` is unchanged, and the signature of `is_ok` is unchanged.
- The `g_tol` docstring now says what it really is: the maximum accepted butterfly arbitrage, not a round-off tolerance. A $g_{min}$ of $-10^{-9}$ is an estimation error of the fit, not round-off.
- Why accept a tiny arbitrage instead of rejecting the event: with $g_{min} \ge -10^{-8}$, the negative mass is below about $4\cdot10^{-8}$. That moves the PIT and the tail masses by at most that amount, about $10^6$ times below the resolution of the tests ($1/\sqrt{n} \approx 0.08$). Rejecting these events would instead lose data and bias the sample towards calm days: fits end near $g = 0$ when the smile is steep.

**`run_pipeline(chain, as_of, expiry, r, max_rel_spread=0.5, min_bid=0.0, weighting="inv_spread", n_sd=10.0, n_points=2001) -> DensityResult`**: the full pipeline on one chain. The signature is the one in `interface.py`.

1. `clean_chain`, `time_to_expiry`, $D = e^{-rT}$, `implied_forward`, `atm_quotes`.
2. `implied_vols`, then keep only the rows with finite `w` and finite `weight`:
   - `iv` (and `w`) is NaN when the mid is outside the no-arbitrage bounds;
   - `weight` is NaN when the book is locked (`ask == bid`).

   `n_quotes`, `k_min_quoted` and `k_max_quoted` refer to these rows.
3. `fit_svi` on these rows.
4. `svi_rmse_iv`: **unweighted** RMSE between the SVI vol $\sqrt{w_{SVI}(k_i)/T}$ and the market vol, on the quotes of the fit.
5. `make_k_grid`, `density`, `g_min` (minimum of `svi_g` on the grid), `mass_in_grid` (trapezoidal rule).
6. `cdf` and `sf`: Kamil's closed forms, with the SVI parameters bound in.
7. `ppf`: inverts `svi_cdf` with `brentq`.
   - The bracket starts at the grid ends and is widened if the quantile falls outside.
   - `brentq` only needs a change of sign, not a monotone `cdf`, so it also works with the tiny arbitrage accepted by `is_ok`. Interpolating the `cdf` on the grid would be wrong without raising.
   - $p$ must be strictly in $(0, 1)$, and the output keeps the shape of the input.

Errors are not caught. A `ValueError` (bad inputs, naive datetimes, fewer than 5 usable quotes) or an `SVIFitError` reaches the caller, which records the event as excluded with its reason. `run_pipeline` does not call `is_ok`: it returns all the numbers, and the caller decides.

---

## Tests

**Setup.** Patri's `make_synthetic_chain`:
- $S_0 = 5000$, $r = 5\%$;
- snapshot at 15:55 New York, expiry at 16:00 the next day ($T \approx$ 1 day, like the CPI and NFP events);
- strikes from 4800 to 5200 every 5 points.

Two models:
- **Black–Scholes**, vol 15%: SVI contains it exactly, with $b = 0$;
- **a mixture of two lognormals** (70% at vol 12%, 30% at vol 25%): SVI can only approximate it.

**`tests/test_is_ok.py`** (10 tests). The base case is a valid `DensityResult` built by hand from the Black–Scholes density $\mathcal N(-w/2,\ w)$. Each test changes one field with `dataclasses.replace`.

| Test | Change | Expected |
|---|---|---|
| valid result | none | `True` |
| poor fit | `svi_rmse_iv = 0.02` | `False` |
| NaN RMSE | `svi_rmse_iv = nan` | `False` |
| butterfly arbitrage | a clearly negative stretch of `q`, `g_min = -0.5` | `False` |
| NaN `g_min` | `g_min = nan` | `False` |
| tiny arbitrage | one tail point $q = -10^{-12}$, `g_min` $= -10^{-12}$ | `True`, and the stored `q` keeps the negative value |
| narrow grid | grid of $\pm 2$ standard deviations (mass about 0.954) | `False` |
| mass above one | `1.01 * q` | `False` |
| NaN in density | one NaN in `q` | `False` |
| thresholds are arguments | RMSE 0.02 and `g_min` $= -10^{-6}$ | `False` with the defaults, `True` with looser thresholds |

The "tiny arbitrage" test records the choice to accept a tiny arbitrage: it would fail with a strict sign check.

**`tests/test_pipeline.py`** (11 test functions, 14 cases)

| Test | What it checks |
|---|---|
| snapshot fields | $T$, $D$, $F = S_0 e^{rT}$ within $10^{-9}$, ATM quotes at 5000 and 5005 |
| fit quality | `n_quotes` $\ge 5$, $k_{min} < 0 < k_{max}$, RMSE $< 10^{-6}$, $g_{min} = 1$, mass $= 1$, `is_ok` |
| known density | `q`, `cdf` and `sf` equal the exact normal within $10^{-6}$ of the peak and $10^{-9}$ |
| quantiles | `ppf` equals `norm.ppf` within $10^{-9}$, on a $2\times2$ input whose shape is kept |
| bracket widening | `ppf(1e-30)` falls left of the grid and `cdf(ppf(1e-30))` $= 10^{-30}$ |
| invalid $p$ ×2 | $p = 0$ and $p = 1$ raise `ValueError` |
| unusable quotes | a put priced above any Black-76 price (`iv` NaN) and a locked book (`weight` NaN) are dropped: `n_quotes` decreases by 2, the fit is still exact |
| too few quotes | 3 strikes raise the `ValueError` of `fit_svi` |
| noisy quotes ×3 | Black–Scholes with 0.02 points of noise, seeds 1–3: quantiles at 10%, 50% and 90% within 0.05 sd. Measured error: up to 0.016 sd |
| mixture | `is_ok`; quantiles at 10–90% within 0.1 sd and $\text{IQR}_{0.10}$ within 5% of the true ones. Measured: 0.035 sd and 1.4% |
| chain not modified | the input chain is unchanged after `run_pipeline` |

The noisy and mixture tolerances were set after measuring the actual errors, with a margin of about 3. On noisy chains the tests check quantiles, not the density point by point, for the reason below.

---

## Main decisions

- **The pipeline knows nothing about events.** `run_pipeline` keeps taking `(chain, as_of, expiry, r)`. Loading a chain (`load_event_chain`) and its rate (`rate_at`) goes in a separate `run_event(event_id, chains_dir, rates)`, proposed in `src/oid/events/`, part of the event loop of part B. Reasons:
  - it is the convention of `interface.py`;
  - synthetic tests need no files;
  - `r` stays under the caller's control;
  - data errors and fit errors stay separate.
- **`is_ok` accepts butterfly arbitrage up to `g_tol`** and delegates the grid, finiteness and mass checks to `check_density`.
- **Unusable quotes are dropped in `run_pipeline`**, not in `implied_vols` or `fit_svi`.
- **`svi_rmse_iv` is unweighted**, the literal meaning of "0.01 = 1 vol point". The fit weights $1/(\text{ask}-\text{bid})$ use the spread in index points: they are largest in the far wings, where the spread in vol is widest. A weighted RMSE would therefore stress the noisiest quotes.
- **`ppf` with `brentq`** on the closed-form `cdf`, as a private helper in `pipeline.py`, so `distribution.py` is unchanged.
- **Ruff:** `# noqa: N806` on `T`, `D` and `F` in `run_pipeline`. `pipeline.py` is not in the per-file ignores of `pricing` and `density`, and the names match the fields of `DensityResult`.

---

## Open points for the next call

1. **SVI $\sigma$ on its lower bound.** On Black–Scholes chains with 0.005–0.02 points of noise, 3 fits out of 6 end with $\sigma$ on its lower bound (0.001 ATM standard deviations), often with $\rho = -0.999$. The smile gets a sharp kink at $k = m$.
   - **Cause:** the fit only sees the curve at the strikes. At a strike at distance $d$ from the vertex, $\sigma$ changes $w$ by about $\sigma^2/(2d)$, so when $\sigma \ll \Delta k$ (strike spacing, about 0.13 sd here) the objective is flat in $\sigma$, and the noise pushes it to the bound.
   - **Effect:** $w''(m) = b/\sigma$, so the density gets a needle at $k = m$ (up to 24 times the true density) holding about 0.27% of probability moved from the left tail.
     - The `cdf` is off by up to about 0.3 percentage points;
     - quantiles move by less than 0.02 sd;
     - the needle is narrower than the grid step, so the mass check of `is_ok` passes or fails depending on `n_points` (2001 → `True`, 2002 → `False` on the same fit).
   - **Proposed fix:** a lower bound $\sigma \ge \Delta k$ in `fit_svi`. On the same cases:
     - the needle disappears and the mass is exactly 1;
     - the RMSE against the true vol goes down;
     - the RMSE against the market rises by 0.2–2%;
     - fits where the bound is not active are unchanged.
   - **To decide:** which $\Delta k$ on real data, where the spacing varies. A separate note with figures and code to reproduce is shared with Kamil.
2. **`evaluation-plan.md` §2.4** still says "butterfly condition $g(k) \ge 0$". It should become "$g_{min} \ge -g_{tol}$". To update in the final report.
3. **Diagnostics on real data** (part B, next): for each event, save `ok`, `svi_rmse_iv`, `g_min`, `mass_in_grid`, `n_quotes`, the quotes dropped before the fit, whether $\sigma$ and $\rho$ are on their bounds, and the reason of any exclusion. This will:
   - calibrate `max_rmse_iv` against the bid–ask spread in vol;
   - measure how often the $\sigma$ issue appears;
   - produce the list of exclusions required by §2.4.
4. **`run_event`:** to confirm with Patrizio that loading the chain and the rate stays outside `run_pipeline`.

---

## Notes for the PR

- **Merge after Kamil's `feat/svi-density`.** Until then, the `run_pipeline` tests fail on this branch with `NotImplementedError` from the distribution stubs.
- **mypy was skipped in pre-commit (`SKIP=mypy`).** The errors are in `src/oid/density/svi.py` and `tests/test_svi.py` on `main`, already fixed in Kamil's `feat/svi-density` (commit `e93a4d6`). The new files pass `mypy --strict`.
