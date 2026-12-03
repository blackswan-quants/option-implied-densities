# Week 2 – final report (Francesco, pricing)

*Week of 30 Nov – 4 Dec 2026. Project 4: Option Implied Densities.*

## Summary

- Implemented the three pricing functions assigned in the second call: **`implied_forward`**, **`atm_quotes`** and **`implied_vols`**, with their tests.
- **PR #9 merged into `main`** (by Patrizio, 3 Dec, 18:53).
- 13 new tests; the full suite has 33 tests, all passing. `ruff`, `ruff format` and `mypy --strict` are clean.
- Settled the `option_type` convention (`"C"`/`"P"`) with the team, which closes the first open point of Patri's week 2 report.
- Found and documented an issue between `implied_vols` and `fit_svi` (NaN rows), with a proposal for the next call.

---

## What was assigned (call PDF)

| Function | File | Tests asked in the PDF |
|---|---|---|
| `implied_forward(chain, r, T)` | `src/oid/pricing/forward.py` | recovers a known F on a synthetic chain; raises an error if there are no call-put pairs |
| `atm_quotes(chain, F)` | `src/oid/pricing/forward.py` | returns two strikes with K₁ ≤ F < K₂; handles F equal to a strike |
| `implied_vols(chain, F, r, T, weighting)` | `src/oid/pricing/iv.py` | price → vol → price round trip; uses OTM options only; a price below intrinsic gives NaN without crashing |

All of them are delivered, with every test asked in the PDF.

---

## Functions

**`implied_forward(chain, r, T) -> float`**: forward from put-call parity.
- Pairs calls and puts on the same strike; pairs with a missing mid are dropped.
- Each pair gives an estimate $F_K = K + e^{rT}(C - P)$, since $C - P = D(F - K)$ holds for European options without any model.
- Keeps the 5 pairs with the smallest $|C - P| = D\,|F - K|$: the strikes closest to the money, where spreads are tightest, found without knowing F in advance.
- Returns the median of their $F_K$, so a single bad quote does not move F.
- Raises `ValueError` if no strike has both a call and a put.

**`atm_quotes(chain, F) -> DataFrame`**: quotes at the two strikes bracketing F, the input of the straddle implied move.
- Candidates are the strikes with both a call and a put and no missing quote.
- $K_1$ = largest strike ≤ F, $K_2$ = smallest strike > F; if F equals a strike, that strike is $K_1$.
- Returns two rows with columns `strike, call_bid, call_ask, call_mid, put_bid, put_ask, put_mid` (the format of `DensityResult.atm_quotes`).
- Raises `ValueError` if one side of F has no valid strike (F outside the strike range, fewer than two valid strikes).

**`implied_vols(chain, F, r, T, weighting) -> DataFrame`**: Black-76 implied vols, the input of the SVI fit.
- Keeps OTM options only: puts for K < F, calls for K ≥ F. Output sorted by strike.
- Each mid is inverted by `black76_iv`: with $f(\sigma) = \text{Black}(\sigma) - \text{mid}$, if $f(10^{-6}) < 0 < f(5)$ then `brentq` finds the unique root (the price is increasing in σ); otherwise the result is NaN. This single check covers prices below intrinsic, prices above the no-arbitrage bound and NaN prices.
- Columns: `strike`, `k` = $\ln(K/F)$, `option_type`, `mid`, `iv`, `w` = $\text{iv}^2 T$, `weight`.
- `weight` is $1/(\text{ask} - \text{bid})$ with `"inv_spread"` and 1 with `"equal"`; any other value raises `ValueError`.

---

## Tests

**Setup.** Patri's `make_synthetic_chain` with $S_0 = 5000$, $r = 4\%$, strikes from 4500 to 5500 every 5 points, about one week to expiry and no noise. The true forward is recomputed as $F = S_0 e^{rT}$, since the function does not return it. Small hand-made chains are used for edge cases the synthetic chain cannot produce.

**`tests/test_forward.py`** (9 tests)

| Test | What it checks |
|---|---|
| known forward | `implied_forward` recovers the true F within 10⁻⁸ on a Black-Scholes chain |
| no pairs ×3 | `ValueError` with calls only, puts only, and calls and puts on different strikes |
| bracketing | correct columns, $K_1 \le F < K_2$, adjacent strikes |
| quotes in place | on a hand-made chain where every quote is different, each value lands in the right row and column |
| strike choice ×3 | F between two strikes, F exactly on a strike (it becomes $K_1$), F on the lowest strike |

**`tests/test_iv.py`** (4 tests)

| Test | What it checks |
|---|---|
| round trip | price → iv → price gives back the mid (relative tolerance 10⁻⁸) on a mixture model with a skewed smile, so every strike has a different vol; repricing uses an independent Black-76 implementation |
| OTM only | puts all have K < F, calls K ≥ F, one option per strike |
| F on a strike | when F equals a strike, the call is kept and the put dropped |
| below intrinsic | a negative mid and a zero mid give NaN `iv` and `w` without crashing, while every other row has a valid iv |


---

## Contributions beyond the three functions

- **`option_type` labels.** The synthetic chain used `"call"`/`"put"` while `interface.py` said `"C"`/`"P"`. I proposed `"C"`/`"P"` (already in the docs and in Databento's `instrument_class`), the team agreed, and the change to `make_synthetic_chain` is in PR #9.
- **CI format check.** `ruff format --check` was failing on `main` because of a code block in Patri's report. The fix is in PR #9, identical to the one in Kamil's branch, so the two do not conflict.

---

## Main decisions

- Errors are `ValueError`, as in `time_to_expiry`.
- Black-76 pricing is private to `iv.py`, so the pipeline does not depend on the validation code.
- Rows with NaN `iv` or `weight` stay in the output of `implied_vols`; the weight is NaN for a zero spread instead of infinite.
- No signature was changed: the number of pairs for F is a module constant.

---

## Open points for the next call

1. **NaN rows before `fit_svi`.** Proposal: `run_pipeline` drops them and computes `n_quotes`, `k_min_quoted` and `k_max_quoted` on the rows actually used; `fit_svi` raises `ValueError` if it receives NaN.
2. **Databento adapter.** Confirm that it converts the merged files (one row per strike) into the long chain format, writing `"C"`/`"P"`.
3. **NaN frequency on real data.** After `clean_chain` the most likely source is a zero spread (`ask == bid`); worth counting on the 142 events.
