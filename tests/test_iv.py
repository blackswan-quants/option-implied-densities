"""Tests for the implied volatilities in oid.pricing.iv."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from oid.data.chain import time_to_expiry
from oid.evaluation.models import black_prices
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pricing.iv import implied_vols

AS_OF = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
EXPIRY = datetime(2026, 12, 10, 21, 0, tzinfo=UTC)  # 16:00 New York
R = 0.04
S0 = 5000.0
STRIKES = np.arange(4500.0, 5505.0, 5.0)
T = time_to_expiry(AS_OF, EXPIRY)
F_TRUE = float(S0 * np.exp(R * T))  # make_synthetic_chain does not return F
BS = {"name": "bs", "S0": S0, "sigma": 0.15}
# two lognormals with different vols: the smile is not flat
MIXTURE = {
    "name": "mixture",
    "S0": S0,
    "weights": [0.7, 0.3],
    "sigmas": [0.12, 0.30],
    "shifts": [0.0, -0.05],
}
IV_COLUMNS = ["strike", "k", "option_type", "mid", "iv", "w", "weight"]


def _reprice(strike: float, kind: str, iv: float) -> float:
    call, put = black_prices(F_TRUE, np.array([strike]), T, R, iv)
    return float(call[0] if kind == "C" else put[0])


# ---------- tests from the PDF ----------


def test_round_trip_price_vol_price() -> None:
    # price -> iv -> price gives back the mid, on a chain with a smile
    chain, _ = make_synthetic_chain(MIXTURE, STRIKES, AS_OF, EXPIRY, R, noise=0.0)
    out = implied_vols(chain, F_TRUE, R, T)
    assert list(out.columns) == IV_COLUMNS
    assert out["iv"].notna().all()
    repriced = [
        _reprice(strike, kind, iv)
        for strike, kind, iv in zip(
            out["strike"], out["option_type"], out["iv"], strict=True
        )
    ]
    np.testing.assert_allclose(repriced, out["mid"], rtol=1e-8, atol=1e-10)


def test_keeps_only_otm_options() -> None:
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, noise=0.0)
    out = implied_vols(chain, F_TRUE, R, T)
    is_put = out["option_type"] == "P"
    assert (out.loc[is_put, "strike"] < F_TRUE).all()
    assert (out.loc[~is_put, "strike"] >= F_TRUE).all()
    assert len(out) == len(STRIKES)  # one option per strike


def test_forward_on_a_strike_takes_the_call() -> None:
    # K >= F for calls: at K = F the call is kept and the put dropped
    chain = pd.DataFrame(
        {
            "strike": [4995.0, 4995.0, 5000.0, 5000.0, 5005.0, 5005.0],
            "option_type": ["C", "P", "C", "P", "C", "P"],
            "bid": 10.0,
            "ask": 11.0,
            "mid": 10.5,
        }
    )
    out = implied_vols(chain, 5000.0, R, T)
    assert out["option_type"].tolist() == ["P", "C", "C"]


def test_price_below_intrinsic_gives_nan() -> None:
    # OTM intrinsic value is 0: a negative mid is below it, a zero mid
    # cannot be matched by any sigma > 0
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, noise=0.0)
    bad_put = (chain["option_type"] == "P") & (chain["strike"] == 4900.0)
    bad_call = (chain["option_type"] == "C") & (chain["strike"] == 5100.0)
    chain.loc[bad_put, "mid"] = -1.0
    chain.loc[bad_call, "mid"] = 0.0
    out = implied_vols(chain, F_TRUE, R, T)
    bad = out["strike"].isin([4900.0, 5100.0])
    assert out.loc[bad, ["iv", "w"]].isna().all().all()
    assert out.loc[~bad, "iv"].notna().all()
