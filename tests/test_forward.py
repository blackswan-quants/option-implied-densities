"""Tests for the forward and the ATM quotes in oid.pricing.forward."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from oid.data.chain import time_to_expiry
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pricing.forward import atm_quotes, implied_forward

AS_OF = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
EXPIRY = datetime(2026, 12, 10, 21, 0, tzinfo=UTC)  # 16:00 New York
R = 0.04
S0 = 5000.0
STRIKES = np.arange(4500.0, 5505.0, 5.0)
T = time_to_expiry(AS_OF, EXPIRY)
F_TRUE = float(S0 * np.exp(R * T))  # make_synthetic_chain does not return F
BS = {"name": "bs", "S0": S0, "sigma": 0.15}
ATM_COLUMNS = [
    "strike",
    "call_bid",
    "call_ask",
    "call_mid",
    "put_bid",
    "put_ask",
    "put_mid",
]


def _small_chain() -> pd.DataFrame:
    # 3 strikes with a call and a put each; every quote is different, so a
    # quote ending up in the wrong row or column makes a test fail
    bid = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    return pd.DataFrame(
        {
            "strike": [4995.0, 4995.0, 5000.0, 5000.0, 5005.0, 5005.0],
            "option_type": ["C", "P", "C", "P", "C", "P"],
            "bid": bid,
            "ask": [b + 0.5 for b in bid],
            "mid": [b + 0.25 for b in bid],
        }
    )


# ---------- implied_forward ----------


def test_forward_recovers_true_value_without_noise() -> None:
    # without noise parity is exact: every F_K equals F
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, noise=0.0)
    assert implied_forward(chain, R, T) == pytest.approx(F_TRUE, abs=1e-8)


@pytest.mark.parametrize(
    ("strikes", "types"),
    [
        ([5000.0, 5005.0], ["C", "C"]),
        ([5000.0, 5005.0], ["P", "P"]),
        ([5000.0, 5005.0], ["C", "P"]),
    ],
    ids=["only_calls", "only_puts", "different_strikes"],
)
def test_forward_raises_without_pairs(strikes: list[float], types: list[str]) -> None:
    chain = pd.DataFrame(
        {"strike": strikes, "option_type": types, "bid": 10.0, "ask": 11.0, "mid": 10.5}
    )
    with pytest.raises(ValueError, match="call and a put"):
        implied_forward(chain, R, T)


# ---------- atm_quotes ----------


def test_atm_quotes_brackets_forward() -> None:
    chain, _ = make_synthetic_chain(BS, STRIKES, AS_OF, EXPIRY, R, noise=0.0)
    quotes = atm_quotes(chain, F_TRUE)
    assert list(quotes.columns) == ATM_COLUMNS
    k1, k2 = quotes["strike"]
    assert k1 <= F_TRUE < k2
    assert k2 - k1 == 5.0  # adjacent strikes on the 5-point grid


def test_atm_quotes_puts_quotes_in_the_right_place() -> None:
    expected = pd.DataFrame(
        {
            "strike": [5000.0, 5005.0],
            "call_bid": [3.0, 5.0],
            "call_ask": [3.5, 5.5],
            "call_mid": [3.25, 5.25],
            "put_bid": [4.0, 6.0],
            "put_ask": [4.5, 6.5],
            "put_mid": [4.25, 6.25],
        }
    )
    pd.testing.assert_frame_equal(atm_quotes(_small_chain(), 5002.0), expected)


@pytest.mark.parametrize(
    ("fwd", "strikes"),
    [
        (5002.0, [5000.0, 5005.0]),
        (5000.0, [5000.0, 5005.0]),
        (4995.0, [4995.0, 5000.0]),
    ],
    ids=["between_strikes", "on_strike", "on_lowest_strike"],
)
def test_atm_quotes_picks_bracketing_strikes(fwd: float, strikes: list[float]) -> None:
    # F equal to a strike: that strike is K1, because K1 <= F < K2
    assert atm_quotes(_small_chain(), fwd)["strike"].tolist() == strikes
