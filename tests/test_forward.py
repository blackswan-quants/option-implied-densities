"""Tests for the forward and the ATM quotes in oid.pricing.forward."""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from oid.data.chain import time_to_expiry
from oid.evaluation.synthetic import make_synthetic_chain
from oid.pricing.forward import implied_forward

AS_OF = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
EXPIRY = datetime(2026, 12, 10, 21, 0, tzinfo=UTC)  # 16:00 New York
R = 0.04
S0 = 5000.0
STRIKES = np.arange(4500.0, 5505.0, 5.0)
T = time_to_expiry(AS_OF, EXPIRY)
F_TRUE = float(S0 * np.exp(R * T))  # make_synthetic_chain does not return F
BS = {"name": "bs", "S0": S0, "sigma": 0.15}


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
