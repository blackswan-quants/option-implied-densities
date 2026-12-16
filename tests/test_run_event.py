"""Tests for run_event and run_events in oid.events.run.

Chains are synthetic Black-Scholes chains written to tmp_path in the format
of download_events.py, never real data (OPRA licence).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from oid.evaluation.synthetic import make_synthetic_chain
from oid.events.run import SUMMARY_COLUMNS, EventDataError, run_event, run_events

# CPI on 2024-08-14: window on the previous day, last bar 15:55 New York
EVENT_ID = "CPI_2024-08-14"
AS_OF = datetime(2024, 8, 13, 19, 55, tzinfo=UTC)
EXPIRY_DATE = date(2024, 8, 14)
EXPIRY = pd.Timestamp("2024-08-14 16:00", tz="America/New_York").to_pydatetime()
R = 0.05
S0 = 5000.0
STRIKES = np.arange(4800.0, 5200.0 + 1.0, 5.0)
BS = {"name": "bs", "S0": S0, "sigma": 0.15}


def _raw_chain(strikes: np.ndarray, bars: int = 3) -> pd.DataFrame:
    """Synthetic chain in the format of download_events.py, `bars` minutes."""
    chain, _ = make_synthetic_chain(BS, strikes, AS_OF, EXPIRY, R, 0.0)
    frames = []
    for i in range(bars):
        frames.append(
            pd.DataFrame(
                {
                    "ts_recv": pd.Timestamp(AS_OF - timedelta(minutes=bars - 1 - i)),
                    "instrument_id": np.arange(len(chain)),
                    "bid_px_00": chain["bid"].to_numpy(),
                    "ask_px_00": chain["ask"].to_numpy(),
                    "strike_price": chain["strike"].to_numpy(),
                    "instrument_class": chain["option_type"].to_numpy(),
                    "expiration": pd.Timestamp(EXPIRY_DATE, tz="UTC"),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _rates(last_day: str = "2024-08-12") -> pd.Series:
    """Rates as load_rates returns them: DatetimeIndex, continuous rate."""
    index = pd.DatetimeIndex(["2024-08-09", last_day])
    return pd.Series([R, R], index=index, name="rate")


@pytest.fixture
def chains_dir(tmp_path: Path) -> Path:
    _raw_chain(STRIKES).to_parquet(tmp_path / f"{EVENT_ID}.parquet", index=False)
    return tmp_path


def _events(**overrides: Any) -> pd.DataFrame:
    """One-row calendar with the columns run_events uses."""
    row = {
        "event_id": EVENT_ID,
        "type": "CPI",
        "expiry_date": EXPIRY_DATE.isoformat(),
        "overlap_flag": False,
        "data_status": "available",
    }
    row.update(overrides)
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# run_event
# ---------------------------------------------------------------------------


def test_run_event_recovers_the_snapshot(chains_dir: Path) -> None:
    res = run_event(EVENT_ID, chains_dir, _rates(), expected_expiry=EXPIRY_DATE)
    t = (EXPIRY - AS_OF).total_seconds() / (365 * 24 * 3600)
    assert res.as_of == AS_OF
    assert res.expiry == EXPIRY
    assert res.T == pytest.approx(t)
    assert res.D == pytest.approx(np.exp(-R * t))
    assert res.F == pytest.approx(S0 * np.exp(R * t), rel=1e-9)
    assert res.is_ok()


def test_run_event_snapshot_at_a_chosen_minute(chains_dir: Path) -> None:
    as_of = AS_OF - timedelta(minutes=1)
    res = run_event(EVENT_ID, chains_dir, _rates(), as_of=as_of)
    assert res.as_of == as_of


def test_run_event_passes_kwargs_to_the_pipeline(chains_dir: Path) -> None:
    res = run_event(EVENT_ID, chains_dir, _rates(), n_points=501)
    assert res.k_grid.size == 501


def test_run_event_mixture_model(chains_dir: Path) -> None:
    res = run_event(EVENT_ID, chains_dir, _rates(), model="mixture")
    assert res.model == "mixture"
    assert res.mixture_params is not None
    assert res.is_ok()


def test_run_events_mixture_model(chains_dir: Path) -> None:
    summary, results = run_events(_events(), chains_dir, _rates(), model="mixture")
    assert summary["status"].tolist() == ["ok"]
    assert np.isnan(summary["g_min"].iloc[0])
    assert results[EVENT_ID].model == "mixture"


def test_missing_file_is_a_data_error(tmp_path: Path) -> None:
    with pytest.raises(EventDataError, match="FileNotFoundError"):
        run_event(EVENT_ID, tmp_path, _rates())


def test_wrong_expiry_is_a_data_error(chains_dir: Path) -> None:
    with pytest.raises(EventDataError, match="expected"):
        run_event(EVENT_ID, chains_dir, _rates(), expected_expiry=date(2024, 8, 15))


def test_stale_rate_is_a_data_error(chains_dir: Path) -> None:
    rates = pd.Series([R], index=pd.DatetimeIndex(["2024-07-01"]), name="rate")
    with pytest.raises(EventDataError, match="days old"):
        run_event(EVENT_ID, chains_dir, rates)


def test_fit_errors_are_not_data_errors(tmp_path: Path) -> None:
    # three strikes: fewer usable quotes than SVI parameters
    raw = _raw_chain(np.array([4995.0, 5000.0, 5005.0]))
    raw.to_parquet(tmp_path / f"{EVENT_ID}.parquet", index=False)
    with pytest.raises(ValueError, match="SVI has 5 parameters") as info:
        run_event(EVENT_ID, tmp_path, _rates())
    assert not isinstance(info.value, EventDataError)


# ---------------------------------------------------------------------------
# run_events
# ---------------------------------------------------------------------------


def test_run_events_ok(chains_dir: Path) -> None:
    summary, results = run_events(_events(), chains_dir, _rates())
    assert list(summary.columns) == SUMMARY_COLUMNS
    row = summary.iloc[0]
    assert row["status"] == "ok"
    assert row["reason"] == ""
    assert row["n_quotes"] == results[EVENT_ID].n_quotes
    assert row["F"] == pytest.approx(results[EVENT_ID].F)


def test_run_events_not_ok_keeps_the_result(chains_dir: Path) -> None:
    summary, results = run_events(
        _events(), chains_dir, _rates(), is_ok_kwargs={"max_rmse_iv": -1.0}
    )
    assert summary.iloc[0]["status"] == "not_ok"
    assert EVENT_ID in results


def test_run_events_records_data_and_fit_errors(tmp_path: Path) -> None:
    raw = _raw_chain(np.array([4995.0, 5000.0, 5005.0]))
    raw.to_parquet(tmp_path / f"{EVENT_ID}.parquet", index=False)
    events = pd.concat(
        [_events(), _events(event_id="NFP_2024-08-02", type="NFP")],
        ignore_index=True,
    )
    summary, results = run_events(events, tmp_path, _rates())
    assert list(summary["status"]) == ["fit", "data"]
    assert summary.iloc[0]["reason"].startswith("ValueError")
    assert "FileNotFoundError" in summary.iloc[1]["reason"]
    assert summary["F"].isna().all()
    assert results == {}


def test_run_events_skips_unavailable_events(tmp_path: Path) -> None:
    events = _events(data_status="downloadable from 2024-08-15")
    summary, results = run_events(events, tmp_path, _rates())
    row = summary.iloc[0]
    assert row["status"] == "skipped"
    assert row["reason"] == "downloadable from 2024-08-15"
    assert results == {}


def test_run_events_copies_the_overlap_flag(chains_dir: Path) -> None:
    summary, _ = run_events(_events(overlap_flag=True), chains_dir, _rates())
    assert bool(summary.iloc[0]["overlap_flag"]) is True
    assert summary.iloc[0]["status"] == "ok"
