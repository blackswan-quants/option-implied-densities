"""Run the pipeline on one event of the calendar.

Glue between the event files and ``run_pipeline``: load the chain snapshot,
pick the rate known at the snapshot, run the pipeline. No quality filter
here: ``run_event`` returns every fit, ``run_events`` loops over the
calendar and records, for each event, whether it is usable and why not.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from oid.data.databento import load_event_chain
from oid.data.rates import rate_at
from oid.density.mixture import MixtureFitError
from oid.density.svi import SVIFitError
from oid.pipeline import run_pipeline
from oid.types import DensityResult


class EventDataError(Exception):
    """The data of an event cannot be used: missing file, bad chain or rate.

    Kept apart from the fit errors of ``run_pipeline`` (ValueError,
    SVIFitError, MixtureFitError), so that the event loop can tell the two
    reasons apart.
    """


def run_event(
    event_id: str,
    chains_dir: Path,
    rates: pd.Series,
    as_of: datetime | None = None,
    expected_expiry: date | None = None,
    **pipeline_kwargs: Any,
) -> DensityResult:
    """Build the density of one event.

    Parameters
    ----------
    event_id : str
        Event id from ``data/events.csv``, e.g. ``"FOMC_2024-07-31"``.
    chains_dir : Path
        Folder with the downloaded chains, usually ``data/chains``.
    rates : pd.Series
        Rates indexed by date, as returned by ``load_rates``.
    as_of : datetime or None
        Snapshot time, timezone-aware. None means the last bar of the window.
    expected_expiry : date or None
        Expiry date from ``events.csv``. If given, it must match the expiry
        found in the file.
    **pipeline_kwargs
        Passed to ``run_pipeline`` (max_rel_spread, min_bid, weighting, n_sd,
        n_points, model, n_components).

    Returns
    -------
    DensityResult
        Result of ``run_pipeline``, not filtered by ``is_ok``.

    Raises
    ------
    EventDataError
        If the chain file is missing or unusable, the expiry does not match
        or no recent rate is available.
    ValueError, SVIFitError, MixtureFitError
        From ``run_pipeline``, when the fit fails.
    """
    # 1. data: chain snapshot and rate
    try:
        snap = load_event_chain(event_id, chains_dir, as_of)
        if expected_expiry is not None and snap.expiry.date() != expected_expiry:
            raise ValueError(
                f"expiry {snap.expiry.date()} in the file, {expected_expiry} expected"
            )
        r = rate_at(snap.as_of, rates)
    except (OSError, ValueError) as e:
        raise EventDataError(f"{event_id}: {type(e).__name__}: {e}") from e

    # 2. fit: errors reach the caller unchanged
    return run_pipeline(snap.chain, snap.as_of, snap.expiry, r, **pipeline_kwargs)


SUMMARY_COLUMNS = [
    "event_id",
    "type",
    "status",
    "reason",
    "overlap_flag",
    "as_of",
    "expiry",
    "T",
    "F",
    "D",
    "n_quotes",
    "svi_rmse_iv",
    "g_min",
    "mass_in_grid",
]
"""Columns of the summary table returned by run_events."""


def run_events(
    events: pd.DataFrame,
    chains_dir: Path,
    rates: pd.Series,
    is_ok_kwargs: Mapping[str, float] | None = None,
    **pipeline_kwargs: Any,
) -> tuple[pd.DataFrame, dict[str, DensityResult]]:
    """Run the pipeline on every event of the calendar.

    Each event ends with one status:

    - ``"skipped"``: data_status is not ``"available"``, nothing is run;
    - ``"data"``: EventDataError (missing file, bad chain, no rate);
    - ``"fit"``: ValueError, SVIFitError or MixtureFitError from
      run_pipeline;
    - ``"not_ok"``: the fit ran but ``is_ok`` is False;
    - ``"ok"``: usable.

    Overlapping events are run like the others: overlap_flag is copied to the
    summary and the exclusion is left to the analysis.

    Parameters
    ----------
    events : pd.DataFrame
        The calendar, as read from ``data/events.csv``. Uses the columns
        event_id, type, expiry_date, overlap_flag and data_status.
    chains_dir : Path
        Folder with the downloaded chains, usually ``data/chains``.
    rates : pd.Series
        Rates indexed by date, as returned by ``load_rates``.
    is_ok_kwargs : Mapping or None
        Thresholds passed to ``DensityResult.is_ok`` (max_rmse_iv,
        min_mass, g_tol). None means its defaults.
    **pipeline_kwargs
        Passed to ``run_pipeline`` through ``run_event``.

    Returns
    -------
    summary : pd.DataFrame
        One row per event, columns SUMMARY_COLUMNS, in the order of events.
        Fit columns are NaN when no fit is available.
    results : dict
        DensityResult of every event that reached the end of the pipeline
        (status "ok" or "not_ok"), by event_id.
    """
    is_ok_kwargs = dict(is_ok_kwargs or {})
    rows: list[dict[str, Any]] = []
    results: dict[str, DensityResult] = {}

    for ev in events.itertuples(index=False):
        event_id = str(ev.event_id)
        row: dict[str, Any] = {
            "event_id": event_id,
            "type": ev.type,
            "overlap_flag": bool(ev.overlap_flag),
            "reason": "",
        }
        if ev.data_status != "available":
            row.update(status="skipped", reason=str(ev.data_status))
            rows.append(row)
            continue

        expiry = pd.Timestamp(str(ev.expiry_date)).date()
        try:
            res = run_event(
                event_id,
                chains_dir,
                rates,
                expected_expiry=expiry,
                **pipeline_kwargs,
            )
        except EventDataError as e:
            row.update(status="data", reason=str(e))
        except (ValueError, SVIFitError, MixtureFitError) as e:
            row.update(status="fit", reason=f"{type(e).__name__}: {e}")
        else:
            results[event_id] = res
            ok = res.is_ok(**is_ok_kwargs)
            row.update(
                status="ok" if ok else "not_ok",
                as_of=res.as_of,
                expiry=res.expiry,
                T=res.T,
                F=res.F,
                D=res.D,
                n_quotes=res.n_quotes,
                svi_rmse_iv=res.svi_rmse_iv,
                g_min=res.g_min,
                mass_in_grid=res.mass_in_grid,
            )
        rows.append(row)

    summary = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    return summary, results
