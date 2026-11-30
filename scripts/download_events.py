"""Download SPXW option chains for every event in data/events.csv from Databento.

For each event it downloads:
  - cbbo-1m    : consolidated NBBO bid/ask per minute, only inside the
                 observation window
  - definition : strike / expiry / call-put of every contract, for the
                 observation day
keeps only the contracts of the event expiry (events.csv `expiry_date`) and saves
one Parquet file per event in data/chains/{event_id}.parquet (not committed).

Window end (Databento `end` is exclusive):
  - CPI / NFP (previous day 15:45-15:55 ET): end + 1 minute, so the 15:55 bar is
    included (11 bars). Nothing is released near that time, so the extra bar is
    harmless.
  - FOMC (same day 13:50-14:00 ET): end left exclusive, last bar 13:59 (10 bars).
    The 14:00 bar is the announcement minute and could already contain the
    reaction.

Usage (from the repo root; databento and pyarrow are not project dependencies,
so `--with` adds them for this run only):
  # put the key in ~/.zshrc (Mac / zsh), then open a new terminal or
  # `source ~/.zshrc`:
  #   export DATABENTO_API_KEY="db-..."
  # 1) only prints the total cost, downloads nothing
  uv run --with databento --with pyarrow python scripts/download_events.py --cost
  # 2) downloads everything (skips files already saved)
  uv run --with databento --with pyarrow python scripts/download_events.py
"""

import os
import sys
from pathlib import Path

import databento as db
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = DATA / "chains"
DATASET = "OPRA.PILLAR"
PARAMS = dict(dataset=DATASET, stype_in="parent", symbols=["SPXW.OPT"])
NY = "America/New_York"
INCLUDE_LAST_BAR = {"CPI": True, "NFP": True, "FOMC": False}

client = db.Historical(os.environ["DATABENTO_API_KEY"])
events = pd.read_csv(DATA / "events.csv")
# skip events whose data is not out yet
events = events[events.data_status == "available"]


def window(e):
    """Return the Databento (start, end) of the observation window of event `e`."""
    start = pd.Timestamp(e.obs_start_utc)
    end = pd.Timestamp(e.obs_end_utc)
    if INCLUDE_LAST_BAR[e.type]:
        end += pd.Timedelta(minutes=1)
    return start, end


def day_range(date_str):
    """Return the (day, next day) date strings covering the whole of `date_str`."""
    d = pd.Timestamp(date_str)
    return d.strftime("%Y-%m-%d"), (d + pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def expiry_date(expiration):
    """Return the calendar date of the expiry.

    `expiration` is a UTC timestamp: convert to New York, except when it is
    exactly 00:00 UTC (date-only convention), where the UTC date is the date.
    """
    ts = pd.to_datetime(expiration, utc=True)
    midnight = (ts.dt.hour == 0) & (ts.dt.minute == 0) & (ts.dt.second == 0)
    ny_date = ts.dt.tz_convert(NY).dt.strftime("%Y-%m-%d")
    utc_date = ts.dt.strftime("%Y-%m-%d")
    return ny_date.where(~midnight, utc_date)


if "--cost" in sys.argv:
    total = 0.0
    for e in events.itertuples():
        start, end = window(e)
        c1 = client.metadata.get_cost(schema="cbbo-1m", start=start, end=end, **PARAMS)
        d0, d1 = day_range(e.obs_date)
        c2 = client.metadata.get_cost(schema="definition", start=d0, end=d1, **PARAMS)
        total += c1 + c2
        print(f"{e.event_id:18s}  quotes ${c1:.3f}  definitions ${c2:.3f}")
    print(f"\nTOTAL for {len(events)} events: ${total:.2f}")
    sys.exit()

OUT_DIR.mkdir(parents=True, exist_ok=True)
failures = []
for e in events.itertuples():
    path = OUT_DIR / f"{e.event_id}.parquet"
    if path.exists():
        continue
    try:
        start, end = window(e)
        quotes = client.timeseries.get_range(
            schema="cbbo-1m", start=start, end=end, **PARAMS
        ).to_df()
        d0, d1 = day_range(e.obs_date)
        defs = client.timeseries.get_range(
            schema="definition", start=d0, end=d1, **PARAMS
        ).to_df()
        defs = defs[
            [
                "instrument_id",
                "raw_symbol",
                "strike_price",
                "expiration",
                "instrument_class",
            ]
        ]
        defs = defs.drop_duplicates("instrument_id")

        chain = quotes.reset_index().merge(defs, on="instrument_id", how="left")
        # keep only the event expiry
        chain = chain[expiry_date(chain["expiration"]) == e.expiry_date]
        if chain.empty:
            raise ValueError(f"no quotes for expiry {e.expiry_date}")
        chain["event_id"] = e.event_id

        tmp = path.with_name(path.name + ".tmp")
        chain.to_parquet(tmp, index=False)
        # a crash never leaves a half-written file that would be skipped
        os.replace(tmp, path)
        n_contracts = chain.instrument_id.nunique()
        print(f"{e.event_id}: {len(chain)} rows, {n_contracts} contracts")
    except Exception as exc:
        failures.append((e.event_id, f"{type(exc).__name__}: {exc}"))
        print(f"{e.event_id}: FAILED ({type(exc).__name__}: {exc})")

n_ok = len(events) - len(failures)
print(f"\nDone: {n_ok} ok or already saved, {len(failures)} failed.")
for event_id, err in failures:
    print(f"  {event_id}: {err}")
