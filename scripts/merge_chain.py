"""Turn an event's raw chain into "merged data" (wide format).

Input is data/chains/{event_id}.parquet, one row per contract per minute.
Output is one row per strike with columns
    strike, call_bid, call_ask, put_bid, put_ask
which is the input format of clean_chain.

Snapshot rule: for each contract take its last quote at or before the chosen
minute (forward-fill inside the window), because from 2025 on some contracts
skip minutes. Default minute = last minute of the window. A strike that has only
a call or only a put keeps NaN on the missing side. A missing bid (0 in older
files, NaN in newer ones) is stored as 0.0, so all events use the same
convention.

Usage (from the repo root; pyarrow is added for this run with `--with`):
  # all events -> data/merged/{event_id}.parquet
  uv run --with pyarrow python scripts/merge_chain.py
  # one event, prints the table
  uv run --with pyarrow python scripts/merge_chain.py FOMC_2024-07-31
  # one event, snapshot at 13:55 ET
  uv run --with pyarrow python scripts/merge_chain.py FOMC_2024-07-31 13:55

In Python (with scripts/ on the path):
  from merge_chain import merge_chain
  m = merge_chain("FOMC_2024-07-31")            # last minute
  m = merge_chain("FOMC_2024-07-31", "13:55")   # chosen minute (ET)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHAINS = ROOT / "data" / "chains"
MERGED = ROOT / "data" / "merged"
NY = "America/New_York"


def merge_chain(event_id, minute=None):
    """Return the wide chain for one event at `minute`.

    `minute` is "HH:MM" New York time; None means the last minute of the window.
    """
    df = pd.read_parquet(CHAINS / f"{event_id}.parquet")

    if minute is None:
        snap = df["ts_recv"].max()
    else:
        day = df["ts_recv"].min().tz_convert(NY).strftime("%Y-%m-%d")
        snap = pd.Timestamp(f"{day} {minute}", tz=NY).tz_convert("UTC")
        if not df["ts_recv"].min() <= snap <= df["ts_recv"].max():
            first, last = (
                df["ts_recv"].agg(["min", "max"]).dt.tz_convert(NY).dt.strftime("%H:%M")
            )
            raise ValueError(
                f"{event_id}: minute {minute} outside the window {first}-{last} ET"
            )

    # last available quote of each contract at or before the snapshot; take the
    # whole last row (groupby.last() would mix bid/ask from different minutes)
    quotes = (
        df[df["ts_recv"] <= snap]
        .sort_values("ts_recv")
        .groupby("instrument_id")
        .tail(1)
    )
    quotes["bid_px_00"] = quotes["bid_px_00"].fillna(0.0)

    wide = quotes.pivot(  # noqa: PD010 (pivot fails loudly on duplicate strikes)
        index="strike_price",
        columns="instrument_class",
        values=["bid_px_00", "ask_px_00"],
    ).sort_index()
    out = pd.DataFrame(
        {
            "strike": wide.index,
            "call_bid": wide.get(("bid_px_00", "C")),
            "call_ask": wide.get(("ask_px_00", "C")),
            "put_bid": wide.get(("bid_px_00", "P")),
            "put_ask": wide.get(("ask_px_00", "P")),
        }
    ).reset_index(drop=True)
    out.attrs["event_id"] = event_id
    out.attrs["snapshot_utc"] = str(snap)
    return out


def merge_all(minute=None):
    """Merge every downloaded chain and save it to data/merged/."""
    MERGED.mkdir(parents=True, exist_ok=True)
    failures = []
    files = sorted(CHAINS.glob("*.parquet"))
    for path in files:
        event_id = path.stem
        try:
            m = merge_chain(event_id, minute)
            m.to_parquet(MERGED / f"{event_id}.parquet", index=False)
            print(f"{event_id}: {len(m)} strikes")
        except Exception as exc:
            failures.append(event_id)
            print(f"{event_id}: FAILED ({type(exc).__name__}: {exc})")
    n_ok = len(files) - len(failures)
    print(f"\nDone: {n_ok} saved in {MERGED}/, {len(failures)} failed.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        merge_all()
    else:
        m = merge_chain(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
        snapshot = m.attrs["snapshot_utc"]
        print(f"{m.attrs['event_id']}  snapshot {snapshot}  ({len(m)} strikes)")
        pd.set_option("display.max_rows", 40)
        print(m.to_string(max_rows=40))
