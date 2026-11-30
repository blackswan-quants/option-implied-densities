"""Check and visualize the SPXW option chains downloaded in data/chains/.

Usage (from the repo root; matplotlib and pyarrow are added with `--with`):
  # summary table of all events
  uv run --with matplotlib --with pyarrow python scripts/check_data.py
  # summary + plots for one event
  uv run --with matplotlib --with pyarrow python scripts/check_data.py FOMC_2024-07-31

The summary is also saved to data/summary.csv, the plots to
data/plots/{event_id}.png.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHAINS = DATA / "chains"
PLOTS = DATA / "plots"
EXPECTED_MINUTES = {"CPI": 11, "NFP": 11, "FOMC": 10}  # see download_events.py
# fewer contracts than this -> suspicious
MIN_CONTRACTS = 100
# fewer strikes with bid > 0 on both calls and puts at the last minute -> suspicious
MIN_TWO_SIDED = 20

events = pd.read_csv(DATA / "events.csv").set_index("event_id")


def load(event_id):
    """Load the raw chain of one event."""
    return pd.read_parquet(CHAINS / f"{event_id}.parquet")


def summarize(event_id, df):
    """Return summary statistics and quality flags for one event's chain."""
    e = events.loc[event_id]
    bid, ask = df["bid_px_00"], df["ask_px_00"]
    minutes = df["ts_recv"].nunique()
    expected = EXPECTED_MINUTES[e["type"]]
    win_start = pd.Timestamp(e["obs_start_utc"])
    win_end = pd.Timestamp(e["obs_end_utc"]) + pd.Timedelta(minutes=1)
    expiries = df["expiration"].dt.strftime("%Y-%m-%d").unique()

    last = df[df["ts_recv"] == df["ts_recv"].max()]
    # NaN > 0 is False, so NaN bids are excluded too
    quoted = last[last["bid_px_00"] > 0]
    call_strikes = set(quoted.loc[quoted.instrument_class == "C", "strike_price"])
    put_strikes = set(quoted.loc[quoted.instrument_class == "P", "strike_price"])
    two_sided = len(call_strikes & put_strikes)

    row = {
        "event_id": event_id,
        "rows": len(df),
        "contracts": df["instrument_id"].nunique(),
        "calls": df.loc[df.instrument_class == "C", "instrument_id"].nunique(),
        "puts": df.loc[df.instrument_class == "P", "instrument_id"].nunique(),
        "strikes": df["strike_price"].nunique(),
        "minutes": minutes,
        # contract-minutes with no row
        "missing_bars": df["instrument_id"].nunique() * minutes - len(df),
        # far OTM: no bid (0 in older files, NaN in newer)
        "no_bid": int((bid.isna() | (bid == 0)).sum()),
        "nan_ask": int(ask.isna().sum()),
        "crossed": int((ask < bid).sum()),
        "two_sided_strikes_last": two_sided,
    }

    problems = []
    if minutes != expected:
        problems.append(f"minutes {minutes}!={expected}")
    if df["ts_recv"].min() < win_start or df["ts_recv"].max() >= win_end:
        problems.append("bars outside window")
    if list(expiries) != [e["expiry_date"]]:
        problems.append(f"expiry {','.join(expiries)}")
    if row["contracts"] < MIN_CONTRACTS:
        problems.append("few contracts")
    if row["calls"] != row["puts"]:
        problems.append("calls!=puts")
    if row["crossed"] > 0:
        problems.append("crossed quotes")
    if row["nan_ask"] > 0:
        problems.append("NaN ask")
    if row["missing_bars"] > 0.05 * len(df):
        problems.append("many missing bars")
    if two_sided < MIN_TWO_SIDED:
        problems.append("few quoted strikes")
    row["flags"] = "; ".join(problems)
    return row


def summary_table():
    """Summarize every available event, print the table and save summary.csv."""
    rows = []
    for event_id, e in events.iterrows():
        if e["data_status"] != "available":
            continue
        if not (CHAINS / f"{event_id}.parquet").exists():
            rows.append({"event_id": event_id, "flags": "FILE MISSING"})
            continue
        rows.append(summarize(event_id, load(event_id)))
    table = pd.DataFrame(rows).set_index("event_id")
    cols = [c for c in table.columns if c != "flags"] + ["flags"]
    table = table[cols].astype({"flags": "string"})
    num = table.columns.drop("flags")
    table[num] = table[num].astype("Int64")
    table.to_csv(DATA / "summary.csv")

    pd.set_option(
        "display.width", 200, "display.max_rows", 500, "display.max_columns", 20
    )
    print(table.to_string())
    bad = table[table["flags"].fillna("") != ""]
    print(f"\n{len(table)} events checked, {len(bad)} flagged:")
    print(bad["flags"].to_string() if len(bad) else "  none")
    print(f"\nSaved {DATA / 'summary.csv'}")


def plot_event(event_id):
    """Plot mid prices and bid-ask spreads at the last bar of one event."""
    df = load(event_id)
    last_ts = df["ts_recv"].max()
    # only quotes with a real bid
    last = df[(df["ts_recv"] == last_ts) & (df["bid_px_00"] > 0)].copy()
    last["mid"] = (last["bid_px_00"] + last["ask_px_00"]) / 2
    last["spread"] = last["ask_px_00"] - last["bid_px_00"]
    calls = last[last.instrument_class == "C"].sort_values("strike_price")
    puts = last[last.instrument_class == "P"].sort_values("strike_price")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    t_et = last_ts.tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M ET")
    expiry = events.loc[event_id, "expiry_date"]
    fig.suptitle(f"{event_id}  |  last bar {t_et}  |  expiry {expiry}")

    ax1.plot(calls.strike_price, calls.mid, ".-", label="call")
    ax1.plot(puts.strike_price, puts.mid, ".-", label="put")
    ax1.set_ylabel("mid price")
    ax1.set_yscale("log")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(calls.strike_price, calls.spread, ".", label="call")
    ax2.plot(puts.strike_price, puts.spread, ".", label="put")
    ax2.set_ylabel("bid-ask spread")
    ax2.set_xlabel("strike")
    ax2.legend()
    ax2.grid(alpha=0.3)

    PLOTS.mkdir(parents=True, exist_ok=True)
    out = PLOTS / f"{event_id}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print(f"Saved {out}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        summary_table()
    else:
        event_id = sys.argv[1]
        print(pd.Series(summarize(event_id, load(event_id))).to_string())
        plot_event(event_id)
