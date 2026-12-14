"""Run the pipeline on one event and show the result.

Loads data/chains/{event_id}.parquet and data/rates/DGS1MO.csv, runs
run_event, prints snapshot, fit quality and quantiles, and saves a plot of
the density to data/plots/{event_id}_density.png.

Usage (from the repo root; matplotlib is added for this run with `--with`):
  uv run --with matplotlib python scripts/run_one_event.py FOMC_2024-07-31
  # snapshot at a chosen minute (ET), inside the window
  uv run --with matplotlib python scripts/run_one_event.py FOMC_2024-07-31 13:55
  # chains in another folder
  CHAINS_DIR="$HOME/Desktop/option data/chains" \
    uv run --with matplotlib python scripts/run_one_event.py FOMC_2024-07-31
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from oid.data.rates import load_rates
from oid.events.run import run_event

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHAINS_DIR = Path(os.environ.get("CHAINS_DIR", DATA / "chains"))
RATES_FILE = DATA / "rates" / "DGS1MO.csv"
NY = ZoneInfo("America/New_York")


def main() -> None:
    """Run one event, print the result and save the density plot."""
    if len(sys.argv) < 2:
        sys.exit("usage: run_one_event.py EVENT_ID [HH:MM ET]")
    event_id = sys.argv[1]

    events = pd.read_csv(DATA / "events.csv").set_index("event_id")
    if event_id not in events.index:
        sys.exit(f"{event_id} not in data/events.csv")
    ev = events.loc[event_id]

    as_of = None
    if len(sys.argv) > 2:
        hh, mm = (int(x) for x in sys.argv[2].split(":"))
        obs = pd.Timestamp(str(ev["obs_date"])).date()
        as_of = datetime(obs.year, obs.month, obs.day, hh, mm, tzinfo=NY)

    rates = load_rates(RATES_FILE)
    res = run_event(
        event_id,
        CHAINS_DIR,
        rates,
        as_of=as_of,
        expected_expiry=pd.Timestamp(str(ev["expiry_date"])).date(),
    )

    r = -np.log(res.D) / res.T
    print(f"event       {event_id}  ({ev['type']}, overlap={ev['overlap_flag']})")
    print(f"as_of       {res.as_of.astimezone(NY)}")
    print(f"expiry      {res.expiry}")
    print(f"T           {res.T:.6f} y  ({res.T * 365 * 24:.2f} h)")
    print(f"r           {r:.4%}")
    print(f"F           {res.F:.2f}")
    print(
        f"n_quotes    {res.n_quotes}   k quoted [{res.k_min_quoted:.4f}, "
        f"{res.k_max_quoted:.4f}]"
    )
    print(f"k grid      [{res.k_grid[0]:.4f}, {res.k_grid[-1]:.4f}]")
    print(f"svi         {res.svi_params}")
    print(f"rmse iv     {res.svi_rmse_iv:.5f}")
    print(f"g_min       {res.g_min:.3e}")
    print(f"mass        {res.mass_in_grid:.6f}")
    print(f"is_ok       {res.is_ok()}")
    print("\nATM quotes:")
    print(res.atm_quotes.to_string(index=False))

    p = np.array([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    if res.ppf is not None:
        k = res.ppf(p)
        print("\nquantiles (k, % move, SPX level):")
        for pi, ki in zip(p, k, strict=True):
            print(
                f"  {pi:4.2f}  {ki:+.4f}  {np.expm1(ki):+.2%}  {res.F * np.exp(ki):.1f}"
            )

    out = DATA / "plots" / f"{event_id}_density.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(res.k_grid, res.q, lw=1.2)
    ax.axvspan(res.k_min_quoted, res.k_max_quoted, alpha=0.1, label="quoted range")
    ax.set_xlabel("k = ln(K / F)")
    ax.set_ylabel("q(k)")
    ax.set_title(f"{event_id}  as_of {res.as_of.astimezone(NY):%Y-%m-%d %H:%M} ET")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print(f"\nplot saved to {out}")


if __name__ == "__main__":
    main()
