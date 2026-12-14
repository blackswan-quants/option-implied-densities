"""Run the pipeline on every event of data/events.csv and save a summary.

Uses run_events (src/oid/events/run.py). Prints how many events end in each
status and, for the fits that do not pass is_ok, which check fails. The
summary is saved to data/summary_fit.csv.

Usage (from the repo root):
  uv run python scripts/run_all_events.py
  # chains in another folder
  CHAINS_DIR="$HOME/Desktop/option data/chains" uv run python scripts/run_all_events.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from oid.data.rates import load_rates
from oid.events.run import run_events

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHAINS_DIR = Path(os.environ.get("CHAINS_DIR", DATA / "chains"))
RATES_FILE = DATA / "rates" / "DGS1MO.csv"
OUT = DATA / "summary_fit.csv"

# same defaults as DensityResult.is_ok
MAX_RMSE_IV = 0.01
MIN_MASS = 0.999
G_TOL = 1e-8


def main() -> None:
    """Run all events, print the counts and save the summary."""
    events = pd.read_csv(DATA / "events.csv")
    rates = load_rates(RATES_FILE)
    summary, _ = run_events(
        events,
        CHAINS_DIR,
        rates,
        is_ok_kwargs={"max_rmse_iv": MAX_RMSE_IV, "min_mass": MIN_MASS, "g_tol": G_TOL},
    )

    # which check fails (only for fits that ran)
    fitted = summary["status"].isin(["ok", "not_ok"])
    summary["fail_rmse"] = fitted & ~(summary["svi_rmse_iv"] <= MAX_RMSE_IV)
    summary["fail_g"] = fitted & ~(summary["g_min"] >= -G_TOL)
    summary["fail_mass"] = fitted & ~(
        np.abs(summary["mass_in_grid"] - 1) <= 1 - MIN_MASS
    )
    summary.to_csv(OUT, index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_colwidth", 90)
    print("status:")
    print(summary["status"].value_counts().to_string())
    print("\nstatus by type:")
    print(pd.crosstab(summary["type"], summary["status"]).to_string())

    not_ok = summary[summary["status"] == "not_ok"]
    print(f"\nnot_ok: {len(not_ok)} events, failing checks:")
    print(not_ok[["fail_rmse", "fail_g", "fail_mass"]].sum().to_string())

    errors = summary[summary["status"].isin(["data", "fit"])]
    if not errors.empty:
        print("\nerrors:")
        print(errors[["event_id", "status", "reason"]].to_string(index=False))

    print(f"\nsummary saved to {OUT}")


if __name__ == "__main__":
    main()
