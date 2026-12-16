"""Run the pipeline on every event of data/events.csv and save a summary.

Uses run_events (src/oid/events/run.py). Prints how many events end in each
status and, for the fits that do not pass is_ok, which check fails. The
summary is saved to data/summary_fit.csv.

With --model mixture a mixture of lognormals (3 components by default,
--n-components 2 for two) is fitted instead of SVI; the summary, with the
mixture parameters added (mix_w{i}, mix_f{i} = ln(F_i / F), mix_vol{i} for
each component, ordered by forward, and mix_jump), is saved to
data/summary_fit_mixture.csv (data/summary_fit_mixture2.csv with two).

Usage (from the repo root):
  uv run python scripts/run_all_events.py
  uv run python scripts/run_all_events.py --model mixture
  uv run python scripts/run_all_events.py --model mixture --n-components 2
  # chains in another folder
  CHAINS_DIR="$HOME/Desktop/option data/chains" uv run python scripts/run_all_events.py
"""

import argparse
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

# same defaults as DensityResult.is_ok
MAX_RMSE_IV = 0.01
MIN_MASS = 0.999
G_TOL = 1e-8


def main() -> None:
    """Run all events, print the counts and save the summary."""
    parser = argparse.ArgumentParser(description="Run the pipeline on all events.")
    parser.add_argument("--model", choices=["svi", "mixture"], default="svi")
    parser.add_argument("--n-components", type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    model = args.model
    extra = {"n_components": args.n_components} if model == "mixture" else {}
    # summary_fit.csv, summary_fit_mixture.csv (3 components), ..._mixture2.csv
    name = (
        "" if model == "svi" else "_mixture" + ("2" if args.n_components == 2 else "")
    )
    out = DATA / f"summary_fit{name}.csv"

    events = pd.read_csv(DATA / "events.csv")
    rates = load_rates(RATES_FILE)
    summary, results = run_events(
        events,
        CHAINS_DIR,
        rates,
        is_ok_kwargs={"max_rmse_iv": MAX_RMSE_IV, "min_mass": MIN_MASS, "g_tol": G_TOL},
        model=model,
        **extra,
    )

    # which check fails (only for fits that ran); g only exists for SVI
    fitted = summary["status"].isin(["ok", "not_ok"])
    summary["fail_rmse"] = fitted & ~(summary["svi_rmse_iv"] <= MAX_RMSE_IV)
    summary["fail_g"] = (
        fitted & ~(summary["g_min"] >= -G_TOL) if model == "svi" else False
    )
    summary["fail_mass"] = fitted & ~(
        np.abs(summary["mass_in_grid"] - 1) <= 1 - MIN_MASS
    )
    if model == "mixture":
        # mixture parameters: weight, ln(F_i / F) and annual vol of each
        # component, and the jump between the two heaviest
        n = args.n_components
        cols = (
            [f"mix_w{i + 1}" for i in range(n)]
            + [f"mix_f{i + 1}" for i in range(n)]
            + [f"mix_vol{i + 1}" for i in range(n)]
            + ["mix_jump"]
        )
        rows = {
            e: [*m.weights, *m.log_forwards, *m.vols, m.jump]
            for e, r in results.items()
            if (m := r.mixture_params) is not None
        }
        mix = pd.DataFrame.from_dict(rows, orient="index", columns=cols)
        summary = summary.join(mix, on="event_id")
    summary.to_csv(out, index=False)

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

    print(f"\nsummary saved to {out}")


if __name__ == "__main__":
    main()
