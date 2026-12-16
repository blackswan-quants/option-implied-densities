"""Plot the SVI fit of one or more events.

For each event it runs run_event and saves data/plots/{event_id}_fit.png with
two panels:
  (a) market implied vols (puts and calls used in the fit) against the SVI
      smile, with RMSE and SVI parameters;
  (b) the density q(k) on the grid, with the quoted range, the quotes, the
      forward and the SVI m.

Events that fail are reported and skipped, the others are still plotted.

Usage (from the repo root; matplotlib is added for this run with `--with`):
  uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21
  # several events
  uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21 \
    CPI_2022-10-13 CPI_2025-06-11
  # every event in data/events.csv
  uv run --with matplotlib python scripts/plot_fit.py all
  # chains in another folder
  CHAINS_DIR="$HOME/Desktop/option data/chains" \
    uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21
"""

import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes

from oid.data.chain import clean_chain
from oid.data.databento import load_event_chain
from oid.data.rates import load_rates
from oid.density.svi import svi_w
from oid.events.run import run_event
from oid.pricing.iv import implied_vols
from oid.types import DensityResult

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHAINS_DIR = Path(os.environ.get("CHAINS_DIR", DATA / "chains"))
RATES_FILE = DATA / "rates" / "DGS1MO.csv"
OUT_DIR = DATA / "plots"
NY = ZoneInfo("America/New_York")

# share of the quoted k range added on each side of the plots
PAD = 0.15
# tail probability used to widen the density panel with the ppf
TAIL_P = 1e-4


def market_vols(event_id: str, res: DensityResult) -> pd.DataFrame:
    """Market implied vols of the quotes in the snapshot used by run_event.

    Parameters
    ----------
    event_id : str
        Event identifier, as in data/events.csv.
    res : DensityResult
        Result of run_event for the same event.

    Returns
    -------
    pd.DataFrame
        Output of implied_vols (strike, k, option_type, mid, iv, w, weight),
        rows with non finite w or weight removed.
    """
    snap = load_event_chain(event_id, CHAINS_DIR, res.as_of)
    r = -np.log(res.D) / res.T
    iv = implied_vols(clean_chain(snap.chain), res.F, r, res.T)
    keep = np.isfinite(iv["w"].to_numpy()) & np.isfinite(iv["weight"].to_numpy())
    return iv.loc[keep]


def plot_smile(ax: Axes, res: DensityResult, iv: pd.DataFrame) -> None:
    """Panel (a): market vols of puts and calls against the SVI smile."""
    p = res.svi_params
    klo, khi = res.k_min_quoted, res.k_max_quoted
    pad = PAD * (khi - klo)
    kk = np.linspace(klo - pad, khi + pad, 600)
    for opt, color, name in (("P", "tab:red", "put"), ("C", "tab:blue", "call")):
        sel = iv["option_type"] == opt
        ax.scatter(
            iv.loc[sel, "k"],
            100 * iv.loc[sel, "iv"],
            s=14,
            color=color,
            alpha=0.7,
            label=f"market {name} ({int(sel.sum())})",
        )
    w = np.maximum(svi_w(p, kk), 0.0)
    ax.plot(kk, 100 * np.sqrt(w / res.T), "k", lw=1.4, label="SVI")
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlim(kk[0], kk[-1])
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(f"(a) smile, RMSE {100 * res.svi_rmse_iv:.2f} vol points")
    ax.text(
        0.02,
        0.03,
        f"a={p.a:.3g} b={p.b:.3g} rho={p.rho:.3f}\nm={p.m:.4f} sigma={p.sigma:.3g}",
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
    )
    ax.legend(fontsize=8)


def density_xlim(event_id: str, res: DensityResult) -> tuple[float, float]:
    """X range of panel (b): quoted range plus padding, widened by the ppf.

    The ppf can fail in the far tails (e.g. at p = 0.9999 on
    FOMC_2022-09-21); then only the quoted range is used.
    """
    klo, khi = res.k_min_quoted, res.k_max_quoted
    pad = PAD * (khi - klo)
    xlo, xhi = klo - pad, khi + pad
    if res.ppf is not None:
        try:
            qs = res.ppf(np.array([TAIL_P, 1 - TAIL_P]))
        except (ValueError, RuntimeError) as e:
            print(f"{event_id}: ppf failed ({e}), x range from quotes only")
        else:
            if np.all(np.isfinite(qs)):
                xlo, xhi = min(xlo, float(qs[0])), max(xhi, float(qs[1]))
    return xlo, xhi


def plot_density(ax: Axes, event_id: str, res: DensityResult, iv: pd.DataFrame) -> None:
    """Panel (b): density on the grid with quoted range, quotes, F and m."""
    p = res.svi_params
    ax.plot(res.k_grid, res.q, "k", lw=1.3, label="q(k)")
    ax.axvspan(
        res.k_min_quoted,
        res.k_max_quoted,
        color="tab:green",
        alpha=0.08,
        label="quoted range",
    )
    ax.plot(
        iv["k"],
        np.zeros(len(iv)),
        "|",
        color="tab:green",
        ms=12,
        label=f"quotes ({res.n_quotes})",
    )
    ax.axvline(0, color="grey", lw=0.8, ls="--", label=f"forward {res.F:.1f}")
    ax.axvline(p.m, color="tab:purple", lw=0.8, ls=":", label=f"SVI m = {p.m:.4f}")
    ax.set_xlim(*density_xlim(event_id, res))
    ax.set_ylim(bottom=-0.03 * float(res.q.max()))
    ax.set_xlabel("k = ln(S_T/F)")
    ax.set_ylabel("q(k)")
    ax.set_title(f"(b) density, mass {res.mass_in_grid:.5f}, g_min {res.g_min:.1e}")
    ax.legend(fontsize=8)


def plot_event(event_id: str, res: DensityResult, iv: pd.DataFrame) -> Path:
    """Draw both panels and save data/plots/{event_id}_fit.png."""
    fwd = res.F

    def to_strike(k: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return fwd * np.exp(k)

    def to_k(strike: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.log(np.maximum(strike, 1e-9) / fwd)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    plot_smile(ax1, res, iv)
    plot_density(ax2, event_id, res, iv)
    ax1.secondary_xaxis("top", functions=(to_strike, to_k)).set_xlabel("strike")
    ax2.secondary_xaxis("top", functions=(to_strike, to_k)).set_xlabel("S_T")
    fig.suptitle(
        f"{event_id}   as_of {res.as_of.astimezone(NY):%Y-%m-%d %H:%M} ET   "
        f"T = {res.T * 365 * 24:.1f} h   is_ok: {res.is_ok()}"
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{event_id}_fit.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    """Plot the fit of every event given on the command line."""
    if len(sys.argv) < 2:
        sys.exit("usage: plot_fit.py EVENT_ID [EVENT_ID ...] | all")

    events = pd.read_csv(DATA / "events.csv").set_index("event_id")
    ids = list(events.index) if sys.argv[1:] == ["all"] else sys.argv[1:]
    rates = load_rates(RATES_FILE)

    n_ok = 0
    for event_id in ids:
        if event_id not in events.index:
            print(f"{event_id}: not in data/events.csv, skipped")
            continue
        expiry = pd.Timestamp(str(events.loc[event_id, "expiry_date"])).date()
        try:
            res = run_event(event_id, CHAINS_DIR, rates, expected_expiry=expiry)
            iv = market_vols(event_id, res)
        except Exception as e:  # report and go on with the other events
            print(f"{event_id}: {type(e).__name__}: {e}")
            continue
        out = plot_event(event_id, res, iv)
        n_ok += 1
        print(f"{event_id}: rmse {res.svi_rmse_iv:.4f}, saved {out}")
    print(f"\n{n_ok}/{len(ids)} plots in {OUT_DIR}")


if __name__ == "__main__":
    main()
