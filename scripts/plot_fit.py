"""Plot the SVI and/or mixture fit of one or more events.

For each event it runs run_event and saves a png in data/plots/ with two
panels:
  (a) market implied vols (puts and calls used in the fit) against the
      fitted smile(s), with RMSE and parameters;
  (b) the density q(k) on the grid, with the quoted range, the quotes, the
      forward, the SVI m and, for the mixture, its two weighted components.

--model chooses the fit: svi (default, {event_id}_fit.png), mixture
({event_id}_fit_mixture.png) or both, overlaid ({event_id}_fit_both.png).
--n-components sets the components of the mixture (3 by default, or 2;
with 2 the files end in _mixture2.png / _both2.png).

Events that fail are reported and skipped, the others are still plotted.

Usage (from the repo root; matplotlib is added for this run with `--with`):
  uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21
  # several events
  uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21 \
    CPI_2022-10-13 CPI_2025-06-11
  # every event in data/events.csv
  uv run --with matplotlib python scripts/plot_fit.py all
  # mixture of lognormals (3 components by default), alone or overlaid on SVI
  uv run --with matplotlib python scripts/plot_fit.py --model mixture CPI_2022-10-13
  uv run --with matplotlib python scripts/plot_fit.py --model both FOMC_2022-09-21
  # mixture of 2 lognormals
  uv run --with matplotlib python scripts/plot_fit.py --model both \
    --n-components 2 FOMC_2022-09-21
  # chains in another folder
  CHAINS_DIR="$HOME/Desktop/option data/chains" \
    uv run --with matplotlib python scripts/plot_fit.py FOMC_2022-09-21
"""

import argparse
import os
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
from oid.density.mixture import mixture_implied_w
from oid.density.svi import svi_w
from oid.events.run import run_event
from oid.pricing.iv import implied_vols
from oid.types import DensityResult, MixtureParams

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
# line colour of each model
COLOR = {"svi": "k", "mixture": "tab:orange"}
LABEL = {"svi": "SVI", "mixture": "mixture"}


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


def _model_w(
    res: DensityResult, kk: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Total implied variance of the fitted model on kk."""
    if res.mixture_params is not None:
        return mixture_implied_w(res.mixture_params, kk)
    assert res.svi_params is not None
    return np.maximum(svi_w(res.svi_params, kk), 0.0)


def _params_text(res: DensityResult) -> str:
    """Parameters of the fit, one line per model."""
    if res.mixture_params is not None:
        m = res.mixture_params
        w = " ".join(f"{x:.3f}" for x in m.weights)
        f = " ".join(f"{100 * x:+.2f}" for x in m.log_forwards)
        v = " ".join(f"{100 * x:.0f}" for x in m.vols)
        return f"mix: w=[{w}] jump={100 * m.jump:.2f}%\n     ln(Fi/F)%=[{f}] vol%=[{v}]"
    p = res.svi_params
    assert p is not None
    return (
        f"svi: a={p.a:.3g} b={p.b:.3g} rho={p.rho:.3f} m={p.m:.4f} sigma={p.sigma:.3g}"
    )


def plot_smile(ax: Axes, fits: dict[str, DensityResult], iv: pd.DataFrame) -> None:
    """Panel (a): market vols of puts and calls against the fitted smiles."""
    res = next(iter(fits.values()))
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
    for name, fit in fits.items():
        ax.plot(
            kk,
            100 * np.sqrt(_model_w(fit, kk) / fit.T),
            color=COLOR[name],
            lw=1.4,
            label=LABEL[name],
        )
    ax.axvline(0, color="grey", lw=0.8, ls="--")
    ax.set_xlim(kk[0], kk[-1])
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.set_xlabel("k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    rmse = ", ".join(
        f"{LABEL[name]} {100 * fit.svi_rmse_iv:.2f}" for name, fit in fits.items()
    )
    ax.set_title(f"(a) smile, RMSE (vol points): {rmse}")
    ax.text(
        0.02,
        0.03,
        "\n".join(_params_text(fit) for fit in fits.values()),
        transform=ax.transAxes,
        fontsize=8,
        family="monospace",
    )
    ax.legend(fontsize=8)


def density_xlim(event_id: str, fits: dict[str, DensityResult]) -> tuple[float, float]:
    """X range of panel (b): quoted range plus padding, widened by the ppf.

    The ppf can fail in the far tails (e.g. SVI at p = 0.9999 on
    FOMC_2022-09-21); then only the quoted range is used for that model.
    """
    res = next(iter(fits.values()))
    klo, khi = res.k_min_quoted, res.k_max_quoted
    pad = PAD * (khi - klo)
    xlo, xhi = klo - pad, khi + pad
    for name, fit in fits.items():
        if fit.ppf is None:
            continue
        try:
            qs = fit.ppf(np.array([TAIL_P, 1 - TAIL_P]))
        except (ValueError, RuntimeError) as e:
            print(f"{event_id}: {name} ppf failed ({e}), x range from quotes only")
            continue
        if np.all(np.isfinite(qs)):
            xlo, xhi = min(xlo, float(qs[0])), max(xhi, float(qs[1]))
    return xlo, xhi


def _plot_components(ax: Axes, m: MixtureParams, x: npt.NDArray[np.float64]) -> None:
    """Weighted normal components of the mixture, dashed."""
    for i, (wi, mu, sd) in enumerate(zip(m.weights, m.mus, m.sds, strict=True)):
        q = wi * np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax.plot(
            x,
            q,
            color=COLOR["mixture"],
            lw=0.8,
            ls="--",
            label=f"component {i + 1} (w={wi:.3f})",
        )


def plot_density(
    ax: Axes, event_id: str, fits: dict[str, DensityResult], iv: pd.DataFrame
) -> None:
    """Panel (b): densities with quoted range, quotes, F, SVI m, components."""
    res = next(iter(fits.values()))
    xlim = density_xlim(event_id, fits)
    q_max = 0.0
    for name, fit in fits.items():
        ax.plot(fit.k_grid, fit.q, color=COLOR[name], lw=1.3, label=f"q(k) {name}")
        q_max = max(q_max, float(fit.q.max()))
        if fit.mixture_params is not None:
            _plot_components(ax, fit.mixture_params, np.linspace(*xlim, 1200))
        if fit.svi_params is not None:
            ax.axvline(
                fit.svi_params.m,
                color="tab:purple",
                lw=0.8,
                ls=":",
                label=f"SVI m = {fit.svi_params.m:.4f}",
            )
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
    ax.set_xlim(*xlim)
    ax.set_ylim(bottom=-0.03 * q_max)
    ax.set_xlabel("k = ln(S_T/F)")
    ax.set_ylabel("q(k)")
    title = ", ".join(
        f"{LABEL[name]} mass {fit.mass_in_grid:.5f}"
        + (f" g_min {fit.g_min:.1e}" if name == "svi" else "")
        for name, fit in fits.items()
    )
    ax.set_title(f"(b) density: {title}", fontsize=10)
    ax.legend(fontsize=8)


def plot_event(
    event_id: str, fits: dict[str, DensityResult], iv: pd.DataFrame, suffix: str
) -> Path:
    """Draw both panels and save data/plots/{event_id}_fit{suffix}.png."""
    res = next(iter(fits.values()))
    fwd = res.F

    def to_strike(k: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return fwd * np.exp(k)

    def to_k(strike: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        return np.log(np.maximum(strike, 1e-9) / fwd)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    plot_smile(ax1, fits, iv)
    plot_density(ax2, event_id, fits, iv)
    ax1.secondary_xaxis("top", functions=(to_strike, to_k)).set_xlabel("strike")
    ax2.secondary_xaxis("top", functions=(to_strike, to_k)).set_xlabel("S_T")
    ok = "   ".join(f"is_ok {LABEL[n]}: {f.is_ok()}" for n, f in fits.items())
    fig.suptitle(
        f"{event_id}   as_of {res.as_of.astimezone(NY):%Y-%m-%d %H:%M} ET   "
        f"T = {res.T * 365 * 24:.1f} h   {ok}"
    )
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{event_id}_fit{suffix}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    """Plot the fit of every event given on the command line."""
    parser = argparse.ArgumentParser(description="Plot SVI / mixture fits.")
    parser.add_argument("events", nargs="+", help="EVENT_ID ... or all")
    parser.add_argument(
        "--model",
        choices=["svi", "mixture", "both"],
        default="svi",
        help="fit to plot (default svi); both overlays SVI and mixture",
    )
    parser.add_argument(
        "--n-components",
        type=int,
        choices=[2, 3],
        default=3,
        help="components of the mixture (default 3)",
    )
    args = parser.parse_args()
    mix_kwargs = {"n_components": args.n_components}
    models = ["svi", "mixture"] if args.model == "both" else [args.model]
    suffix = "" if args.model == "svi" else f"_{args.model}"
    if args.model != "svi" and args.n_components == 2:
        suffix += "2"

    events = pd.read_csv(DATA / "events.csv").set_index("event_id")
    ids = list(events.index) if args.events == ["all"] else args.events
    rates = load_rates(RATES_FILE)

    n_ok = 0
    for event_id in ids:
        if event_id not in events.index:
            print(f"{event_id}: not in data/events.csv, skipped")
            continue
        expiry = pd.Timestamp(str(events.loc[event_id, "expiry_date"])).date()
        fits: dict[str, DensityResult] = {}
        for name in models:
            try:
                fits[name] = run_event(
                    event_id,
                    CHAINS_DIR,
                    rates,
                    expected_expiry=expiry,
                    model=name,
                    **(mix_kwargs if name == "mixture" else {}),
                )
            except Exception as e:  # report and go on with the other fits
                print(f"{event_id}: {name}: {type(e).__name__}: {e}")
        if not fits:
            continue
        try:
            iv = market_vols(event_id, next(iter(fits.values())))
        except Exception as e:  # report and go on with the other events
            print(f"{event_id}: {type(e).__name__}: {e}")
            continue
        out = plot_event(event_id, fits, iv, suffix)
        n_ok += 1
        rmse = ", ".join(f"{n} {f.svi_rmse_iv:.4f}" for n, f in fits.items())
        print(f"{event_id}: rmse {rmse}, saved {out}")
    print(f"\n{n_ok}/{len(ids)} plots in {OUT_DIR}")


if __name__ == "__main__":
    main()
