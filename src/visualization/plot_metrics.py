"""
Plot the data-efficiency / noise sweep written by src.experiments.sweep_metrics.

One figure, sweep.png: rows = error vs M (at sigma_ref) and error vs sigma (at M_ref),
columns = evaluation tip loads P. Data-driven models (bb, hybrid) are drawn as the median
over seeds with a min-max band; the physics-only PINN does not use data, so it is a
horizontal band.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

from src.visualization.style import MODELS, use_style

use_style()


def seed_spread(values):
    """(median, min, max) over seeds. Errors are skewed and few (5 seeds): mean - std can be
    negative, which a log axis draws as an error bar down to zero."""
    return float(np.median(values)), float(np.min(values)), float(np.max(values))


def plot_sweep(csv_path, out):
    """Write <out>/sweep.png and return the figure."""
    csv_path, out = Path(csv_path), Path(out)
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    cfg = json.loads(csv_path.with_suffix(".json").read_text())
    out.mkdir(parents=True, exist_ok=True)

    Ps = sorted({float(r["P"]) for r in rows})
    sweeps = [("M", "sigma", cfg["sigma_ref"], f"samples per load case M  (sigma = {cfg['sigma_ref']:g})"),
              ("sigma", "M", cfg["M_ref"], f"label noise sigma  (M = {cfg['M_ref']})")]
    fig, axs = plt.subplots(2, len(Ps), figsize=(3.4 * len(Ps), 6.4), sharey=True, squeeze=False,
                            constrained_layout=True)

    for j, P in enumerate(Ps):
        at_P = [r for r in rows if float(r["P"]) == P]
        pinn_med, pinn_lo, pinn_hi = seed_spread([float(r["rel_L2"]) for r in at_P if r["model"] == "pinn"])
        beyond = not cfg["P_low"] <= P <= cfg["P_high"]
        for i, (var, fixed, ref, xlabel) in enumerate(sweeps):
            ax = axs[i, j]
            for model in ("bb", "hybrid"):
                groups = defaultdict(list)
                for r in at_P:
                    if r["model"] == model and float(r[fixed]) == float(ref):
                        groups[float(r[var])].append(float(r["rel_L2"]))
                xs = sorted(groups)
                med, lo, hi = np.array([seed_spread(groups[v]) for v in xs]).T
                color = MODELS[model]["color"]
                ax.plot(xs, med, marker="o", color=color, label=MODELS[model]["label"])
                ax.fill_between(xs, lo, hi, color=color, alpha=0.2)
            pinn_c = MODELS["pinn"]["color"]
            ax.axhline(pinn_med, color=pinn_c, ls="--", lw=2.0, label=MODELS["pinn"]["label"])
            ax.axhspan(pinn_lo, pinn_hi, color=pinn_c, alpha=0.12)
            ax.set_yscale("log")
            if var == "M":
                ax.set_xscale("log")
                ax.set_xticks(xs, [f"{v:g}" for v in xs], minor=False)
                ax.minorticks_off()
            if i == 0:
                ax.set_title(f"P = {P:g}" + ("  (beyond data)" if beyond else ""))
            if j == 0:
                ax.set_ylabel("relative L2 error")
            ax.set_xlabel(xlabel, fontsize=9)
    fig.legend(handles=axs[0, 0].get_lines(), ncol=3, loc="outside lower center")
    fig.suptitle(f"Data in P = [{cfg['P_low']:g}, {cfg['P_high']:g}], physics in "
                 f"P = [{cfg['P_range'][0]:g}, {cfg['P_range'][1]:g}];  "
                 f"median and min-max over {len(cfg['seeds'])} seeds")
    fig.savefig(out / "sweep.png")
    print(f"[plot] wrote {out / 'sweep.png'}")
    return fig


def main():
    ap = argparse.ArgumentParser(description="Plot sweep metrics.")
    ap.add_argument("--csv", default="data/outputs/sweep/metrics.csv")
    ap.add_argument("--out", default=None, help="output directory (default: next to the CSV)")
    args = ap.parse_args()
    plt.close(plot_sweep(args.csv, args.out or Path(args.csv).parent))


if __name__ == "__main__":
    main()
