"""
Plot the data-efficiency / noise sweep written by src.experiments.sweep_metrics.

One figure, sweep.png: rows = error vs M (at sigma_ref) and error vs sigma (at M_ref),
columns = evaluation tip loads P. Data-driven models (bb, hybrid) are drawn as mean +- std
over seeds; the physics-only PINN does not use data, so it is a horizontal band.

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

STYLE = Path(__file__).resolve().parents[2] / "assets" / "figstyle.mplstyle"
if STYLE.exists():
    plt.style.use(STYLE)

LABELS = {"bb": "BB (data)", "hybrid": "hybrid PINN (data + physics)", "pinn": "PINN (physics only)"}


def _mean_std(values):
    return float(np.mean(values)), float(np.std(values))


def main():
    ap = argparse.ArgumentParser(description="Plot sweep metrics.")
    ap.add_argument("--csv", default="data/outputs/sweep/metrics.csv")
    ap.add_argument("--out", default=None, help="output directory (default: next to the CSV)")
    args = ap.parse_args()

    csv_path = Path(args.csv)
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    cfg = json.loads(csv_path.with_suffix(".json").read_text())
    out = Path(args.out) if args.out else csv_path.parent
    out.mkdir(parents=True, exist_ok=True)

    Ps = sorted({float(r["P"]) for r in rows})
    sweeps = [("M", "sigma", cfg["sigma_ref"], f"samples per load case M  (sigma = {cfg['sigma_ref']})"),
              ("sigma", "M", cfg["M_ref"], f"label noise sigma  (M = {cfg['M_ref']})")]
    fig, axs = plt.subplots(2, len(Ps), figsize=(3.4 * len(Ps), 6.2), sharey=True, squeeze=False,
                            constrained_layout=True)

    for j, P in enumerate(Ps):
        at_P = [r for r in rows if float(r["P"]) == P]
        pinn_mean, pinn_std = _mean_std([float(r["rel_L2"]) for r in at_P if r["model"] == "pinn"])
        beyond = not cfg["P_low"] <= P <= cfg["P_high"]
        for i, (var, fixed, ref, xlabel) in enumerate(sweeps):
            ax = axs[i, j]
            for model in ("bb", "hybrid"):
                groups = defaultdict(list)
                for r in at_P:
                    if r["model"] == model and float(r[fixed]) == float(ref):
                        groups[float(r[var])].append(float(r["rel_L2"]))
                xs = sorted(groups)
                stats = np.array([_mean_std(groups[v]) for v in xs])
                line, = ax.plot(xs, stats[:, 0], marker="o", label=LABELS[model])
                ax.fill_between(xs, stats[:, 0] - stats[:, 1], stats[:, 0] + stats[:, 1],
                                color=line.get_color(), alpha=0.2)
            ax.axhline(pinn_mean, color="k", ls="--", lw=1.5, label=LABELS["pinn"])
            ax.axhspan(pinn_mean - pinn_std, pinn_mean + pinn_std, color="k", alpha=0.1)
            ax.set_yscale("log")
            if var == "M":
                ax.set_xscale("log")
                ax.set_xticks(xs, [f"{v:g}" for v in xs], minor=False)
                ax.minorticks_off()
            if i == 0:
                ax.set_title(f"P = {P:g}" + ("  (beyond data)" if beyond else ""))
            if j == 0:
                ax.set_ylabel("relative L2 error")
            ax.set_xlabel(xlabel if j == len(Ps) // 2 else "")
    axs[0, 0].legend(loc="best", fontsize=9)
    fig.suptitle(f"Data in P = [{cfg['P_low']:g}, {cfg['P_high']:g}], physics in "
                 f"P = [{cfg['P_range'][0]:g}, {cfg['P_range'][1]:g}]  ({len(cfg['seeds'])} seeds)")
    fig.savefig(out / "sweep.png")
    print(f"[plot] wrote {out / 'sweep.png'}")


if __name__ == "__main__":
    main()
