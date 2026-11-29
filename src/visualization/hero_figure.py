"""
Hero figure: FEM reference vs the trained models, built only from what the runs logged.

Panels:
- one prediction panel per run directory; the title states the tip load P and whether it
  lies inside or beyond the data range the surrogates were trained on;
- the relative error of each model's snapshots against FEM during training (comparable
  across models, unlike raw losses); each legend shows the loss the model minimised;
- optionally, a sweep summary (median and min-max over seeds at the sweep's reference M and sigma),
  shown only when the sweep was run for the same case.

A run directory holds fem_<case>.csv and any of pinn_<case>_trainlog.npz,
hybrid_<case>_trainlog.npz, bb_trainlog.npz.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt

from src.core import relative_l2
from src.visualization.plot_metrics import seed_spread
from src.visualization.style import MODELS, use_style

use_style()
ORDER = ("pinn", "hybrid", "bb")
EPOCH_LABEL = "epoch  (BB: one pass over the data; PINNs: one full-batch step)"


def short(model: str) -> str:
    """'PINN', 'hybrid PINN', 'BB' -- the label without its description."""
    return MODELS[model]["label"].split(" (")[0]


def loss_formula(names, w_bc=None, w_data=None) -> str:
    """Mathtext for the loss a model minimised, from its logged term names and weights."""
    L = lambda s: rf"\mathcal{{L}}_{{\mathrm{{{s}}}}}"
    w = lambda v: "" if v is None or v == 1.0 else f"{v:g}\\,"
    terms = []
    if "pde" in names:
        terms.append(L("PDE"))
    if any(n.startswith("bc_") for n in names):
        terms.append(w(w_bc) + L("BC"))
    if "interface" in names:
        terms.append(w(w_bc) + L("[[N]]"))
    if "data" in names:
        terms.append(w(w_data) + L("data"))
    return "$" + " + ".join(terms) + "$"


def panel_title(P, data_range) -> str:
    """'P = 1.2, beyond data range [0.2, 1]' (or just 'P = ...' without surrogate data)."""
    if P is None or not math.isfinite(P):
        return "prediction"
    title = f"P = {P:g}"
    if data_range is None:
        return title
    lo, hi = data_range
    where = "inside" if lo <= P <= hi else "beyond"
    return f"{title}, {where} data range [{lo:g}, {hi:g}]"


def load_run(run_dir, case, models=None):
    """FEM reference and training logs in `run_dir`: of `models` (each must exist), or of every
    model found. Naming them keeps stale logs left by another config out of the figure."""
    run = Path(run_dir)
    fem = np.loadtxt(run / f"fem_{case}.csv", delimiter=",", skiprows=1)
    logs = {}
    for m in (m for m in ORDER if models is None or m in models):
        path = run / ("bb_trainlog.npz" if m == "bb" else f"{m}_{case}_trainlog.npz")
        if path.exists():
            logs[m] = dict(np.load(path))
        elif models is not None:
            raise FileNotFoundError(f"no {m} training log in {run}: {path.name}")
    if not logs:
        raise FileNotFoundError(f"no model training logs in {run}")
    Ps = {float(log["P"]) for log in logs.values() if np.isfinite(log["P"])}
    if len(Ps) > 1:
        raise ValueError(f"models in {run} were evaluated at different tip loads {sorted(Ps)}")
    ranges = [tuple(log["data_P_range"]) for log in logs.values() if "data_P_range" in log]
    return dict(x=fem[:, 0], u=fem[:, 1], logs=logs,
                P=Ps.pop() if Ps else None, data_range=ranges[0] if ranges else None)


def _plot_prediction(ax, run):
    ax.plot(run["x"], run["u"], color=MODELS["fem"]["color"], lw=2.8, alpha=0.85,
            label=MODELS["fem"]["label"])
    for k, (m, log) in enumerate(run["logs"].items()):
        u = log["snaps"][-1]
        err = relative_l2(log["x"], u, run["x"], run["u"])
        ax.plot(log["x"], u, ls="none", marker="o", ms=4, mfc="white", mec=MODELS[m]["color"],
                mew=1.2, markevery=(8 * k, 24), label=f"{MODELS[m]['label']}, rel. L2 = {err:.1e}")
    ax.set(xlabel="x", ylabel="u(x)", title=panel_title(run["P"], run["data_range"]))
    ax.legend(fontsize=9)


def error_curves(run):
    """Per model: (snapshot epochs, relative L2 error of each snapshot vs FEM, legend label
    'model: minimised loss')."""
    curves = {}
    for m, log in run["logs"].items():
        errs = np.array([relative_l2(log["x"], s, run["x"], run["u"]) for s in log["snaps"]])
        w_bc = float(log["w_bc"]) if "w_bc" in log else None
        w_data = float(log["w_data"]) if "w_data" in log else None
        label = f"{short(m)}: {loss_formula(list(log['loss_names']), w_bc, w_data)}"
        curves[m] = (np.asarray(log["snaps_epochs"]), errs, label)
    return curves


def _plot_training(ax, run):
    for m, (epochs, errs, label) in error_curves(run).items():
        ax.plot(epochs, errs, color=MODELS[m]["color"], label=label)
    ax.set_yscale("log")
    ax.set(xlabel=EPOCH_LABEL, ylabel="relative L2 error",
           title="error during training" + (f" (P = {run['P']:g})" if run["P"] is not None else ""))
    ax.legend(fontsize=9, title="model: minimised loss", title_fontsize=9)


def _load_sweep(metrics_csv, case):
    path = Path(metrics_csv)
    cfg = json.loads(path.with_suffix(".json").read_text())
    if cfg.get("case") != case:
        print(f"[hero_figure] sweep is for case {cfg.get('case')!r}, not {case!r}: panel skipped")
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    at_ref = [r for r in rows if r["model"] == "pinn" or
              (float(r["M"]) == cfg["M_ref"] and float(r["sigma"]) == cfg["sigma_ref"])]
    return at_ref, cfg


def _plot_sweep(ax, rows, cfg):
    Ps = sorted({float(r["P"]) for r in rows})
    idx = np.arange(len(Ps))
    for i, P in enumerate(Ps):
        if not cfg["P_low"] <= P <= cfg["P_high"]:
            ax.axvspan(i - 0.5, i + 0.5, color="0.92", zorder=0)
    width = 0.8 / len(ORDER)
    for k, m in enumerate(ORDER):
        vals = [[float(r["rel_L2"]) for r in rows if r["model"] == m and float(r["P"]) == P] for P in Ps]
        if not any(vals):
            continue
        med, lo, hi = np.array([seed_spread(v) if v else (np.nan,) * 3 for v in vals]).T
        yerr = [list(med - lo), list(hi - med)]        # lists: a 2xN array warns in mpl 3.10 when N = 1
        ax.bar(idx + (k - 1) * width, med, width, yerr=yerr, capsize=3, color=MODELS[m]["color"],
               edgecolor="white", linewidth=1.0, label=short(m))
    ax.set_xticks(idx, [f"{P:g}" for P in Ps])
    ax.set_yscale("log")
    ax.set(xlabel="tip load P  (grey: beyond data range)", ylabel="relative L2 error",
           title=f"sweep (M = {cfg['M_ref']}, sigma = {cfg['sigma_ref']:g}): median, min-max of "
                 f"{len(cfg['seeds'])} seeds")
    ax.legend(fontsize=9)


def make_hero(runs, case, metrics_csv=None, title=None, out=None, models=None):
    """Build the figure for run directories `runs` (first one drives the training panel)."""
    loaded = [load_run(r, case, models) for r in runs]
    sweep = _load_sweep(metrics_csv, case) if metrics_csv else None
    n = len(loaded) + 1 + (sweep is not None)
    fig, axs = plt.subplots(math.ceil(n / 2), 2, figsize=(12.4, 4.4 * math.ceil(n / 2)),
                            constrained_layout=True, squeeze=False)
    axes = axs.ravel()
    for ax, run in zip(axes, loaded):
        _plot_prediction(ax, run)
    _plot_training(axes[len(loaded)], loaded[0])
    if sweep:
        _plot_sweep(axes[len(loaded) + 1], *sweep)
    for ax in axes[n:]:
        ax.axis("off")

    if title is None:
        logs = loaded[0]["logs"]
        parts = [case.replace("_", " ")]          # cmr10 draws '_' as an accent
        if loaded[0]["data_range"]:
            parts.append("data: P in [{:g}, {:g}]".format(*loaded[0]["data_range"]))
        physics = [log["P_range"] for log in logs.values() if "P_range" in log]
        if physics:
            parts.append("physics: P in [{:g}, {:g}]".format(*physics[0]))
        title = ";  ".join(parts)
    fig.suptitle(title)
    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out.with_suffix(".png"))
        fig.savefig(out.with_suffix(".svg"))
        print(f"[hero_figure] saved {out.with_suffix('.png')} and .svg")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", nargs="+", required=True, help="run directories (one prediction panel each)")
    ap.add_argument("--case", required=True)
    ap.add_argument("--metrics-csv", default=None, help="sweep metrics.csv (panel only if same case)")
    ap.add_argument("--models", nargs="+", choices=ORDER, default=None,
                    help="models to plot, each must have a log (default: every log found)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default=None, help="output path without suffix (default: <first run>/hero)")
    args = ap.parse_args()
    fig = make_hero(args.run, args.case, args.metrics_csv, args.title,
                    args.out or Path(args.run[0]) / "hero", args.models)
    plt.close(fig)


if __name__ == "__main__":
    main()
