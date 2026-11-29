"""
Training-dynamics animation (README banner) for one run directory.

Each frame is an epoch at which some model logged a snapshot. Top: each model's latest
snapshot at or before that epoch against the FEM reference (a model that finished training
earlier holds its final state). Bottom: relative L2 error vs FEM up to that epoch, each
legend stating the loss the model minimised -- the curves of the hero figure's training panel.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from src.visualization.hero_figure import EPOCH_LABEL, error_curves, load_run, panel_title
from src.visualization.style import MODELS, use_style

use_style()


def frame_epochs(logs, stride: int = 1) -> np.ndarray:
    """Sorted union of all snapshot epochs, every `stride`-th one, always ending at the last."""
    epochs = np.unique(np.concatenate([np.asarray(log["snaps_epochs"]) for log in logs.values()]))
    return np.unique(np.r_[epochs[::stride], epochs[-1]])


def latest_snapshot(snaps_epochs, epoch):
    """Index of the last snapshot taken at or before `epoch` (None if there is none yet)."""
    i = int(np.searchsorted(snaps_epochs, epoch, side="right")) - 1
    return None if i < 0 else i


def animate(run_dir, case, out, fps: int = 8, stride: int = 1, dpi: int = 100,
            keep_figure: bool = False):
    """Write <out>.gif; returns (figure or None, gif path)."""
    run = load_run(run_dir, case)
    curves = error_curves(run)
    frames = frame_epochs(run["logs"], stride)

    fig, (ax_u, ax_e) = plt.subplots(2, 1, figsize=(7.2, 6.4), constrained_layout=True)
    title = case.replace("_", " ")                      # cmr10 draws '_' as an accent
    if run["P"] is not None:
        title += ";  " + panel_title(run["P"], run["data_range"])

    ax_u.plot(run["x"], run["u"], color=MODELS["fem"]["color"], lw=2.8, alpha=0.85,
              label=MODELS["fem"]["label"])
    lo, hi = run["u"].min(), run["u"].max()
    pad = 0.25 * (hi - lo) or 0.1
    ax_u.set(xlabel="x", ylabel="u(x)", ylim=(lo - pad, hi + pad))
    ax_e.set(xlabel=EPOCH_LABEL, ylabel="relative L2 error", yscale="log", xlim=(0, 1.03 * frames[-1]))
    all_errs = np.concatenate([errs for _, errs, _ in curves.values()])
    ax_e.set_ylim(all_errs.min() / 2, all_errs.max() * 2)

    pred, err, tip = {}, {}, {}
    for k, m in enumerate(curves):
        c = MODELS[m]["color"]
        pred[m], = ax_u.plot([], [], ls="none", marker="o", ms=4, mfc="white", mec=c, mew=1.2,
                             markevery=(8 * k, 24), label=MODELS[m]["label"])
        err[m], = ax_e.plot([], [], color=c, label=curves[m][2])
        tip[m], = ax_e.plot([], [], "o", ms=8, mfc=c, mec="white", mew=1.5)
    fig.legend(handles=ax_u.get_lines(), ncol=2, fontsize=9, loc="outside upper center")  # never covers u
    ax_e.legend(fontsize=9, title="model: minimised loss", title_fontsize=9)

    def update(i):
        epoch = frames[i]
        for m, (epochs, errs, _) in curves.items():
            j = latest_snapshot(epochs, epoch)
            if j is None:
                continue
            pred[m].set_data(run["logs"][m]["x"], run["logs"][m]["snaps"][j])
            err[m].set_data(epochs[:j + 1], errs[:j + 1])
            tip[m].set_data([epochs[j]], [errs[j]])
        ax_u.set_title(f"{title};  epoch {epoch}")

    out = Path(out).with_suffix(".gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=len(frames)).save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    print(f"[animate_joint] saved {out} ({len(frames)} frames)")
    if keep_figure:
        return fig, out
    plt.close(fig)
    return None, out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="run directory (fem_<case>.csv + training logs)")
    ap.add_argument("--case", required=True)
    ap.add_argument("--out", default=None, help="output path without suffix (default: <run>/anim)")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1, help="use every k-th frame epoch")
    ap.add_argument("--dpi", type=int, default=100)
    args = ap.parse_args()
    animate(args.run, args.case, args.out or Path(args.run) / "anim", args.fps, args.stride, args.dpi)


if __name__ == "__main__":
    main()
