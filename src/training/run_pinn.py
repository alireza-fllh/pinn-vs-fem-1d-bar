"""
Command-line interface for Physics-Informed Neural Network training.

Provides a comprehensive CLI for PINN training with flexible boundary conditions,
normalization options, and training snapshot logging for analysis.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.core import CASES, PINNConfig, PINNTrainer, get_case
from src.training.cli import add_bc_args, bcs_from_args


def main():
    """
    Command-line interface for PINN training execution.

    Supports comprehensive training configuration including boundary conditions,
    normalization options, and automatic snapshot logging. Saves both final
    predictions and training history for analysis and visualization.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="body_force")
    ap.add_argument("--epochs", type=int, default=10000)
    ap.add_argument("--w_bc", type=float, default=50.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-col", type=int, default=200, help="number of collocation points")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snap-every", type=int, default=5, help="save a prediction every k epochs")

    add_bc_args(ap)

    # normalization flags
    ap.add_argument("--normalize_x", action="store_true"); ap.set_defaults(normalize_x=True)
    ap.add_argument("--no-normalize_x", dest="normalize_x", action="store_false")
    ap.add_argument("--normalize_u", action="store_true"); ap.set_defaults(normalize_u=True)
    ap.add_argument("--no-normalize_u", dest="normalize_u", action="store_false")

    ap.add_argument("--out", type=str, default="data/outputs")
    args = ap.parse_args()

    case = get_case(args.case)
    bc_left, bc_right = bcs_from_args(args, case)
    print(f"[PINN] BCs: left={bc_left} | right={bc_right}")

    cfg = PINNConfig(
        width=args.width, depth=args.depth, n_collocations=args.n_col, w_bc=args.w_bc,
        epochs=args.epochs, lr=args.lr, seed=args.seed,
        normalize_x=args.normalize_x, normalize_u=args.normalize_u,
    )
    trainer = PINNTrainer(cfg, case, bc_left=bc_left, bc_right=bc_right)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    losses = []
    snapshots = []     # list of arrays u(x) over time
    snap_epochs = []   # matching epoch numbers

    # fixed grid for visualization
    x_plot = np.linspace(0.0, case.L, 401).astype(np.float32)
    x_plot_t = torch.from_numpy(x_plot[:, None])


    for ep in range(cfg.epochs):
        terms = trainer.step()
        losses.append(list(terms.values()))
        tot = terms["total"]

        if (ep + 1) % args.snap_every == 0:
            with torch.no_grad():
                u = trainer.u(x_plot_t).numpy().squeeze()
            snapshots.append(u)
            snap_epochs.append(ep + 1)
            print(f"[PINN] snapshot @ epoch {ep+1}: total={tot:.3e}")

    # a) regular final predictions
    np.savez(outdir / f"pinn_{args.case}.npz",
            x=x_plot, u=snapshots[-1] if snapshots else np.array([]),
            losses=np.array(losses, dtype=np.float32), loss_names=np.array(list(terms)))

    # b) training log with snapshots for animation/comparison
    np.savez(outdir / f"pinn_{args.case}_trainlog.npz",
            losses=np.array(losses, dtype=np.float32),
            loss_names=np.array(list(terms)),   # column order of `losses`; total first
            x=x_plot,
            snaps_epochs=np.array(snap_epochs, dtype=np.int32),
            snaps=np.stack(snapshots) if snapshots else np.zeros((0, x_plot.size), dtype=np.float32))
    print(f"[PINN] saved train log → {outdir}/pinn_{args.case}_trainlog.npz")


if __name__ == "__main__":
    main()
