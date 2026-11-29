"""
Command-line interface for Physics-Informed Neural Network training.

Provides a comprehensive CLI for PINN training with flexible boundary conditions,
normalization options, and training snapshot logging for analysis.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import json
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
    ap.add_argument("--P-range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                    help="learn u(x, P) for tip loads P in [LO, HI] (parametric PINN)")
    ap.add_argument("--n-P", type=int, default=11, help="P values the residuals are enforced at")
    ap.add_argument("--data", default=None, help="dataset npz (X = [x, P], Y = u) for a data loss")
    ap.add_argument("--w-data", type=float, default=0.0, help="weight of the data loss (hybrid)")
    ap.add_argument("--name", default="pinn", help="model name, prefix of the output files")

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
        P_range=tuple(args.P_range) if args.P_range else None, n_P=args.n_P, w_data=args.w_data,
    )
    data, extra = None, {}
    if args.data:
        d = np.load(args.data)
        data = (d["X"], d["Y"])
        meta = json.loads(str(d["meta"]))
        extra["data_P_range"] = np.array([meta["P_low"], meta["P_high"]])
    trainer = PINNTrainer(cfg, case, bc_left=bc_left, bc_right=bc_right, data=data)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)

    # predictions on a fixed grid, at the right-end tip load if the model is parametric
    x_plot = np.linspace(0.0, case.L, 401).astype(np.float32)
    x_plot_t = torch.from_numpy(x_plot[:, None])
    P_plot = torch.full_like(x_plot_t, bc_right.P) if trainer.parametric else None

    losses, snapshots, snap_epochs = [], [], []
    for ep in range(cfg.epochs):
        terms = trainer.step()
        losses.append(list(terms.values()))
        if (ep + 1) % args.snap_every == 0:
            with torch.no_grad():
                snapshots.append(trainer.u(x_plot_t, P_plot).numpy().squeeze())
            snap_epochs.append(ep + 1)
        if (ep + 1) % 1000 == 0:
            print(f"[{args.name}] epoch {ep + 1}: total loss={terms['total']:.3e}")

    log_path = outdir / f"{args.name}_{args.case}_trainlog.npz"
    if trainer.parametric:
        extra["P_range"] = np.array(cfg.P_range)
    np.savez(log_path,
             losses=np.array(losses, dtype=np.float32),
             loss_names=np.array(list(terms)),   # column order of `losses`; total first
             x=x_plot,
             P=float(bc_right.P) if bc_right.kind == "neumann" else np.nan,
             w_bc=cfg.w_bc, w_data=cfg.w_data,
             snaps_epochs=np.array(snap_epochs, dtype=np.int32),
             snaps=np.stack(snapshots) if snapshots else np.zeros((0, x_plot.size), dtype=np.float32),
             **extra)
    print(f"[{args.name}] saved train log -> {log_path}")


if __name__ == "__main__":
    main()
