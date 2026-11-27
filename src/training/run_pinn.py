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

from src.core import CASES, BCSpec, PINNConfig, PINNTrainer, get_case


def bc_from_args(side: str, args: argparse.Namespace) -> BCSpec:
    """
    Create boundary condition specification from command-line arguments.

    Args:
        side: Boundary side ("left" or "right")
        args: Parsed command-line arguments

    Returns:
        BCSpec object configured according to arguments
    """
    if side == "left":
        kind = args.left_type
        u, P = args.u0, args.P0
        alpha, beta, g = args.alpha0, args.beta0, args.g0
    else:
        kind = args.right_type
        u, P = args.uL, args.PL
        alpha, beta, g = args.alphaL, args.betaL, args.gL

    if kind == "dirichlet":
        return BCSpec(kind="dirichlet", u=u)
    elif kind == "neumann":
        return BCSpec(kind="neumann", P=P)
    elif kind == "robin":
        return BCSpec(kind="robin", alpha=alpha, beta=beta, g=g)
    else:
        raise ValueError(f"Unknown BC kind for {side}: {kind}")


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

    # BCs
    ap.add_argument("--left-type",  choices=["dirichlet","neumann","robin"], default="dirichlet")
    ap.add_argument("--right-type", choices=["dirichlet","neumann","robin"], default=None)

    ap.add_argument("--u0", type=float, default=0.0)
    ap.add_argument("--P0", type=float, default=0.0)
    ap.add_argument("--alpha0", type=float, default=0.0)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--g0", type=float, default=0.0)

    ap.add_argument("--uL", type=float, default=0.0)
    ap.add_argument("--PL", type=float, default=None)
    ap.add_argument("--alphaL", type=float, default=0.0)
    ap.add_argument("--betaL", type=float, default=1.0)
    ap.add_argument("--gL", type=float, default=0.0)

    # normalization flags
    ap.add_argument("--normalize_x", action="store_true"); ap.set_defaults(normalize_x=True)
    ap.add_argument("--no-normalize_x", dest="normalize_x", action="store_false")
    ap.add_argument("--normalize_u", action="store_true"); ap.set_defaults(normalize_u=True)
    ap.add_argument("--no-normalize_u", dest="normalize_u", action="store_false")

    ap.add_argument("--out", type=str, default="data/outputs")
    args = ap.parse_args()

    case = get_case(args.case)
    default_right = ("neumann", case.P_default)

    if args.right_type is None:
        args.right_type = default_right[0]
        if args.PL is None:
            args.PL = default_right[1]

    bc_left = bc_from_args("left", args)
    bc_right = bc_from_args("right", args)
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
