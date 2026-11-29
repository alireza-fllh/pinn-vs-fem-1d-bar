"""
Dataset generation for supervised learning experiments.

Generates training datasets by sampling FEM solutions across parameter ranges
with optional label noise for robustness testing.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.core import CASES, BCSpec, FEMConfig, get_case, solve_1d_bar


def gen_dataset(case: str, n_configs: int, n_points: int, P_low: float, P_high: float,
                sigma: float, seed: int, outdir) -> str:
    """
    Generate a supervised dataset from FEM solutions of `case` under varying tip load.

    Each configuration draws a tip load P ~ U(P_low, P_high) (u(0) = 0, N(L) = P), solves
    the case on a fine mesh and samples n_points nodes without replacement. Gaussian label
    noise is drawn last, so datasets that differ only in sigma share the same inputs.

    Returns:
        Path of the saved npz with X = [x, P] (n, 2), Y = u (n, 1), Ps (n_configs,)
        and meta (JSON string with the generation parameters).
    """
    c = get_case(case)
    rng = np.random.default_rng(seed)
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    cfg = FEMConfig(L=c.L, N=200, E_fn=c.E, A_fn=c.A, body_force_fn=c.f, interfaces=c.interfaces)

    X_list, Y_list, Ps = [], [], []
    for _ in range(n_configs):
        P = float(rng.uniform(P_low, P_high))
        x, u = solve_1d_bar(cfg, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=P))
        idx = rng.choice(len(x), size=n_points, replace=False)
        X_list.append(np.c_[x[idx], np.full(n_points, P)])
        Y_list.append(u[idx, None])
        Ps.append(P)

    X = np.vstack(X_list).astype(np.float32)
    Y = np.vstack(Y_list)
    if sigma > 0.0:
        Y = Y + rng.normal(0.0, sigma, size=Y.shape)

    meta = dict(case=case, P_low=P_low, P_high=P_high, n_configs=n_configs,
                n_points=n_points, sigma=sigma, seed=seed)
    tag = f"{case}_P_{P_low:.2f}_{P_high:.2f}_N{n_configs}_M{n_points}_sigma{sigma:.3f}_seed{seed}"
    npz_path = out / f"dataset_{tag}.npz"
    np.savez(npz_path, X=X, Y=Y.astype(np.float32), Ps=np.array(Ps, dtype=np.float32),
             meta=json.dumps(meta))
    print(f"[data_gen] Saved {npz_path}")
    return str(npz_path)


def main():
    """Command-line interface for dataset generation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="tip_load")
    ap.add_argument("--n-configs", type=int, default=40)
    ap.add_argument("--n-points", type=int, default=40)
    ap.add_argument("--P-low", type=float, default=0.2)
    ap.add_argument("--P-high", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.02, help="noise std added to u labels")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="data/supervised")
    args = ap.parse_args()
    gen_dataset(args.case, args.n_configs, args.n_points, args.P_low, args.P_high,
                args.sigma, args.seed, args.out)

if __name__ == "__main__":
    main()
