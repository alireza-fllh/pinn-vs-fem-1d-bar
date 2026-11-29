"""
Data-efficiency and noise sweep for the three surrogates of u(x, P).

- bb:     black-box MLP, data only;
- hybrid: parametric PINN + data loss;
- pinn:   parametric PINN, physics only. It uses no data, so it is trained once per
          seed and written with empty M / sigma (a data-independent baseline).

The data-driven models are trained for every (M, sigma_ref) and (M_ref, sigma) pair
(each pair once) and every seed. All models are evaluated at each P in --P-eval, inside
and beyond the data range [P_low, P_high], by relative L2 error against a fine FEM
solution. Writes metrics.csv (model, M, sigma, seed, P, rel_L2) and metrics.json
(the sweep settings).

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src.core import (CASES, BCSpec, FEMConfig, PINNConfig, PINNTrainer, get_case,
                      relative_l2, solve_1d_bar)
from src.training import BBConfig, train_bb

from .data_gen import gen_dataset

CLAMP = BCSpec(kind="dirichlet", u=0.0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", choices=sorted(CASES), default="tip_load")
    # sweep grid
    ap.add_argument("--M-list", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    ap.add_argument("--sigma-list", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.05, 0.1])
    ap.add_argument("--M-ref", type=int, default=40, help="M of the noise sweep")
    ap.add_argument("--sigma-ref", type=float, default=0.02, help="sigma of the data-efficiency sweep")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--P-eval", type=float, nargs="+", default=[0.3, 0.6, 0.9, 1.2])
    # data
    ap.add_argument("--n-configs", type=int, default=40, help="distinct P samples per dataset")
    ap.add_argument("--P-low", type=float, default=0.2)
    ap.add_argument("--P-high", type=float, default=1.0)
    # physics-informed models (pinn, hybrid)
    ap.add_argument("--P-range", type=float, nargs=2, default=[0.2, 1.4], help="physics P range")
    ap.add_argument("--n-P", type=int, default=11)
    ap.add_argument("--pinn-epochs", type=int, default=3000)
    ap.add_argument("--pinn-wbc", type=float, default=1.0)
    ap.add_argument("--pinn-lr", type=float, default=1e-3)
    ap.add_argument("--pinn-ncol", type=int, default=200)
    ap.add_argument("--w-data", type=float, default=1.0, help="hybrid data-loss weight")
    # black box
    ap.add_argument("--bb-epochs", type=int, default=1000)
    ap.add_argument("--bb-batch", type=int, default=256)
    ap.add_argument("--bb-lr", type=float, default=1e-3)
    ap.add_argument("--bb-width", type=int, default=64)
    ap.add_argument("--bb-depth", type=int, default=4)
    # io
    ap.add_argument("--supervised-out", type=str, default="data/supervised")
    ap.add_argument("--out", type=str, default="data/outputs/sweep")
    return ap


def _train_pinn(case, args, seed, data=None):
    cfg = PINNConfig(P_range=tuple(args.P_range), n_P=args.n_P, epochs=args.pinn_epochs,
                     w_bc=args.pinn_wbc, lr=args.pinn_lr, n_collocations=args.pinn_ncol,
                     seed=seed, w_data=args.w_data if data is not None else 0.0)
    trainer = PINNTrainer(cfg, case, CLAMP, BCSpec(kind="neumann", P=args.P_range[1]), data=data)
    for _ in range(cfg.epochs):
        trainer.step()
    return lambda x, P: trainer.u(x, P)


def _train_bb(npz, args, seed, outdir):
    cfg = BBConfig(lr=args.bb_lr, epochs=args.bb_epochs, batch=args.bb_batch, width=args.bb_width,
                   depth=args.bb_depth, seed=seed, p_eval=args.P_eval[0], snap_every=args.bb_epochs)
    model = train_bb(npz, cfg, outdir / "bb.pt", outdir / "bb_trainlog.npz")
    return lambda x, P: model(torch.cat([x, P], dim=1))


def run_sweep(args: argparse.Namespace) -> Path:
    case = get_case(args.case)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    x = torch.linspace(0.0, case.L, 401).reshape(-1, 1)
    fem_cfg = FEMConfig(L=case.L, N=400, E_fn=case.E, A_fn=case.A, body_force_fn=case.f,
                        interfaces=case.interfaces)
    refs = {P: solve_1d_bar(fem_cfg, CLAMP, BCSpec(kind="neumann", P=P)) for P in args.P_eval}

    rows = []
    def record(model, predict, seed, M="", sigma=""):
        for P, (xf, uf) in refs.items():
            with torch.no_grad():
                u = predict(x, torch.full_like(x, P)).numpy().ravel()
            rows.append(dict(model=model, M=M, sigma=sigma, seed=seed, P=P,
                             rel_L2=relative_l2(x.numpy().ravel(), u, xf, uf)))

    for seed in args.seeds:
        record("pinn", _train_pinn(case, args, seed), seed)

    pairs = sorted({(M, args.sigma_ref) for M in args.M_list} |
                   {(args.M_ref, s) for s in args.sigma_list})
    for M, sigma in pairs:
        for seed in args.seeds:
            npz = gen_dataset(args.case, args.n_configs, M, args.P_low, args.P_high, sigma, seed,
                              args.supervised_out)
            d = np.load(npz)
            record("hybrid", _train_pinn(case, args, seed, data=(d["X"], d["Y"])), seed, M, sigma)
            record("bb", _train_bb(npz, args, seed, out / f"runs/M{M}_s{sigma}_seed{seed}"),
                   seed, M, sigma)
            print(f"[sweep] M={M} sigma={sigma} seed={seed} done")

    csv_path = out / "metrics.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["model", "M", "sigma", "seed", "P", "rel_L2"])
        writer.writeheader()
        writer.writerows(rows)
    csv_path.with_suffix(".json").write_text(json.dumps(vars(args), indent=2))
    print(f"[sweep] wrote {csv_path}")
    return csv_path


def main():
    run_sweep(build_parser().parse_args())


if __name__ == "__main__":
    main()
