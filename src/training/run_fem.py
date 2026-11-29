"""
Command-line interface for Finite Element Method solver.

Provides a flexible CLI for running FEM simulations with configurable
boundary conditions, material properties, and predefined case studies.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from src.core import CASES, FEMConfig, get_case, solve_1d_bar
from src.training.cli import add_bc_args, bcs_from_args


def main():
    """
    Command-line interface for FEM solver execution.

    Supports flexible boundary condition specification, predefined case studies,
    and automatic material property assignment. Results are saved as CSV files
    suitable for comparison with other solution methods.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=sorted(CASES), default="body_force")
    ap.add_argument("--elements", type=int, default=40)

    add_bc_args(ap)

    ap.add_argument("--out", type=str, default="data/outputs")
    args = ap.parse_args()

    case = get_case(args.case)
    bc_left, bc_right = bcs_from_args(args, case)

    print(f"[FEM] BCs: left={bc_left} | right={bc_right}")

    cfg = FEMConfig(
        L=case.L, N=args.elements, interfaces=case.interfaces,
        E_fn=case.E, A_fn=case.A, body_force_fn=case.f,
    )

    x, u = solve_1d_bar(cfg, bc_left=bc_left, bc_right=bc_right)

    outdir = Path(args.out); outdir.mkdir(parents=True, exist_ok=True)
    np.savetxt(outdir / f"fem_{args.case}.csv", np.c_[x, u], delimiter=",", header="x,u", comments="")
    print(f"Saved FEM solution to {outdir}/fem_{args.case}.csv")

if __name__ == "__main__":
    main()
