"""
Boundary-condition command-line options shared by run_fem and run_pinn.

Suffix 0 refers to the left end (x = 0), suffix L to the right end (x = L); the
sign convention is that of BCSpec (all conditions in terms of N = EA u').

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse

from src.core import BCSpec, Case
from src.core.utils import KINDS


def add_bc_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--left-type", choices=KINDS, default="dirichlet")
    ap.add_argument("--right-type", choices=KINDS, default="neumann")
    for end, sfx in (("left", "0"), ("right", "L")):
        ap.add_argument(f"--u{sfx}", type=float, default=0.0, help=f"Dirichlet u at the {end} end")
        ap.add_argument(f"--P{sfx}", type=float, default=None,
                        help=f"Neumann N at the {end} end (right default: the case's tip load)")
        ap.add_argument(f"--alpha{sfx}", type=float, default=0.0, help="Robin alpha")
        ap.add_argument(f"--beta{sfx}", type=float, default=1.0, help="Robin beta")
        ap.add_argument(f"--g{sfx}", type=float, default=0.0, help="Robin g")


def bcs_from_args(args: argparse.Namespace, case: Case) -> tuple[BCSpec, BCSpec]:
    """(left, right) BCSpec from parsed options; a right Neumann load defaults to case.P_default."""
    def one(sfx: str, kind: str, P_default: float) -> BCSpec:
        get = lambda name: getattr(args, f"{name}{sfx}")
        if kind == "dirichlet":
            return BCSpec(kind=kind, u=get("u"))
        if kind == "neumann":
            return BCSpec(kind=kind, P=P_default if get("P") is None else get("P"))
        return BCSpec(kind=kind, alpha=get("alpha"), beta=get("beta"), g=get("g"))
    return one("0", args.left_type, 0.0), one("L", args.right_type, case.P_default)
