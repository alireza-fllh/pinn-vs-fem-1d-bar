"""
Utility functions and data structures for 1D elastic bar solvers.

Provides the error metric and boundary condition specifications used by both
FEM and PINN implementations.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def relative_l2(x, u, x_ref, u_ref) -> float:
    """Relative L2 error ||u - u_ref|| / ||u_ref|| over the prediction grid x.

    The reference is linearly interpolated onto x (exact for FEM nodal solutions of
    linear elements); both norms use the trapezoid rule on x.
    """
    x, u = np.asarray(x, float).ravel(), np.asarray(u, float).ravel()
    ref = np.interp(x, np.asarray(x_ref, float).ravel(), np.asarray(u_ref, float).ravel())
    norm_ref = np.sqrt(np.trapezoid(ref**2, x))
    if norm_ref == 0.0:
        raise ValueError("Reference solution is zero: the relative error is undefined")
    return float(np.sqrt(np.trapezoid((u - ref) ** 2, x)) / norm_ref)


KINDS = ("dirichlet", "neumann", "robin")


@dataclass
class BCSpec:
    """
    Boundary condition at one end of the bar, x_b in {0, L}.

    All conditions are written in terms of the axial force N = EA u' (positive in
    tension), with the same sign convention at both ends:

    - Dirichlet: u(x_b) = u
    - Neumann:   N(x_b) = P
    - Robin:     alpha u(x_b) + beta N(x_b) = g

    A tip load pulling the right end in +x is P > 0. A wall spring of stiffness
    k > 0 is alpha = +k at x = L but alpha = -k at x = 0 (there the spring force
    balances N(0) = k u(0)). beta = 0 reduces Robin to Dirichlet u = g / alpha.

    Examples:
        >>> BCSpec(kind="dirichlet", u=0.0)          # clamped end
        >>> BCSpec(kind="neumann", P=1.0)            # tip load at x = L
        >>> BCSpec(kind="robin", alpha=k)            # wall spring at x = L
        >>> BCSpec(kind="robin", alpha=-k)           # wall spring at x = 0
    """
    kind: str
    u: float = 0.0
    P: float = 0.0
    alpha: float = 0.0
    beta: float = 1.0
    g: float = 0.0

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"Unknown BC kind {self.kind!r}; choose from {KINDS}")
