"""
Benchmark cases for the 1D elastic bar  -(E A u')' = f  on (0, L).

Each `Case` is the single source of truth for the material E(x), the cross-section
A(x) and the distributed axial load f(x) (force per unit length). The coefficient
functions are backend-agnostic: given a NumPy array they return a NumPy array (FEM),
given a Torch tensor they return a tensor of the same dtype (PINN, autograd-friendly).

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


def _xp(x):
    """Array namespace of `x`: torch for tensors, numpy otherwise."""
    return torch if isinstance(x, torch.Tensor) else np


# -----------------------------
# Coefficient functions
# -----------------------------

def unit(x):
    """Constant 1 (unit modulus, unit area or unit load)."""
    return _xp(x).ones_like(x)


def zero(x):
    """Constant 0 (no distributed load)."""
    return _xp(x).zeros_like(x)


X_INTERFACE = 0.5  # material interface of the two-layer bar


def E_two_layer(x):
    """E = 1 for x < 0.5 and E = 3 for x >= 0.5."""
    xp = _xp(x)
    one = xp.ones_like(x)
    return xp.where(x < X_INTERFACE, one, 3.0 * one)


def A_taper(x):
    """Linearly tapered cross-section A = 1 + x/2."""
    return 1.0 + 0.5 * x


def f_sine(x):
    """Distributed load f = 2 sin(2 pi x)."""
    return 2.0 * _xp(x).sin(2.0 * math.pi * x)


# -----------------------------
# Cases
# -----------------------------

@dataclass(frozen=True)
class Case:
    """
    Material, geometry and distributed load of one benchmark.

    Args:
        name: Registry key.
        E: Young's modulus E(x).
        A: Cross-sectional area A(x).
        f: Distributed axial load f(x), force per unit length.
        interfaces: Points where E*A jumps; solvers must resolve them
            (FEM node placement, PINN flux continuity).
        L: Bar length.
        P_default: Tip load EA u'(L) used when no right BC is given.
    """
    name: str
    E: Callable
    A: Callable
    f: Callable
    interfaces: tuple[float, ...] = ()
    L: float = 1.0
    P_default: float = 0.0


CASES: dict[str, Case] = {
    c.name: c
    for c in (
        Case("body_force", E=unit, A=unit, f=unit),
        Case("tip_load", E=unit, A=unit, f=zero, P_default=1.0),
        Case("hetero", E=E_two_layer, A=A_taper, f=f_sine, interfaces=(X_INTERFACE,)),
    )
}


def get_case(name: str) -> Case:
    """Look up a benchmark case by name."""
    try:
        return CASES[name]
    except KeyError:
        raise ValueError(f"Unknown case {name!r}; choose from {sorted(CASES)}") from None
