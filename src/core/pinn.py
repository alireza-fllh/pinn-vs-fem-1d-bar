"""
Physics-Informed Neural Network (PINN) implementation for 1D elastic bar problems.

Implements automatic differentiation-based solution of the PDE:
    -d/dx(E(x) * A(x) * du/dx) = f(x)
with Dirichlet, Neumann, or Robin boundary conditions.

Features:
    - Input/output normalization for stable training
    - Flexible boundary condition support
    - Automatic scaling for physical displacement units
    - Multi-component loss function (PDE + BC terms)

Author: Alireza Fallahnejad
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import torch
import torch.nn as nn

from .physics import Case
from .utils import BCSpec


def _grad(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    if not y.requires_grad:  # y does not depend on x (e.g. N of a linear u with constant EA)
        return torch.zeros_like(x)
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def _u_and_N(u_fn, x, E, A):
    """Displacement u and axial force N = EA u' at x, keeping the graph for x."""
    x = x.clone().requires_grad_(True)
    u = u_fn(x)
    return x, u, E(x) * A(x) * _grad(u, x)


def pde_residual(u_fn, x, E, A, f) -> torch.Tensor:
    """Strong-form residual R = -(EA u')' - f at points x of shape (n, 1).

    u_fn maps physical coordinates to displacement; E, A, f are coefficient functions.
    """
    x, _, N = _u_and_N(u_fn, x, E, A)
    return -_grad(N, x) - f(x)


def bc_residual(u_fn, x_b, bc: BCSpec, E, A) -> torch.Tensor:
    """Residual of the boundary condition `bc` at the end point x_b of shape (1, 1)."""
    _, u, N = _u_and_N(u_fn, x_b, E, A)
    if bc.kind == "dirichlet":
        return u - bc.u
    if bc.kind == "neumann":
        return N - bc.P
    return bc.alpha * u + bc.beta * N - bc.g


def interface_residual(u_fn, x_pairs, E, A) -> torch.Tensor:
    """Jump of the axial force [[N]] = N(x+) - N(x-) across material interfaces.

    x_pairs has shape (2k, 1) and holds (x_i - eps, x_i + eps) for each interface x_i.
    """
    _, _, N = _u_and_N(u_fn, x_pairs, E, A)
    return N[1::2] - N[0::2]


def displacement_scale(case: Case, bc_left: BCSpec, bc_right: BCSpec) -> float:
    """Order of magnitude of u, used to normalise the network output.

    Prescribed end displacement + (end force) L / EA + f L^2 / (2 EA), with EA and f
    averaged over the bar; 1.0 if nothing loads the bar.
    """
    u_end, force = 0.0, 0.0
    for bc in (bc_left, bc_right):
        if bc.kind == "dirichlet":
            u_end = max(u_end, abs(bc.u))
        elif bc.kind == "neumann":
            force = max(force, abs(bc.P))
        elif bc.beta != 0.0:
            force = max(force, abs(bc.g / bc.beta))
        else:
            u_end = max(u_end, abs(bc.g / bc.alpha))
    L = case.L
    with torch.no_grad():
        xs = torch.linspace(0.0, L, 256).reshape(-1, 1)
        EA = (case.E(xs) * case.A(xs)).abs().mean().clamp_min(1e-8)
        f = case.f(xs).abs().mean()
    return float(u_end + (L * force) / EA + (L**2 * f) / (2 * EA)) or 1.0


class PinnNet(nn.Module):
    """
    Multi-layer perceptron for PINN displacement approximation.

    Uses tanh activation functions throughout for smooth derivatives
    required by the PDE residual computation.

    Args:
        in_dim: Input dimension (typically 1 for spatial coordinate)
        out_dim: Output dimension (typically 1 for displacement)
        width: Hidden layer width
        depth: Number of hidden layers
    """
    def __init__(self, in_dim=1, out_dim=1, width=64, depth=4):
        super().__init__()
        layers = []

        # input layer: 1 -> width
        layers.append(nn.Linear(in_dim, width))
        layers.append(nn.Tanh())

        # hidden layers: width -> width
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.Tanh())

        # output layer: width -> 1
        layers.append(nn.Linear(width, out_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # ensure shape (N, 1)
        if x.ndim == 1:
            x = x.unsqueeze(1)
        return self.net(x)


@dataclass
class PINNConfig:
    """
    PINN training configuration.

    Args:
        width: Hidden layer width
        depth: Number of hidden layers
        n_collocations: Number of collocation points in x for the PDE residual
        w_bc: Weight of the boundary (and interface) loss terms
        epochs: Number of training epochs
        lr: Learning rate for Adam optimizer
        seed: Random seed for reproducibility
        normalize_x: Whether to map x in [0, L] to [-1, 1]
        normalize_u: Whether to scale the output by `displacement_scale`
        P_range: If set, learn u(x, P) for tip loads P in this range (parametric PINN)
        n_P: Number of P values the residuals are enforced at (parametric only)
        w_data: Weight of the supervised data loss (hybrid PINN; needs data)
    """
    width: int = 32
    depth: int = 2
    n_collocations: int = 200
    w_bc: float = 50.0
    epochs: int = 10000
    lr: float = 1e-3
    seed: int = 0
    normalize_x: bool = True
    normalize_u: bool = True
    P_range: Optional[tuple[float, float]] = None
    n_P: int = 11
    w_data: float = 0.0


class PINNTrainer:
    """
    PINN training manager for 1D elastic bar problems.

    Three modes share one network and loss:
    - per-instance: u(x) for the given BCs (physics only);
    - parametric (cfg.P_range): u(x, P) where P is the right-end tip load N(L) = P,
      with residuals enforced on an (x, P) grid (physics only);
    - hybrid (parametric + data): adds w_data * mean (u(x, P) - u_obs)^2.

    Material interfaces x_i (where EA jumps) are handled by giving the network the
    extra inputs |x - x_i|, so u' may jump there, and by penalising the jump of the
    axial force [[N]] at x_i with the boundary-condition weight.

    Args:
        cfg: Training configuration
        case: Material, geometry and distributed load
        bc_left: Left boundary condition specification
        bc_right: Right boundary condition (its P is ignored when parametric)
        data: Optional (X, Y) with X = [x, P] of shape (n, 2) and Y = u of shape (n, 1)
    """
    def __init__(self, cfg: PINNConfig, case: Case, bc_left: BCSpec, bc_right: BCSpec, data=None):
        self.parametric = cfg.P_range is not None
        if self.parametric and bc_right.kind != "neumann":
            raise ValueError("A parametric PINN varies the tip load P: the right end must be Neumann")
        if data is not None and not self.parametric:
            raise ValueError("A data loss needs a parametric PINN u(x, P): set P_range")

        torch.manual_seed(cfg.seed)
        self.cfg, self.case = cfg, case
        self.bc_left, self.bc_right = bc_left, bc_right
        n_in = 1 + len(case.interfaces) + int(self.parametric)
        self.model = PinnNet(in_dim=n_in, out_dim=1, width=cfg.width, depth=cfg.depth)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)

        L, f32 = case.L, torch.float32
        eps = 1e-5 * L
        x_col = torch.linspace(0.0, L, cfg.n_collocations, dtype=f32).reshape(-1, 1)
        x_iface = torch.tensor([[xi + s] for xi in case.interfaces for s in (-eps, eps)],
                               dtype=f32).reshape(-1, 1)
        if self.parametric:
            P_lo, P_hi = cfg.P_range
            P_grid = torch.linspace(P_lo, P_hi, cfg.n_P, dtype=f32).reshape(-1, 1)
            self.x_col = x_col.repeat(cfg.n_P, 1)
            self.P_col = P_grid.repeat_interleave(cfg.n_collocations, dim=0)
            self.x0, self.xL, self.P_bc = torch.zeros_like(P_grid), torch.full_like(P_grid, L), P_grid
            self.x_iface = x_iface.repeat(cfg.n_P, 1)
            self.P_iface = P_grid.repeat_interleave(len(x_iface), dim=0)
            bc_scale = replace(bc_right, P=max(abs(P_lo), abs(P_hi)))
        else:
            self.x_col, self.x_iface = x_col, x_iface
            self.x0, self.xL = torch.tensor([[0.0]], dtype=f32), torch.tensor([[L]], dtype=f32)
            self.P_col = self.P_bc = self.P_iface = None
            bc_scale = bc_right
        self.u_scale = displacement_scale(case, bc_left, bc_scale) if cfg.normalize_u else 1.0
        self.data = None if data is None else tuple(torch.as_tensor(a, dtype=f32) for a in data)

    def u(self, x: torch.Tensor, P: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Physical displacement at physical points x of shape (n, 1) (and tip loads P, parametric)."""
        half = 0.5 * self.case.L
        x_in = (x - half) / half if self.cfg.normalize_x else x  # [0, L] -> [-1, 1]
        features = [x_in] + [(x - xi).abs() / half for xi in self.case.interfaces]
        if self.parametric:
            P_lo, P_hi = self.cfg.P_range
            features.append((P - 0.5 * (P_lo + P_hi)) / (0.5 * (P_hi - P_lo)))  # range -> [-1, 1]
        x_in = torch.cat(features, dim=1) if len(features) > 1 else x_in
        return self.u_scale * self.model(x_in)

    def _field(self, P):
        """u as a function of x alone, at fixed tip loads P (one per point)."""
        return lambda x: self.u(x, P)

    def compute_loss_terms(self) -> dict[str, torch.Tensor]:
        """Unweighted loss terms: pde, bc_left, bc_right [, interface] [, data]."""
        E, A = self.case.E, self.case.A
        bc_right = replace(self.bc_right, P=self.P_bc) if self.parametric else self.bc_right
        terms = {
            "pde": (pde_residual(self._field(self.P_col), self.x_col, E, A, self.case.f) ** 2).mean(),
            "bc_left": (bc_residual(self._field(self.P_bc), self.x0, self.bc_left, E, A) ** 2).mean(),
            "bc_right": (bc_residual(self._field(self.P_bc), self.xL, bc_right, E, A) ** 2).mean(),
        }
        if self.case.interfaces:
            jump = interface_residual(self._field(self.P_iface), self.x_iface, E, A)
            terms["interface"] = (jump ** 2).mean()
        if self.data is not None:
            X, Y = self.data
            terms["data"] = ((self.u(X[:, :1], X[:, 1:]) - Y) ** 2).mean()
        return terms

    def step(self) -> dict[str, float]:
        """One optimiser step; returns the total and the unweighted terms (before the update)."""
        self.optimizer.zero_grad()
        terms = self.compute_loss_terms()
        bc = terms["bc_left"] + terms["bc_right"]
        if "interface" in terms:
            bc = bc + terms["interface"]
        loss = terms["pde"] + self.cfg.w_bc * bc
        if "data" in terms:
            loss = loss + self.cfg.w_data * terms["data"]
        loss.backward()
        self.optimizer.step()
        return {"total": loss.item(), **{k: v.item() for k, v in terms.items()}}
