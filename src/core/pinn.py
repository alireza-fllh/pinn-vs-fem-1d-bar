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

from dataclasses import dataclass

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
        n_collocations: Number of collocation points for PDE residual
        w_bc: Weight factor for boundary condition loss terms
        epochs: Number of training epochs
        lr: Learning rate for Adam optimizer
        seed: Random seed for reproducibility
        normalize_x: Whether to map x in [0, L] to [-1, 1]
        normalize_u: Whether to scale the output by `displacement_scale`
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


class PINNTrainer:
    """
    PINN training manager for 1D elastic bar problems.

    Material interfaces x_i (where EA jumps) are handled by giving the network the
    extra inputs |x - x_i|, so u' may jump there, and by penalising the jump of the
    axial force [[N]] at x_i with the boundary-condition weight.

    Handles the complete training workflow including:
    - Loss function computation (PDE + boundary conditions)
    - Automatic differentiation for physics residuals
    - Input/output normalization
    - Gradient-based optimization

    Args:
        cfg: Training configuration
        case: Material, geometry and distributed load
        bc_left: Left boundary condition specification
        bc_right: Right boundary condition specification
    """
    def __init__(self, cfg: PINNConfig, case: Case, bc_left: BCSpec, bc_right: BCSpec):
        torch.manual_seed(cfg.seed)
        self.cfg, self.case = cfg, case
        self.bc_left, self.bc_right = bc_left, bc_right
        self.model = PinnNet(in_dim=1 + len(case.interfaces), out_dim=1,
                             width=cfg.width, depth=cfg.depth)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)

        L = case.L
        self.x_col = torch.linspace(0.0, L, cfg.n_collocations, dtype=torch.float32).reshape(-1, 1)
        self.x0 = torch.tensor([[0.0]], dtype=torch.float32)
        self.xL = torch.tensor([[L]], dtype=torch.float32)
        eps = 1e-5 * L
        self.x_iface = torch.tensor([[xi + s] for xi in case.interfaces for s in (-eps, eps)],
                                    dtype=torch.float32).reshape(-1, 1)
        self.u_scale = displacement_scale(case, bc_left, bc_right) if cfg.normalize_u else 1.0

    def u(self, x: torch.Tensor) -> torch.Tensor:
        """Physical displacement at physical points x of shape (n, 1)."""
        half = 0.5 * self.case.L
        x_in = (x - half) / half if self.cfg.normalize_x else x  # [0, L] -> [-1, 1]
        if self.case.interfaces:
            x_in = torch.cat([x_in] + [(x - xi).abs() / half for xi in self.case.interfaces], dim=1)
        return self.u_scale * self.model(x_in)

    def compute_loss_terms(self):
        """
        Compute all loss components.

        Returns:
            loss_pde: PDE residual loss
            l_left: Left boundary condition loss
            l_right: Right boundary condition loss
            loss_bc: Combined boundary (and interface flux-continuity) loss
        """
        E, A = self.case.E, self.case.A
        loss_pde = (pde_residual(self.u, self.x_col, E, A, self.case.f) ** 2).mean()
        l_left = (bc_residual(self.u, self.x0, self.bc_left, E, A) ** 2).mean()
        l_right = (bc_residual(self.u, self.xL, self.bc_right, E, A) ** 2).mean()
        loss_bc = l_left + l_right
        if self.case.interfaces:
            loss_bc = loss_bc + (interface_residual(self.u, self.x_iface, E, A) ** 2).sum()

        return loss_pde, l_left, l_right, loss_bc

    def step(self):
        self.optimizer.zero_grad()
        lpde, lL, lR, lbc = self.compute_loss_terms()
        loss = lpde + self.cfg.w_bc * lbc
        loss.backward()
        self.optimizer.step()
        return float(loss.item()), float(lpde.item()), float(lL.item()), float(lR.item())
