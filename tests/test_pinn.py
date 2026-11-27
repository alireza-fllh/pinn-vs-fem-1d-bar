"""PINN residuals as pure functions of a displacement field u(x) (no network involved)."""
import pytest
import torch

from src.core import BCSpec, get_case
from src.core.pinn import bc_residual, pde_residual

X = torch.linspace(0.0, 1.0, 51, dtype=torch.float64).reshape(-1, 1)
ONE = torch.ones_like
ZERO = torch.zeros_like


def test_residual_sign_convention_with_variable_stiffness():
    """R = -(EA u')' - f. For EA = 1 + x, u = x^2, f = 0: (EA u')' = 2 + 4x, so R = -(2 + 4x).
    A residual that drops the product rule (-EA u'' - f) would give -2(1 + x) instead."""
    R = pde_residual(lambda x: x**2, X, E=lambda x: 1.0 + x, A=ONE, f=ZERO)
    torch.testing.assert_close(R, -(2.0 + 4.0 * X))


@pytest.mark.parametrize("name, u_exact", [
    ("tip_load", lambda x: 0.7 * x),
    ("body_force", lambda x: x - x**2 / 2),
])
def test_exact_solutions_have_zero_residual(name, u_exact):
    case = get_case(name)
    R = pde_residual(u_exact, X, case.E, case.A, case.f)
    torch.testing.assert_close(R, torch.zeros_like(R))


def test_manufactured_solution_on_hetero_coefficients():
    """u = x^2 with the hetero E(x), A(x): f = -(E A 2x)' = -E (2 + 2x) on each layer."""
    case = get_case("hetero")
    x = X[(X - 0.5).abs().squeeze() > 1e-9].reshape(-1, 1)   # E is piecewise constant
    R = pde_residual(lambda x: x**2, x, case.E, case.A, f=lambda x: -case.E(x) * (2.0 + 2.0 * x))
    torch.testing.assert_close(R, torch.zeros_like(R))


@pytest.mark.parametrize("bc", [
    BCSpec(kind="dirichlet", u=1 / 3),
    BCSpec(kind="neumann", P=1 / 3),
    BCSpec(kind="robin", alpha=2.0, g=1.0),
])
def test_bc_residual_is_zero_for_exact_solution_at_right_end(bc):
    """u = x/3 (EA = 1): u(1) = 1/3, N(1) = 1/3, 2 u(1) + N(1) = 1."""
    r = bc_residual(lambda x: x / 3, torch.tensor([[1.0]], dtype=torch.float64), bc, E=ONE, A=ONE)
    torch.testing.assert_close(r, torch.zeros_like(r))


@pytest.mark.parametrize("bc", [
    BCSpec(kind="dirichlet", u=1.0),
    BCSpec(kind="neumann", P=-1.0),
    BCSpec(kind="robin", alpha=2.0, g=1.0),
])
def test_bc_residual_uses_the_same_convention_at_left_end(bc):
    """u = 1 - x (EA = 1): u(0) = 1, N(0) = -1, 2 u(0) + N(0) = 1."""
    r = bc_residual(lambda x: 1.0 - x, torch.tensor([[0.0]], dtype=torch.float64), bc, E=ONE, A=ONE)
    torch.testing.assert_close(r, torch.zeros_like(r))
