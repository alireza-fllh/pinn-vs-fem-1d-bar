"""FEM solver: closed-form solutions, convergence order and well-posedness of the 1D bar (L = 1)."""
import numpy as np
import pytest

from src.core import BCSpec, FEMConfig, get_case, solve_1d_bar


def ONE(x):
    return np.ones_like(x)


def ZERO(x):
    return np.zeros_like(x)


def _solve(f, bc_left, bc_right, N=40):
    cfg = FEMConfig(N=N, E_fn=ONE, A_fn=ONE, body_force_fn=f)
    return solve_1d_bar(cfg, bc_left, bc_right)


def test_returns_nodal_arrays():
    """N elements -> N+1 nodes spanning [0, L]."""
    x, u = _solve(ONE, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=0.0), N=10)
    assert x.shape == u.shape == (11,)
    assert x[0] == 0.0 and x[-1] == 1.0


def test_zero_load_gives_zero_displacement():
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=0.0))
    assert np.allclose(u, 0.0, atol=1e-12)


def test_tip_load_is_linear():
    """u(0) = 0, EA u'(1) = P  ->  u = P x"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=0.6))
    assert np.allclose(u, 0.6 * x, atol=1e-12)


def test_uniform_body_force():
    """-u'' = 1, u(0) = 0, u'(1) = 0  ->  u = x - x^2 / 2"""
    x, u = _solve(ONE, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=0.0))
    assert np.allclose(u, x - x**2 / 2, atol=1e-12)


def test_load_is_per_unit_length_with_varying_area():
    """-(A u')' = 1 with A = 1 + x/2, u(0) = 0, N(1) = 0.
    N = 1 - x  ->  u = 6 ln(1 + x/2) - 2x. A per-volume load (f*A) would give N = (1-x)(5+x)/4."""
    cfg = FEMConfig(N=100, E_fn=ONE, A_fn=lambda x: 1.0 + 0.5 * x, body_force_fn=ONE)
    x, u = solve_1d_bar(cfg, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=0.0))
    u_exact = 6.0 * np.log(1.0 + 0.5 * x) - 2.0 * x
    assert np.max(np.abs(u - u_exact)) < 1e-5  # O(h^2) discretisation error ~3.5e-6 at h = 1e-2


@pytest.mark.parametrize("N", [40, 41])
def test_material_interface_is_resolved_for_any_N(N):
    """E = 1 | 3 with a jump at x = 0.5, tip load P = 1: N = 1 everywhere, so u is
    piecewise linear with a kink at 0.5 -- linear elements are nodally exact iff a node sits there."""
    E = lambda x: np.where(x < 0.5, 1.0, 3.0)
    cfg = FEMConfig(N=N, E_fn=E, interfaces=(0.5,))
    x, u = solve_1d_bar(cfg, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=1.0))
    assert len(x) == N + 1 and np.any(x == 0.5)
    assert np.allclose(u, np.where(x < 0.5, x, 0.5 + (x - 0.5) / 3.0), atol=1e-12)


@pytest.mark.parametrize("xb", [0.0, 1.0, 1.5])
def test_interface_must_lie_inside_the_bar(xb):
    with pytest.raises(ValueError, match="interface"):
        solve_1d_bar(FEMConfig(interfaces=(xb,)), BCSpec(kind="dirichlet"), BCSpec(kind="neumann"))


def test_converges_at_second_order_on_the_hetero_case():
    """Code verification: tapered two-layer bar with sine load (case 'hetero'),
    u(0) = 0, N(1) = P. Exact: N(x) = P + (cos(2 pi x) - 1) / pi, u = int_0^x N / (EA).
    Linear elements must give ||u - u_h||_L2 = O(h^2)."""
    case, P = get_case("hetero"), 0.5
    xs = np.linspace(0.0, 1.0, 200_001)
    N_exact = P + (np.cos(2 * np.pi * xs) - 1.0) / np.pi
    strain = N_exact / (case.E(xs) * case.A(xs))
    u_exact = np.concatenate([[0.0], np.cumsum(0.5 * (strain[1:] + strain[:-1]) * np.diff(xs))])

    errors = []
    for n in (10, 20, 40, 80):
        cfg = FEMConfig(N=n, E_fn=case.E, A_fn=case.A, body_force_fn=case.f, interfaces=case.interfaces)
        x, u = solve_1d_bar(cfg, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=P))
        e = np.interp(xs, x, u) - u_exact
        errors.append(np.sqrt(np.trapezoid(e**2, xs)))
    orders = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert np.all(np.abs(orders - 2.0) < 0.1), orders


@pytest.mark.parametrize("bc_left", [BCSpec(kind="neumann", P=1.0), BCSpec(kind="robin", alpha=0.0)])
def test_unrestrained_bar_is_rejected(bc_left):
    """Without a Dirichlet end or a spring, u is only defined up to a rigid shift."""
    with pytest.raises(ValueError, match="rigid"):
        solve_1d_bar(FEMConfig(), bc_left, BCSpec(kind="neumann", P=1.0))


def test_neumann_on_the_left_end():
    """EA u'(0) = P, u(1) = 0  ->  u = P (x - 1)"""
    x, u = _solve(ZERO, BCSpec(kind="neumann", P=0.6), BCSpec(kind="dirichlet", u=0.0))
    assert np.allclose(u, 0.6 * (x - 1.0), atol=1e-12)


def test_robin_on_the_right_end():
    """u(0) = 0, 2 u(1) + EA u'(1) = 1  ->  u = x / 3"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0),
                  BCSpec(kind="robin", alpha=2.0, beta=1.0, g=1.0))
    assert np.allclose(u, x / 3.0, atol=1e-12)


def test_robin_on_the_left_end():
    """2 u(0) + EA u'(0) = 1, u(1) = 0  ->  u = 1 - x"""
    x, u = _solve(ZERO, BCSpec(kind="robin", alpha=2.0, beta=1.0, g=1.0),
                  BCSpec(kind="dirichlet", u=0.0))
    assert np.allclose(u, 1.0 - x, atol=1e-12)


def test_robin_with_beta_not_one():
    """u(0) = 0, 2 u(1) + 2 EA u'(1) = 1  ->  u = x / 4"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0),
                  BCSpec(kind="robin", alpha=2.0, beta=2.0, g=1.0))
    assert np.allclose(u, x / 4.0, atol=1e-12)


def test_robin_with_beta_zero_is_dirichlet():
    """u(0) = 0, 2 u(1) = 1  ->  u = x / 2"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0),
                  BCSpec(kind="robin", alpha=2.0, beta=0.0, g=1.0))
    assert np.allclose(u, x / 2.0, atol=1e-12)


def test_robin_beta_defaults_to_one():
    """alpha u + EA u' = g is the default Robin form (same problem as test_robin_on_the_right_end)."""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="robin", alpha=2.0, g=1.0))
    assert np.allclose(u, x / 3.0, atol=1e-12)


def test_spring_support_on_the_left_end_uses_negative_alpha():
    """Wall-spring (stiffness k) at x=0, tip load P at x=1. The spring carries the
    axial force, N(0) = EA u'(0) = k u(0)  ->  alpha = -k, and u = P/k + P x."""
    k, P = 2.0, 0.6
    x, u = _solve(ZERO, BCSpec(kind="robin", alpha=-k, g=0.0), BCSpec(kind="neumann", P=P))
    assert np.allclose(u, P / k + P * x, atol=1e-12)


def test_unknown_bc_kind_is_rejected():
    with pytest.raises(ValueError, match="neumann"):
        BCSpec(kind="nuemann", P=1.0)


def test_nonzero_dirichlet_on_both_ends():
    """u(0) = 1, u(1) = 0  ->  u = 1 - x"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=1.0), BCSpec(kind="dirichlet", u=0.0))
    assert np.allclose(u, 1.0 - x, atol=1e-12)


def test_nonzero_dirichlet_with_tip_load():
    """u(0) = 1, EA u'(1) = P  ->  u = 1 + P x"""
    x, u = _solve(ZERO, BCSpec(kind="dirichlet", u=1.0), BCSpec(kind="neumann", P=0.6))
    assert np.allclose(u, 1.0 + 0.6 * x, atol=1e-12)
