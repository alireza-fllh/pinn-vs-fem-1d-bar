"""PINN: residuals as pure functions of u(x), and the trainer's configuration contract."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from src.core import BCSpec, FEMConfig, PINNConfig, PINNTrainer, get_case, solve_1d_bar
from src.core.pinn import bc_residual, displacement_scale, interface_residual, pde_residual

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


# ---------------------------------------------------------------- trainer
TIP = get_case("tip_load")
CLAMP = BCSpec(kind="dirichlet", u=0.0)


def _trainer(cfg=None, case=TIP, bc_left=CLAMP, bc_right=BCSpec(kind="neumann", P=0.6)):
    return PINNTrainer(cfg or PINNConfig(), case, bc_left, bc_right)


def test_trainer_honours_config():
    t = _trainer(PINNConfig(width=16, depth=3, n_collocations=50, lr=3e-3))
    linears = [m for m in t.model.modules() if isinstance(m, torch.nn.Linear)]
    assert len(linears) == 3 + 1 and linears[0].out_features == 16
    assert t.x_col.shape == (50, 1)
    assert t.optimizer.param_groups[0]["lr"] == 3e-3


def test_seed_controls_initialisation():
    params = lambda seed: torch.cat([p.flatten() for p in _trainer(PINNConfig(seed=seed)).model.parameters()])
    assert torch.equal(params(0), params(0)) and not torch.equal(params(0), params(1))


def test_domain_and_input_normalisation_follow_bar_length():
    t = _trainer(case=replace(TIP, L=2.0))
    assert t.x_col.min() == 0.0 and t.x_col.max() == 2.0 and t.xL.item() == 2.0
    t.model, t.u_scale = torch.nn.Identity(), 1.0           # expose the network input
    x = torch.tensor([[0.0], [1.0], [2.0]])
    torch.testing.assert_close(t.u(x), torch.tensor([[-1.0], [0.0], [1.0]]))


@pytest.mark.parametrize("case, bc_left, bc_right, expected", [
    (TIP, CLAMP, BCSpec(kind="neumann", P=0.6), 0.6),                          # P L / EA
    (replace(TIP, L=2.0), CLAMP, BCSpec(kind="neumann", P=0.6), 1.2),
    (TIP, BCSpec(kind="neumann", P=-1.0), BCSpec(kind="dirichlet", u=0.3), 1.3),  # left end counts too
    (TIP, CLAMP, BCSpec(kind="robin", alpha=10.0, g=2.0), 2.0),                  # Robin end force g / beta
    (get_case("body_force"), CLAMP, BCSpec(kind="neumann", P=0.0), 0.5),         # f L^2 / (2 EA)
    (TIP, CLAMP, BCSpec(kind="neumann", P=0.0), 1.0),                            # nothing loads the bar
])
def test_displacement_scale(case, bc_left, bc_right, expected):
    assert displacement_scale(case, bc_left, bc_right) == pytest.approx(expected)


@pytest.mark.slow
def test_tip_load_training_converges():
    """u = P x / EA; the PINN must reach < 1 % relative L2 error (seeds 0-2 give 1.3e-3 to 3.3e-3)."""
    P = 0.6
    t = _trainer(PINNConfig(epochs=1500, w_bc=100.0))
    for _ in range(t.cfg.epochs):
        t.step()
    x = torch.linspace(0.0, 1.0, 401).reshape(-1, 1)
    with torch.no_grad():
        u = t.u(x)
    assert torch.linalg.norm(u - P * x) / torch.linalg.norm(P * x) < 1e-2


# ---------------------------------------------------------------- material interfaces
HETERO = get_case("hetero")
TWO_LAYER = lambda x: torch.where(x < 0.5, torch.ones_like(x), 3.0 * torch.ones_like(x))
X_PAIR = torch.tensor([[0.5 - 1e-6], [0.5 + 1e-6]], dtype=torch.float64)


def test_interface_residual_vanishes_for_flux_continuous_field():
    """E = 1 | 3, A = 1, N = 1 on both sides: u' = 1 then 1/3."""
    u = lambda x: torch.where(x < 0.5, x, 0.5 + (x - 0.5) / 3.0)
    r = interface_residual(u, X_PAIR, TWO_LAYER, ONE)
    torch.testing.assert_close(r, torch.zeros_like(r))


def test_interface_residual_detects_a_smooth_field():
    """u = x has a continuous u', hence a force jump [[N]] = 3 - 1 = 2: a point load at x = 0.5."""
    r = interface_residual(lambda x: x, X_PAIR, TWO_LAYER, ONE)
    torch.testing.assert_close(r, torch.tensor([[2.0]], dtype=torch.float64))


def test_network_gets_one_kink_input_per_interface():
    assert _trainer(case=HETERO).model.net[0].in_features == 2
    assert _trainer(case=TIP).model.net[0].in_features == 1


@pytest.mark.slow
def test_hetero_training_matches_fem_and_keeps_the_force_continuous():
    """Example setup (u(0) = 0, Robin spring alpha = 10 at x = 1). Without the interface
    treatment the PINN converges to a smooth u with N jumping by 3x (rel. error ~1.5)."""
    bc_right = BCSpec(kind="robin", alpha=10.0, g=0.0)
    t = _trainer(PINNConfig(epochs=5000, w_bc=100.0, n_collocations=300, seed=1),
                 case=HETERO, bc_right=bc_right)
    for _ in range(t.cfg.epochs):
        t.step()

    fem = FEMConfig(N=2000, E_fn=HETERO.E, A_fn=HETERO.A, body_force_fn=HETERO.f,
                    interfaces=HETERO.interfaces)
    xf, uf = solve_1d_bar(fem, CLAMP, bc_right)
    x = torch.linspace(0.0, 1.0, 401, dtype=torch.float64)
    u_ref = torch.from_numpy(np.interp(x.numpy(), xf, uf)).reshape(-1, 1)
    with torch.no_grad():
        u = t.u(x.float().reshape(-1, 1)).double()
    assert torch.linalg.norm(u - u_ref) / torch.linalg.norm(u_ref) < 2e-2

    jump = interface_residual(t.u, t.x_iface, HETERO.E, HETERO.A).abs().item()
    i = np.searchsorted(xf, 0.5)
    N_ref = abs((uf[i] - uf[i - 1]) / (xf[i] - xf[i - 1]) * HETERO.A(xf[i - 1:i])[0])  # E = 1 left of 0.5
    assert jump < 2e-2 * N_ref


# ---------------------------------------------------------------- parametric u(x, P) and hybrid (data) loss
PRANGE = (0.2, 1.0)


def _tip_data(n=64, seed=0):
    """Noise-free samples of u = P x over the training range, as [x, P] -> u."""
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 2, generator=g) * torch.tensor([1.0, PRANGE[1] - PRANGE[0]]) + torch.tensor([0.0, PRANGE[0]])
    return X, X[:, :1] * X[:, 1:]


def test_parametric_network_takes_P_as_extra_input():
    assert _trainer(PINNConfig(P_range=PRANGE)).model.net[0].in_features == 2
    assert _trainer(PINNConfig(P_range=PRANGE), case=HETERO).model.net[0].in_features == 3


def test_parametric_output_scale_covers_the_whole_range():
    assert _trainer(PINNConfig(P_range=(-1.5, 1.0))).u_scale == pytest.approx(1.5)


def test_parametric_needs_a_neumann_right_end():
    with pytest.raises(ValueError, match="Neumann"):
        _trainer(PINNConfig(P_range=PRANGE), bc_right=BCSpec(kind="robin", alpha=1.0))


def test_data_loss_needs_a_parametric_model():
    with pytest.raises(ValueError, match="parametric"):
        PINNTrainer(PINNConfig(), TIP, CLAMP, BCSpec(kind="neumann", P=0.6), data=_tip_data())


@pytest.mark.parametrize("cfg, case, data, names", [
    (PINNConfig(), TIP, None, ["pde", "bc_left", "bc_right"]),
    (PINNConfig(), HETERO, None, ["pde", "bc_left", "bc_right", "interface"]),
    (PINNConfig(P_range=PRANGE, w_data=1.0), TIP, _tip_data(), ["pde", "bc_left", "bc_right", "data"]),
])
def test_loss_terms_are_named_and_weighted(cfg, case, data, names):
    t = PINNTrainer(cfg, case, CLAMP, BCSpec(kind="neumann", P=0.6), data=data)
    terms = {k: v.item() for k, v in t.compute_loss_terms().items()}
    logged = t.step()                                    # computed before the parameter update
    assert list(terms) == names and list(logged) == ["total"] + names
    expected = terms["pde"] + cfg.w_bc * sum(terms[k] for k in names if k.startswith(("bc", "inter"))) \
        + cfg.w_data * terms.get("data", 0.0)
    assert logged["total"] == pytest.approx(expected, rel=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("w_data, P_hi", [(0.0, 1.0), (1.0, 1.0), (1.0, 1.4)])
def test_parametric_tip_load_is_accurate_wherever_physics_is_enforced(w_data, P_hi):
    """Physics-only (w_data = 0) or hybrid u(x, P). Data covers P in [0.2, 1] only, but the
    residuals need no labels and are enforced on P_range = [0.2, P_hi]: with P_hi = 1.4 the
    model stays accurate at P = 1.2, beyond the data (measured 2e-3 to 9e-3 over 3 seeds;
    4e-2 to 2e-1 when P = 1.2 lies outside P_range). w_bc = 1 balances PDE and BC terms here."""
    data = _tip_data(n=400) if w_data else None
    t = PINNTrainer(PINNConfig(P_range=(PRANGE[0], P_hi), w_data=w_data, w_bc=1.0, epochs=3000),
                    TIP, CLAMP, BCSpec(kind="neumann", P=0.6), data=data)
    for _ in range(t.cfg.epochs):
        t.step()
    x = torch.linspace(0.0, 1.0, 401).reshape(-1, 1)
    for P in (0.3, 0.6, 0.9) + ((1.2,) if P_hi > 1.2 else ()):
        with torch.no_grad():
            u = t.u(x, torch.full_like(x, P))
        assert torch.linalg.norm(u - P * x) / torch.linalg.norm(P * x) < 2e-2, P
