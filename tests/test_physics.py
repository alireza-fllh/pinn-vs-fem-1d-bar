"""Case definitions: one source of truth for E(x), A(x), f(x), usable by FEM (NumPy) and PINN (Torch)."""
import math

import numpy as np
import pytest
import torch

from src.core import CASES, Case, get_case

X = np.linspace(0.0, 1.0, 101)


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", ["E", "A", "f"])
def test_numpy_and_torch_agree(name, field):
    fn = getattr(get_case(name), field)
    u_np = fn(X)
    u_t = fn(torch.from_numpy(X))
    assert isinstance(u_np, np.ndarray) and isinstance(u_t, torch.Tensor)
    assert u_np.shape == u_t.shape == X.shape
    assert u_t.dtype == torch.float64          # input precision is preserved
    np.testing.assert_array_equal(u_np, u_t.numpy())


@pytest.mark.parametrize("name", sorted(CASES))
def test_stiffness_and_area_are_positive(name):
    case = get_case(name)
    assert np.all(case.E(X) > 0) and np.all(case.A(X) > 0)


@pytest.mark.parametrize("name", sorted(CASES))
def test_declared_interfaces_are_the_only_jumps_in_EA(name):
    """Downstream solvers rely on `interfaces` to place nodes / enforce flux continuity."""
    case = get_case(name)
    x = np.linspace(0.0, case.L, 2001)
    EA = case.E(x) * case.A(x)
    jumps = x[1:][np.abs(np.diff(EA)) > 1e-2]  # smooth parts change by ~1e-3 per step
    np.testing.assert_allclose(jumps, case.interfaces, atol=x[1] - x[0])


def test_hetero_definition():
    case = get_case("hetero")
    assert case.interfaces == (0.5,)
    np.testing.assert_allclose(case.E(np.array([0.25, 0.75])), [1.0, 3.0])
    np.testing.assert_allclose(case.A(np.array([0.0, 1.0])), [1.0, 1.5])
    np.testing.assert_allclose(case.f(np.array([0.25])), [2.0 * math.sin(math.pi / 2)])


def test_registry_is_consistent():
    assert set(CASES) == {"body_force", "tip_load", "hetero"}
    for name, case in CASES.items():
        assert isinstance(case, Case) and case.name == name and get_case(name) is case


def test_unknown_case_names_the_valid_ones():
    with pytest.raises(ValueError, match="body_force"):
        get_case("nope")


def test_case_is_immutable():
    with pytest.raises(AttributeError):
        get_case("tip_load").L = 2.0
