"""relative_l2: ||u - u_ref||_L2 / ||u_ref||_L2 on the prediction grid (trapezoid rule)."""
import numpy as np
import pytest

from src.core import relative_l2

X = np.linspace(0.0, 1.0, 401)


def test_exact_prediction_has_zero_error():
    assert relative_l2(X, X**2, X, X**2) == 0.0


def test_is_scale_invariant():
    """A 10 % uniform over-prediction is a 10 % error whatever the load magnitude."""
    for P in (0.3, 1.2, 50.0):
        assert relative_l2(X, 1.1 * P * X, X, P * X) == pytest.approx(0.1)


def test_reference_is_interpolated_onto_the_prediction_grid():
    """Piecewise-linear reference on 11 nodes is exact for u = x."""
    x_ref = np.linspace(0.0, 1.0, 11)
    assert relative_l2(X, 1.1 * X, x_ref, x_ref) == pytest.approx(0.1)


def test_matches_the_continuous_norm():
    """u_ref = x, u = x + c: ||c|| / ||x|| = c / sqrt(1/3)."""
    assert relative_l2(X, X + 0.01, X, X) == pytest.approx(0.01 * np.sqrt(3.0), rel=1e-5)


def test_zero_reference_is_rejected():
    with pytest.raises(ValueError, match="zero"):
        relative_l2(X, X, X, np.zeros_like(X))
