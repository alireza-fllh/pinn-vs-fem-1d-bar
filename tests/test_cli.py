"""Shared boundary-condition CLI options of run_fem / run_pinn."""
import argparse

import pytest

from src.core import BCSpec, get_case
from src.training.cli import add_bc_args, bcs_from_args


def _parse(*argv, case="tip_load"):
    ap = argparse.ArgumentParser()
    add_bc_args(ap)
    return bcs_from_args(ap.parse_args(list(argv)), get_case(case))


def test_defaults_clamp_the_left_end_and_apply_the_case_tip_load():
    assert _parse() == (BCSpec(kind="dirichlet", u=0.0), BCSpec(kind="neumann", P=1.0))


def test_neumann_without_a_value_uses_the_case_tip_load():
    assert _parse("--right-type", "neumann")[1] == BCSpec(kind="neumann", P=1.0)


@pytest.mark.parametrize("side, flags", [(0, ["--left-type", "robin", "--alpha0", "2", "--beta0", "0.5", "--g0", "1"]),
                                         (1, ["--right-type", "robin", "--alphaL", "2", "--betaL", "0.5", "--gL", "1"])])
def test_robin_coefficients_reach_the_right_end(side, flags):
    assert _parse(*flags)[side] == BCSpec(kind="robin", alpha=2.0, beta=0.5, g=1.0)


def test_explicit_values_win():
    left, right = _parse("--u0", "0.1", "--PL", "0.6")
    assert left.u == 0.1 and right.P == 0.6
