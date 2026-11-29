"""Supervised datasets: FEM solutions of a case under a varying tip load P, plus label noise."""
import json

import numpy as np
import pytest

from src.core import BCSpec, FEMConfig, get_case, solve_1d_bar
from src.experiments.data_gen import gen_dataset


def _gen(tmp_path, case="tip_load", sigma=0.0, seed=0, n_configs=5, n_points=20):
    path = gen_dataset(case, n_configs=n_configs, n_points=n_points, P_low=0.2, P_high=1.0,
                       sigma=sigma, seed=seed, outdir=tmp_path)
    return path, np.load(path)          # no allow_pickle: metadata must be plain data


def test_layout_and_ranges(tmp_path):
    path, d = _gen(tmp_path)
    assert d["X"].shape == (100, 2) and d["Y"].shape == (100, 1) and d["Ps"].shape == (5,)
    assert np.all((0.2 <= d["Ps"]) & (d["Ps"] <= 1.0))
    assert np.all((0.0 <= d["X"][:, 0]) & (d["X"][:, 0] <= 1.0))
    assert set(np.unique(d["X"][:, 1])) == set(d["Ps"])
    assert "tip_load" in str(path)


def test_labels_solve_the_chosen_case(tmp_path):
    """Body force + tip load: -u'' = 1, u(0) = 0, u'(1) = P  ->  u = x - x^2/2 + P x."""
    _, d = _gen(tmp_path, case="body_force")
    x, P = d["X"][:, 0], d["X"][:, 1]
    np.testing.assert_allclose(d["Y"][:, 0], x - x**2 / 2 + P * x, atol=1e-6)


def test_labels_resolve_material_interfaces(tmp_path):
    case = get_case("hetero")
    _, d = _gen(tmp_path, case="hetero", n_configs=1)
    P = float(d["Ps"][0])
    cfg = FEMConfig(N=200, E_fn=case.E, A_fn=case.A, body_force_fn=case.f, interfaces=case.interfaces)
    xf, uf = solve_1d_bar(cfg, BCSpec(kind="dirichlet"), BCSpec(kind="neumann", P=P))
    np.testing.assert_allclose(d["Y"][:, 0], np.interp(d["X"][:, 0], xf, uf), atol=1e-6)


def test_seed_makes_datasets_reproducible(tmp_path):
    _, a = _gen(tmp_path / "a", sigma=0.02, seed=3)
    _, b = _gen(tmp_path / "b", sigma=0.02, seed=3)
    _, c = _gen(tmp_path / "c", sigma=0.02, seed=4)
    assert np.array_equal(a["Y"], b["Y"]) and not np.array_equal(a["Y"], c["Y"])


def test_label_noise_has_the_requested_std(tmp_path):
    _, clean = _gen(tmp_path / "clean", n_configs=40, n_points=200)
    _, noisy = _gen(tmp_path / "noisy", sigma=0.05, n_configs=40, n_points=200)
    assert np.array_equal(clean["X"], noisy["X"])     # noise is drawn after sampling
    assert np.std(noisy["Y"] - clean["Y"]) == pytest.approx(0.05, rel=0.05)


def test_metadata_is_json(tmp_path):
    _, d = _gen(tmp_path, sigma=0.02, seed=1)
    meta = json.loads(str(d["meta"]))
    assert meta == dict(case="tip_load", P_low=0.2, P_high=1.0, n_configs=5, n_points=20,
                        sigma=0.02, seed=1)
