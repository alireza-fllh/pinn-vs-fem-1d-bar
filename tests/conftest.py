"""Shared pytest configuration.

Tests marked ``@pytest.mark.slow`` (e.g. network training to a tolerance) are
skipped by default so the suite stays fast; run them with ``pytest --runslow``.
"""
import numpy as np
import pytest


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False,
                     help="also run tests marked as slow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip_slow = pytest.mark.skip(reason="slow: use --runslow to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)


@pytest.fixture
def make_run(tmp_path):
    """Factory for a synthetic run directory as written by run_from_config.

    FEM u = P x (u = x when P is NaN, i.e. no tip load); each model logs snapshots
    u (1 + 0.5/epoch) at `epochs[model]` (default: every 20 epochs up to 200).
    """
    loss_names = {"pinn": ["total", "pde", "bc_left", "bc_right"],
                  "hybrid": ["total", "pde", "bc_left", "bc_right", "data"],
                  "bb": ["total", "data"]}
    meta = {"pinn": dict(w_bc=1.0, w_data=0.0, P_range=[0.2, 1.4]),
            "hybrid": dict(w_bc=1.0, w_data=2.0, P_range=[0.2, 1.4], data_P_range=[0.2, 1.0]),
            "bb": dict(data_P_range=[0.2, 1.0])}

    def make(name, P, models=("pinn", "hybrid", "bb"), case="tip_load", epochs=None):
        d = tmp_path / name
        d.mkdir()
        x = np.linspace(0.0, 1.0, 401)
        u = (1.0 if np.isnan(P) else P) * x
        np.savetxt(d / f"fem_{case}.csv", np.c_[x, u], delimiter=",", header="x,u", comments="")
        for m in models:
            ep = np.asarray((epochs or {}).get(m, np.arange(20, 201, 20)))
            snaps = np.stack([u * (1 + 0.5 / e) for e in ep])
            path = d / ("bb_trainlog.npz" if m == "bb" else f"{m}_{case}_trainlog.npz")
            np.savez(path, x=x, snaps=snaps, snaps_epochs=ep, P=P, losses=np.ones((int(ep[-1]), 2)),
                     loss_names=np.array(loss_names[m]), **meta[m])
        return d

    return make
