"""Black-box MLP: checkpoints carry their architecture, and an epoch is one pass over the data."""
import json

import numpy as np
import pytest
import torch

from src.core import BBConfig, BBNet, load_bb, train_bb


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(0, 1, 100), rng.uniform(0.2, 1.0, 100)].astype(np.float32)
    path = tmp_path / "ds.npz"
    np.savez(path, X=X, Y=(X[:, :1] * X[:, 1:]).astype(np.float32),
             meta=json.dumps(dict(P_low=0.2, P_high=1.0)))
    return path


def test_checkpoint_round_trips_a_non_default_architecture(dataset, tmp_path):
    cfg = BBConfig(width=16, depth=3, epochs=2, snap_every=1)
    model = train_bb(dataset, cfg, tmp_path / "bb.pt", tmp_path / "log.npz")
    loaded = load_bb(tmp_path / "bb.pt")
    X = torch.rand(10, 2)
    with torch.no_grad():
        torch.testing.assert_close(loaded(X), model(X))
    assert not loaded.training


def test_an_epoch_is_one_pass_over_the_data(dataset, tmp_path, monkeypatch):
    rows = []
    forward = BBNet.forward
    def counting_forward(self, x):
        rows.append(len(x))
        return forward(self, x)
    monkeypatch.setattr(BBNet, "forward", counting_forward)

    cfg = BBConfig(batch=32, epochs=3, snap_every=10)      # no snapshot inside 3 epochs
    train_bb(dataset, cfg, tmp_path / "bb.pt", tmp_path / "log.npz")
    assert rows == [32, 32, 32, 4] * 3


def test_log_has_one_row_per_epoch_with_named_columns(dataset, tmp_path):
    cfg = BBConfig(epochs=4, snap_every=2, p_eval=0.6)
    train_bb(dataset, cfg, tmp_path / "bb.pt", tmp_path / "log.npz")
    log = np.load(tmp_path / "log.npz")
    assert list(log["loss_names"]) == ["total", "data"]
    assert log["losses"].shape == (4, 2)
    assert list(log["snaps_epochs"]) == [2, 4] and log["snaps"].shape == (2, log["x"].size)
    assert list(log["data_P_range"]) == [0.2, 1.0]
