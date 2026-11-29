"""run_pinn CLI: model name, parametric/hybrid options and log contents (a few epochs only)."""
import sys

import numpy as np

from src.experiments.data_gen import gen_dataset
from src.training import run_pinn


def test_hybrid_run_writes_a_named_log(monkeypatch, tmp_path):
    data = gen_dataset("tip_load", 4, 10, 0.2, 1.0, 0.0, 0, tmp_path)
    monkeypatch.setattr(sys, "argv", [
        "run_pinn", "--case", "tip_load", "--PL", "1.2", "--epochs", "4", "--snap-every", "2",
        "--P-range", "0.2", "1.4", "--n-P", "3", "--data", data, "--w-data", "1.0",
        "--name", "hybrid", "--out", str(tmp_path)])
    run_pinn.main()
    log = np.load(tmp_path / "hybrid_tip_load_trainlog.npz")
    assert list(log["loss_names"]) == ["total", "pde", "bc_left", "bc_right", "data"]
    assert log["losses"].shape == (4, 5) and list(log["snaps_epochs"]) == [2, 4]
    assert float(log["P"]) == 1.2 and list(log["P_range"]) == [0.2, 1.4]
    assert float(log["w_bc"]) == 50.0 and float(log["w_data"]) == 1.0      # for truthful legends
    assert list(log["data_P_range"]) == [0.2, 1.0]                         # from the dataset metadata
    assert not (tmp_path / "pinn_tip_load.npz").exists()          # no duplicate final-prediction file
