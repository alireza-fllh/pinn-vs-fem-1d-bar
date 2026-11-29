"""Data-efficiency / noise sweep: bookkeeping only (networks train for 2 epochs)."""
import csv
import json
import sys
from collections import Counter

import pytest

from src.core import pinn as pinn_module
from src.experiments import sweep_metrics
from src.visualization import plot_metrics


@pytest.fixture
def tiny_sweep(tmp_path, monkeypatch):
    built = Counter()
    init = pinn_module.PINNTrainer.__init__
    def counting_init(self, cfg, case, bc_left, bc_right, data=None):
        built["hybrid" if data is not None else "pinn"] += 1
        init(self, cfg, case, bc_left, bc_right, data)
    monkeypatch.setattr(pinn_module.PINNTrainer, "__init__", counting_init)

    args = sweep_metrics.build_parser().parse_args([
        "--M-list", "5", "10", "--sigma-list", "0.0", "0.01", "--M-ref", "10", "--sigma-ref", "0.01",
        "--seeds", "0", "1", "--P-eval", "0.6", "1.2", "--n-configs", "4",
        "--pinn-epochs", "2", "--bb-epochs", "2", "--n-P", "3",
        "--supervised-out", str(tmp_path / "sup"), "--out", str(tmp_path / "sweep")])
    csv_path = sweep_metrics.run_sweep(args)
    with open(csv_path) as fh:
        rows = list(csv.DictReader(fh))
    return csv_path, rows, built


def test_each_setting_is_run_once(tiny_sweep):
    _, rows, built = tiny_sweep
    keys = [(r["model"], r["M"], r["sigma"], r["seed"], r["P"]) for r in rows]
    assert len(keys) == len(set(keys))
    pairs = {(r["M"], r["sigma"]) for r in rows if r["model"] == "bb"}
    assert pairs == {("5", "0.01"), ("10", "0.01"), ("10", "0.0")}       # (10, 0.01) only once
    assert len(rows) == 2 * 3 * 2 * 2 + 2 * 2                            # bb+hybrid, + pinn


def test_physics_only_pinn_is_trained_once_per_seed_and_has_no_data_settings(tiny_sweep):
    _, rows, built = tiny_sweep
    assert built == {"pinn": 2, "hybrid": 3 * 2}
    pinn_rows = [r for r in rows if r["model"] == "pinn"]
    assert len(pinn_rows) == 2 * 2 and all(r["M"] == r["sigma"] == "" for r in pinn_rows)


def test_errors_are_finite_relative_errors_at_every_requested_P(tiny_sweep):
    _, rows, _ = tiny_sweep
    assert {r["P"] for r in rows} == {"0.6", "1.2"}
    assert all(0.0 < float(r["rel_L2"]) < float("inf") for r in rows)


def test_settings_are_saved_next_to_the_metrics(tiny_sweep):
    csv_path, _, _ = tiny_sweep
    cfg = json.loads(csv_path.with_suffix(".json").read_text())
    assert cfg["M_ref"] == 10 and cfg["sigma_ref"] == 0.01 and cfg["P_high"] == 1.0


def test_metrics_plot_is_written(tiny_sweep, monkeypatch, tmp_path):
    csv_path, _, _ = tiny_sweep
    monkeypatch.setattr(sys, "argv", ["plot_metrics", "--csv", str(csv_path), "--out", str(tmp_path)])
    plot_metrics.main()
    assert (tmp_path / "sweep.png").stat().st_size > 0


def _skewed_metrics(tmp_path):
    """Three seeds with errors 1e-3, 1e-3, 1e-1 everywhere: mean - std < 0."""
    path = tmp_path / "metrics.csv"
    errors = (1e-3, 1e-3, 1e-1)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "M", "sigma", "seed", "P", "rel_L2"])
        w.writeheader()
        for P in (0.6, 1.2):
            for seed, err in enumerate(errors):
                w.writerow(dict(model="pinn", M="", sigma="", seed=seed, P=P, rel_L2=err))
                for model in ("bb", "hybrid"):
                    for M, sigma in ((5, 0.02), (40, 0.02), (40, 0.0)):
                        w.writerow(dict(model=model, M=M, sigma=sigma, seed=seed, P=P, rel_L2=err))
    path.with_suffix(".json").write_text(json.dumps(dict(
        M_ref=40, sigma_ref=0.02, P_low=0.2, P_high=1.0, P_range=[0.2, 1.4], seeds=[0, 1, 2])))
    return path


def test_sweep_plot_bands_are_seed_ranges_and_labels_stay_clear(tmp_path):
    fig = plot_metrics.plot_sweep(_skewed_metrics(tmp_path), tmp_path)
    assert (tmp_path / "sweep.png").stat().st_size > 0
    lows = [path.vertices[:, 1].min() for ax in fig.axes for c in ax.collections   # model bands
            for path in c.get_paths()]
    lows += [patch.get_bbox().y0 for ax in fig.axes for patch in ax.patches]       # PINN band
    assert min(lows) == pytest.approx(1e-3)                        # seed minimum, never mean - std
    assert fig.legends and not any(ax.get_legend() for ax in fig.axes)   # legend outside the data
    assert all(ax.get_xlabel() for ax in fig.axes)                 # every panel says what x is
    assert "median" in fig.get_suptitle()
