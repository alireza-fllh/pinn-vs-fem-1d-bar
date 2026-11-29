"""Hero figure: every label is derived from what the run logged, so it cannot misdescribe it."""
import csv
import json

import numpy as np
import pytest

from src.visualization.hero_figure import loss_formula, make_hero, panel_title

X = np.linspace(0.0, 1.0, 401)


def _log(names, **meta):
    return dict(loss_names=np.array(names), **meta)


def _run(tmp_path, name, P, models=("pinn", "hybrid", "bb"), case="tip_load"):
    """Synthetic run directory: FEM u = P x and three noisy predictions with decaying error."""
    d = tmp_path / name
    d.mkdir()
    np.savetxt(d / f"fem_{case}.csv", np.c_[X, P * X], delimiter=",", header="x,u", comments="")
    epochs = np.arange(20, 201, 20)
    snaps = np.stack([P * X * (1 + 0.5 / e) for e in epochs])
    common = dict(x=X, snaps=snaps, snaps_epochs=epochs, P=P, losses=np.ones((200, 2)))
    logs = {
        "pinn": _log(["total", "pde", "bc_left", "bc_right"], w_bc=1.0, w_data=0.0, P_range=[0.2, 1.4]),
        "hybrid": _log(["total", "pde", "bc_left", "bc_right", "data"], w_bc=1.0, w_data=2.0,
                       P_range=[0.2, 1.4], data_P_range=[0.2, 1.0]),
        "bb": _log(["total", "data"], data_P_range=[0.2, 1.0]),
    }
    for m in models:
        path = d / ("bb_trainlog.npz" if m == "bb" else f"{m}_{case}_trainlog.npz")
        np.savez(path, **common, **logs[m])
    return d


def _titles(fig):
    return [ax.get_title() for ax in fig.axes]


def _legend_texts(fig):
    return [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]


def test_physics_only_loss_has_no_data_term():
    """The old legend claimed L_data for the PINN, which never saw data."""
    pinn = loss_formula(["total", "pde", "bc_left", "bc_right"], w_bc=1.0, w_data=0.0)
    assert "data" not in pinn and "PDE" in pinn and "BC" in pinn
    hybrid = loss_formula(["total", "pde", "bc_left", "bc_right", "data"], w_bc=1.0, w_data=2.0)
    assert "data" in hybrid and "2" in hybrid
    assert loss_formula(["total", "data"]) == r"$\mathcal{L}_{\mathrm{data}}$"
    assert "[[N]]" in loss_formula(["total", "pde", "bc_left", "bc_right", "interface"], w_bc=100.0)


@pytest.mark.parametrize("P, data_range, expected", [
    (0.6, (0.2, 1.0), "inside data range"),
    (1.2, (0.2, 1.0), "beyond data range"),
    (0.6, None, None),
    (float("nan"), None, None),
])
def test_panel_title_states_where_P_lies(P, data_range, expected):
    title = panel_title(P, data_range)
    if expected:
        assert expected in title and f"{P:g}" in title
    else:
        assert "range" not in title


def test_one_run_shows_all_models_with_their_errors(tmp_path):
    fig = make_hero([_run(tmp_path, "a", 0.6)], "tip_load")
    titles, legends = _titles(fig), " ".join(_legend_texts(fig))
    assert "P = 0.6, inside data range [0.2, 1]" in titles
    assert any("error during training" in t for t in titles)
    for label in ("PINN (physics only)", "hybrid PINN", "BB (data only)", "rel. L2"):
        assert label in legends
    suptitle = fig.get_suptitle()
    assert "tip load" in suptitle and not set("_|") & set(suptitle)    # cmr10: '_' -> accent, '|' -> dash


def test_two_runs_give_two_prediction_panels(tmp_path):
    fig = make_hero([_run(tmp_path, "a", 0.6), _run(tmp_path, "b", 1.2)], "tip_load")
    titles = _titles(fig)
    assert "P = 0.6, inside data range [0.2, 1]" in titles
    assert "P = 1.2, beyond data range [0.2, 1]" in titles


def test_runs_without_surrogates_are_supported(tmp_path):
    """hetero_robin: FEM + physics-only PINN, no P."""
    d = _run(tmp_path, "a", 0.6, models=("pinn",), case="hetero")
    for log in d.glob("*.npz"):                       # Robin right end: no tip load
        np.savez(log, **{**dict(np.load(log)), "P": np.nan})
    fig = make_hero([d], "hetero")
    assert "BB" not in " ".join(_legend_texts(fig))
    assert "error during training" in _titles(fig) and "prediction" in _titles(fig)


def _metrics(tmp_path, case):
    path = tmp_path / f"metrics_{case}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "M", "sigma", "seed", "P", "rel_L2"])
        w.writeheader()
        for seed in (0, 1):
            w.writerow(dict(model="pinn", M="", sigma="", seed=seed, P=0.6, rel_L2=0.01))
            for model in ("bb", "hybrid"):
                w.writerow(dict(model=model, M=40, sigma=0.02, seed=seed, P=0.6, rel_L2=0.02))
    path.with_suffix(".json").write_text(json.dumps(dict(
        case=case, M_ref=40, sigma_ref=0.02, P_low=0.2, P_high=1.0, seeds=[0, 1])))
    return path


def test_sweep_panel_only_for_a_matching_case(tmp_path):
    run = _run(tmp_path, "a", 0.6)
    with_sweep = make_hero([run], "tip_load", metrics_csv=_metrics(tmp_path, "tip_load"))
    other_case = make_hero([run], "tip_load", metrics_csv=_metrics(tmp_path, "body_force"))
    assert any("sweep" in t for t in _titles(with_sweep))
    assert not any("sweep" in t for t in _titles(other_case))
