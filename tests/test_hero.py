"""Hero figure: every label is derived from what the run logged, so it cannot misdescribe it."""
import csv
import json

import numpy as np
import pytest

from src.visualization.hero_figure import loss_formula, make_hero, panel_title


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


def test_one_run_shows_all_models_with_their_errors(make_run):
    fig = make_hero([make_run("a", 0.6)], "tip_load")
    titles, legends = _titles(fig), " ".join(_legend_texts(fig))
    assert "P = 0.6, inside data range [0.2, 1]" in titles
    assert any("error during training" in t for t in titles)
    for label in ("PINN (physics only)", "hybrid PINN", "BB (data only)", "rel. L2"):
        assert label in legends
    suptitle = fig.get_suptitle()
    assert "tip load" in suptitle and not set("_|") & set(suptitle)    # cmr10: '_' -> accent, '|' -> dash


def test_two_runs_give_two_prediction_panels(make_run):
    fig = make_hero([make_run("a", 0.6), make_run("b", 1.2)], "tip_load")
    titles = _titles(fig)
    assert "P = 0.6, inside data range [0.2, 1]" in titles
    assert "P = 1.2, beyond data range [0.2, 1]" in titles


def test_runs_without_surrogates_are_supported(make_run):
    """hetero_robin: FEM + physics-only PINN, no tip load."""
    d = make_run("a", np.nan, models=("pinn",), case="hetero")
    fig = make_hero([d], "hetero")
    assert "BB" not in " ".join(_legend_texts(fig))
    assert "error during training" in _titles(fig) and "prediction" in _titles(fig)


def _metrics(tmp_path, case, errors=(0.01, 0.01)):
    """Sweep at M_ref/sigma_ref with one error per seed (PINN errors[k], BB and hybrid 2 errors[k])."""
    path = tmp_path / f"metrics_{case}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "M", "sigma", "seed", "P", "rel_L2"])
        w.writeheader()
        for seed, err in enumerate(errors):
            w.writerow(dict(model="pinn", M="", sigma="", seed=seed, P=0.6, rel_L2=err))
            for model in ("bb", "hybrid"):
                w.writerow(dict(model=model, M=40, sigma=0.02, seed=seed, P=0.6, rel_L2=2 * err))
    path.with_suffix(".json").write_text(json.dumps(dict(
        case=case, M_ref=40, sigma_ref=0.02, P_low=0.2, P_high=1.0, seeds=list(range(len(errors))))))
    return path


def test_sweep_panel_only_for_a_matching_case(tmp_path, make_run):
    run = make_run("a", 0.6)
    with_sweep = make_hero([run], "tip_load", metrics_csv=_metrics(tmp_path, "tip_load"))
    other_case = make_hero([run], "tip_load", metrics_csv=_metrics(tmp_path, "body_force"))
    assert any("sweep" in t for t in _titles(with_sweep))
    assert not any("sweep" in t for t in _titles(other_case))


def test_named_models_ignore_stale_logs_and_must_exist(make_run):
    d = make_run("a", np.nan, models=("pinn",), case="hetero")
    np.savez(d / "bb_trainlog.npz", x=np.zeros(3))           # old format, from another config
    fig = make_hero([d], "hetero", models=["pinn"])
    assert "BB" not in " ".join(_legend_texts(fig))
    with pytest.raises(FileNotFoundError, match="hybrid"):
        make_hero([d], "hetero", models=["pinn", "hybrid"])


def test_sweep_bars_span_the_seeds_without_going_below_zero(tmp_path, make_run):
    """mean - std < 0 for skewed seeds; on a log axis that drew bars down to 'zero error'."""
    errors = (1e-3, 1e-3, 1e-1)
    fig = make_hero([make_run("a", 0.6)], "tip_load", metrics_csv=_metrics(tmp_path, "tip_load", errors))
    ax = next(ax for ax in fig.axes if "sweep" in ax.get_title())
    ends = [y for c in ax.containers if hasattr(c, "lines") for seg in c.lines[2][0].get_segments()
            for _, y in seg]
    assert min(ends) == pytest.approx(1e-3) and max(ends) == pytest.approx(2e-1)    # min .. max
    assert "median" in ax.get_title()
