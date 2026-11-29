"""YAML pipeline runner (dry runs only: commands are printed, nothing is trained)."""
import sys
from pathlib import Path

import pytest
import yaml

from src.experiments import run_from_config

EXAMPLES = sorted(Path("examples").glob("*.yaml"))


def _dry_run(cfg_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_from_config", "--cfg", str(cfg_path), "--dry-run"])
    run_from_config.main()
    return capsys.readouterr().out


def _write(tmp_path, cfg):
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("cfg_path", EXAMPLES, ids=lambda p: p.stem)
def test_every_example_dry_runs(cfg_path, monkeypatch, capsys, tmp_path):
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["outdir"] = str(tmp_path)                        # keep the repo clean
    out = _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)
    assert "src.training.run_fem" in out and "src.training.run_pinn" in out


def test_surrogate_stages_use_the_case_and_its_tip_load(monkeypatch, capsys, tmp_path):
    cfg = yaml.safe_load(Path("examples/body_force.yaml").read_text())
    cfg["outdir"] = str(tmp_path)
    out = _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)
    data_line = next(l for l in out.splitlines() if "data_gen" in l)
    bb_line = next(l for l in out.splitlines() if "train_blackbox" in l)
    assert "--case body_force" in data_line and "dataset_body_force_" in bb_line
    assert f"--p-eval {cfg['fem']['PL']}" in bb_line


def test_surrogates_without_a_tip_load_are_refused(monkeypatch, capsys, tmp_path):
    cfg = yaml.safe_load(Path("examples/hetero_robin.yaml").read_text())
    cfg["outdir"] = str(tmp_path)
    cfg["dataset"] = dict(n_configs=4, M=4, P_low=0.2, P_high=1.0, sigma=0.0)
    cfg["bb"] = dict(epochs=1)
    with pytest.raises(SystemExit, match="Neumann"):
        _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)


def _tip_cfg(tmp_path):
    cfg = yaml.safe_load(Path("examples/tip_load_inrange.yaml").read_text())
    cfg["outdir"] = str(tmp_path)
    return cfg


@pytest.mark.parametrize("section", [None, "fem", "pinn", "dataset", "bb", "hero"])
def test_unknown_keys_fail_loudly(section, monkeypatch, capsys, tmp_path):
    cfg = _tip_cfg(tmp_path)
    (cfg if section is None else cfg[section])["epoch"] = 10       # typo of 'epochs'
    with pytest.raises(SystemExit, match="'epoch'"):
        _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)


def test_commands_use_the_running_interpreter(monkeypatch, capsys, tmp_path):
    out = _dry_run(_write(tmp_path, _tip_cfg(tmp_path)), monkeypatch, capsys)
    cmds = [l for l in out.splitlines() if l.startswith("[run]")]
    assert cmds and all(l.split()[1] == sys.executable for l in cmds)


def test_robin_and_bb_settings_are_forwarded(monkeypatch, capsys, tmp_path):
    cfg = _tip_cfg(tmp_path)
    cfg["fem"].update(right_type="robin", alphaL=10.0, gL=0.5)
    del cfg["fem"]["PL"], cfg["dataset"], cfg["bb"], cfg["hybrid"], cfg["pinn"]["P_range"]
    out = _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)
    for stage in ("run_fem", "run_pinn"):
        line = next(l for l in out.splitlines() if stage in l)
        assert "--alphaL 10.0" in line and "--gL 0.5" in line

    cfg = _tip_cfg(tmp_path)
    cfg["bb"].update(seed=7, batch=64)
    out = _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)
    bb_line = next(l for l in out.splitlines() if "train_blackbox" in l)
    assert "--seed 7" in bb_line and "--batch 64" in bb_line


def test_bb_without_dataset_is_an_error(monkeypatch, capsys, tmp_path):
    cfg = _tip_cfg(tmp_path)
    del cfg["dataset"]
    with pytest.raises(SystemExit, match="dataset"):
        _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)


def _surrogate_cfg(tmp_path):
    cfg = _tip_cfg(tmp_path)
    cfg["pinn"].update(P_range=[0.2, 1.4], n_P=7, w_bc=1, epochs=3000)
    cfg["hybrid"] = dict(w_data=2.0, epochs=4000)
    return cfg


def _line(out, needle):
    return next(l for l in out.splitlines() if needle in l)


def test_parametric_pinn_and_hybrid_commands(monkeypatch, capsys, tmp_path):
    cfg = _surrogate_cfg(tmp_path)
    out = _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)
    pinn = _line(out, "--name pinn")
    hybrid = _line(out, "--name hybrid")
    assert "--P-range 0.2 1.4" in pinn and "--n-P 7" in pinn and "--data" not in pinn
    assert "--P-range 0.2 1.4" in hybrid and "--epochs 4000" in hybrid          # override
    assert "--w-data 2.0" in hybrid and "--data data/supervised/dataset_tip_load_" in hybrid
    stages = [l.split()[3] for l in out.splitlines() if l.startswith("[run]")]
    assert stages.index("src.experiments.data_gen") < stages.index("src.training.run_pinn", 2)


@pytest.mark.parametrize("change, message", [
    (lambda c: c.pop("dataset") and c.pop("bb"), "dataset"),
    (lambda c: c["pinn"].pop("P_range"), "P_range"),
    (lambda c: c["fem"].update(right_type="robin", alphaL=1.0), "Neumann"),
])
def test_invalid_surrogate_setups_are_refused(change, message, monkeypatch, capsys, tmp_path):
    cfg = _surrogate_cfg(tmp_path)
    change(cfg)
    with pytest.raises(SystemExit, match=message):
        _dry_run(_write(tmp_path, cfg), monkeypatch, capsys)


def test_hero_uses_a_metrics_file_only_when_configured(monkeypatch, capsys, tmp_path):
    """A global metrics.csv from another experiment must not leak into this figure."""
    metrics = tmp_path / "metrics.csv"
    metrics.write_text("exp,P,M,sigma,seed,model,rel_L2\n")
    monkeypatch.chdir(tmp_path)                       # make data/outputs/metrics.csv exist here
    (tmp_path / "data/outputs").mkdir(parents=True)
    (tmp_path / "data/outputs/metrics.csv").write_text("stale")
    cfg = yaml.safe_load((Path(__file__).parents[1] / "examples/tip_load_inrange.yaml").read_text())
    cfg["outdir"] = str(tmp_path / "out")
    assert "--metrics-csv" not in _line(_dry_run(_write(tmp_path, cfg), monkeypatch, capsys), "hero_figure")
    cfg["hero"]["metrics_csv"] = str(metrics)
    assert f"--metrics-csv {metrics}" in _line(_dry_run(_write(tmp_path, cfg), monkeypatch, capsys), "hero_figure")


def test_hero_reads_the_run_directory(monkeypatch, capsys, tmp_path):
    cfg = yaml.safe_load(Path("examples/hetero_robin.yaml").read_text())
    cfg["outdir"] = str(tmp_path)
    hero = _line(_dry_run(_write(tmp_path, cfg), monkeypatch, capsys), "hero_figure")
    assert f"--run {tmp_path}" in hero and "--case hetero" in hero


@pytest.mark.parametrize("cfg_path, models", [
    ("examples/hetero_robin.yaml", "pinn"),
    ("examples/tip_load_inrange.yaml", "pinn hybrid bb"),
])
def test_hero_plots_only_the_models_the_config_trains(cfg_path, models, monkeypatch, capsys, tmp_path):
    """A log left in outdir by an earlier config (e.g. an old bb_trainlog.npz) must not be plotted."""
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    cfg["outdir"] = str(tmp_path)
    hero = _line(_dry_run(_write(tmp_path, cfg), monkeypatch, capsys), "hero_figure")
    assert hero.endswith(f"--models {models}") or f"--models {models} " in hero


SURROGATE_EXAMPLES = [p for p in EXAMPLES if "dataset" in yaml.safe_load(p.read_text())]


@pytest.mark.parametrize("cfg_path", SURROGATE_EXAMPLES, ids=lambda p: p.stem)
def test_examples_train_like_the_sweep(cfg_path):
    """An example is one point of the sweep: same models, budgets and data, so they can't disagree."""
    from src.experiments.sweep_metrics import build_parser
    sweep = build_parser().parse_args([])
    cfg = yaml.safe_load(cfg_path.read_text())
    pinn, bb, ds = cfg["pinn"], cfg["bb"], cfg["dataset"]
    assert (pinn["epochs"], pinn["w_bc"], pinn["lr"], pinn["ncol"], pinn["P_range"], pinn["n_P"]) == \
        (sweep.pinn_epochs, sweep.pinn_wbc, sweep.pinn_lr, sweep.pinn_ncol, sweep.P_range, sweep.n_P)
    assert cfg["hybrid"]["w_data"] == sweep.w_data
    assert (bb["epochs"], bb["lr"], bb["width"], bb["depth"]) == \
        (sweep.bb_epochs, sweep.bb_lr, sweep.bb_width, sweep.bb_depth)
    assert (ds["n_configs"], ds["M"], ds["sigma"], ds["P_low"], ds["P_high"]) == \
        (sweep.n_configs, sweep.M_ref, sweep.sigma_ref, sweep.P_low, sweep.P_high)
