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
    del cfg["fem"]["PL"], cfg["dataset"], cfg["bb"]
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
