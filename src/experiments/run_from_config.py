"""
Configuration-driven experiment pipeline orchestrator.

Executes complete PINN vs FEM comparison experiments from YAML configuration files,
coordinating FEM solving, PINN training, dataset generation, black-box training,
and visualization generation in a reproducible and automated workflow.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import yaml


def run(cmd_list, dry=False):
    """
    Execute a command with optional dry-run mode.

    Args:
        cmd_list: List of command arguments to execute
        dry: If True, only print the command without executing

    Returns:
        Return code from subprocess execution (0 for dry runs)
    """
    cmd_str = " ".join(shlex.quote(str(x)) for x in cmd_list)
    print(f"[run] {cmd_str}")
    if dry:
        return 0
    return subprocess.run(cmd_list, check=True).returncode

def add_if(d: dict, key: str, flag: str, target: list):
    """
    Conditionally add command-line flag and value to target list.

    Args:
        d: Dictionary to check for key presence
        key: Key to look for in dictionary
        flag: Command-line flag to add (e.g., "--alpha0")
        target: Target list to append flag and value to
    """
    if key in d and d[key] is not None:
        target += [flag, str(d[key])]

def build_dataset_path(case: str, ds_cfg: dict) -> str:
    """
    Generate dataset file path based on configuration parameters.

    Constructs standardized dataset filename following the naming convention
    used by data_gen.py for consistent file organization.

    Args:
        case: Benchmark case name
        ds_cfg: Dataset configuration dictionary with keys:
            P_low, P_high: Load parameter range
            n_configs: Number of parameter configurations
            M: Number of spatial points per configuration
            sigma: Noise level
            seed: Random seed (optional, defaults to 0)

    Returns:
        Standardized dataset file path string
    """
    # Must match the naming scheme of data_gen.gen_dataset
    P_low, P_high = ds_cfg["P_low"], ds_cfg["P_high"]
    n_cfg, M = ds_cfg["n_configs"], ds_cfg["M"]
    sigma = ds_cfg["sigma"]
    seed = ds_cfg.get("seed", 0)
    return f"data/supervised/dataset_{case}_P_{P_low:.2f}_{P_high:.2f}_N{n_cfg}_M{M}_sigma{sigma:.3f}_seed{seed}.npz"

BC_KEYS = ["u0", "uL", "P0", "PL", "alpha0", "beta0", "g0", "alphaL", "betaL", "gL"]
ALLOWED = {
    "top": {"outdir", "fem", "pinn", "dataset", "bb", "hero"},
    "fem": {"case", "left_type", "right_type", *BC_KEYS},
    "pinn": {"epochs", "w_bc", "lr", "ncol", "width", "depth", "seed", "snap",
             "normalize_x", "normalize_u"},
    "dataset": {"n_configs", "M", "P_low", "P_high", "sigma", "seed"},
    "bb": {"epochs", "lr", "width", "depth", "snap", "batch", "seed"},
    "hero": {"enabled", "metrics_csv"},
}


def validate(cfg: dict) -> None:
    """Exit on keys the pipeline would otherwise silently ignore (e.g. typos)."""
    sections = [("top", cfg)] + [(k, v) for k, v in cfg.items() if k in ALLOWED and k != "top"]
    for name, section in sections:
        unknown = set(section) - ALLOWED[name]
        if unknown:
            sys.exit(f"[error] unknown key(s) {sorted(unknown)} in '{name}'; allowed: {sorted(ALLOWED[name])}")


def main():
    """
    Run FEM, PINN, dataset, black-box and hero-figure stages from a YAML config.

    Each stage is a subprocess of the corresponding CLI (same interpreter); unknown
    YAML keys are rejected up front. Sections: fem (case, BCs), pinn, dataset, bb, hero.
    """
    ap = argparse.ArgumentParser(description="Run an example pipeline from a YAML config.")
    ap.add_argument("--cfg", required=True, help="YAML file in examples/")
    ap.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    ap.add_argument("--only", nargs="*", choices=["fem","pinn","dataset","bb","hero"],
                    help="Run only these stages (default: all).")
    ap.add_argument("--skip", nargs="*", choices=["fem","pinn","dataset","bb","hero"],
                    help="Skip these stages.")
    args = ap.parse_args()

    cfg_path = Path(args.cfg).resolve()
    if not cfg_path.exists():
        sys.exit(f"[error] config not found: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text())
    validate(cfg)
    outdir = Path(cfg.get("outdir", "data/outputs/example")).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-m"]

    # ---- FEM and PINN share the case and BCs ----
    fem = cfg["fem"]
    problem = ["--case", str(fem["case"]),
               "--left-type", str(fem["left_type"]), "--right-type", str(fem["right_type"])]
    for key in BC_KEYS:
        add_if(fem, key, f"--{key}", problem)
    fem_cmd = py + ["src.training.run_fem", *problem, "--out", str(outdir)]

    pinn = cfg["pinn"]
    pinn_cmd = py + ["src.training.run_pinn", *problem, "--out", str(outdir),
                     "--epochs", str(pinn["epochs"]), "--w_bc", str(pinn["w_bc"]),
                     "--normalize_x" if pinn.get("normalize_x", True) else "--no-normalize_x",
                     "--normalize_u" if pinn.get("normalize_u", True) else "--no-normalize_u"]
    for key, flag in [("lr", "--lr"), ("ncol", "--n-col"), ("width", "--width"),
                      ("depth", "--depth"), ("seed", "--seed"), ("snap", "--snap-every")]:
        add_if(pinn, key, flag, pinn_cmd)

    # ---- Dataset and black box: surrogates parametrised by the tip load P ----
    ds, bb = cfg.get("dataset"), cfg.get("bb")
    if (ds or bb) and fem["right_type"] != "neumann":
        sys.exit("[error] dataset/bb stages need a Neumann right end: the surrogates are "
                 "parametrised by the tip load P = N(L)")
    if bb and not ds:
        sys.exit("[error] the bb stage needs a dataset section to train on")
    dataset_cmd = bb_cmd = None
    if ds:
        ds_path = build_dataset_path(fem["case"], ds)
        dataset_cmd = py + ["src.experiments.data_gen", "--case", str(fem["case"]),
                            "--n-configs", str(ds["n_configs"]), "--n-points", str(ds["M"]),
                            "--P-low", str(ds["P_low"]), "--P-high", str(ds["P_high"]),
                            "--sigma", str(ds["sigma"]), "--out", "data/supervised"]
        add_if(ds, "seed", "--seed", dataset_cmd)
    if bb:
        bb_cmd = py + ["src.training.train_blackbox", "--data", ds_path,
                       "--epochs", str(bb["epochs"]),
                       "--p-eval", str(fem["PL"]),        # evaluate at the FEM/PINN tip load
                       "--model-out", str(outdir / "bb_model.pt"),
                       "--log-out", str(outdir / "bb_trainlog.npz")]
        for key, flag in [("lr", "--lr"), ("width", "--width"), ("depth", "--depth"),
                          ("snap", "--snap-every"), ("batch", "--batch"), ("seed", "--seed")]:
            add_if(bb, key, flag, bb_cmd)

    # ---- Hero figure ----
    hero = cfg.get("hero", {"enabled": True})
    hero_cmd = None
    if hero.get("enabled", True):
        hero_cmd = py + ["src.visualization.hero_figure",
                         "--in-fem",  str(outdir / f"fem_{fem['case']}.csv"),
                         "--in-pinn", str(outdir / f"pinn_{fem['case']}_trainlog.npz"),
                         "--in-bb",   str(outdir / "bb_trainlog.npz"),
                         "--out",     str(outdir / "hero")]
        metrics_csv = hero.get("metrics_csv", "data/outputs/metrics.csv")
        if metrics_csv and Path(metrics_csv).exists():
            hero_cmd += ["--metrics-csv", metrics_csv]

    # -------- Execute --------
    def wanted(stage):
        return not (args.only and stage not in args.only) and not (args.skip and stage in args.skip)

    for stage, cmd in [("fem", fem_cmd), ("pinn", pinn_cmd), ("dataset", dataset_cmd),
                       ("bb", bb_cmd), ("hero", hero_cmd)]:
        if cmd and wanted(stage):
            run(cmd, args.dry_run)


if __name__ == "__main__":
    main()
