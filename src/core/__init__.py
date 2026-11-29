"""
Core reusable components: FEM, PINN, black box, physics, shared utilities.
Import from here in most code to avoid long relative imports.
"""
from .blackbox import BBConfig, BBNet, load_bb, save_bb, train_bb
from .fem import FEMConfig, solve_1d_bar
from .pinn import PINNConfig, PINNTrainer
from .utils import BCSpec, relative_l2
from .physics import CASES, Case, get_case

__all__ = [
    "FEMConfig", "solve_1d_bar",
    "PINNConfig", "PINNTrainer",
    "BBConfig", "BBNet", "load_bb", "save_bb", "train_bb",
    "BCSpec", "relative_l2",
    "CASES", "Case", "get_case",
]
