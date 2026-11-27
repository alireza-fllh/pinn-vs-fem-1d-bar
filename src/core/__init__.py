"""
Core reusable components: FEM, PINN, physics, shared utilities.
Import from here in most code to avoid long relative imports.
"""
from .fem import FEMConfig, solve_1d_bar
from .pinn import PINNConfig, PINNTrainer
from .utils import BCSpec, relative_l2
from .physics import CASES, Case, get_case

__all__ = [
    "FEMConfig", "solve_1d_bar",
    "PINNConfig", "PINNTrainer",
    "BCSpec", "relative_l2",
    "CASES", "Case", "get_case",
]
