"""
Shared figure style: the repo's matplotlib style file and one label + colour per model.

Colours follow the model, never its position in a plot. The three model hues are the
first three slots of a categorical palette validated for colour-vision deficiency on
all pairs; FEM, the reference rather than a category, is a neutral grey. The aqua slot
is below 3:1 contrast on white, so figures always label it (legend or direct label).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

STYLE_FILE = Path(__file__).resolve().parents[2] / "assets" / "figstyle.mplstyle"

MODELS = {
    "fem": {"label": "FEM (reference)", "color": "#666666"},
    "pinn": {"label": "PINN (physics only)", "color": "#257de0"},
    "bb": {"label": "BB (data only)", "color": "#f47230"},
    "hybrid": {"label": "hybrid PINN (data + physics)", "color": "#00b894"},
}


def use_style() -> None:
    """Apply the repository's matplotlib style."""
    plt.style.use(STYLE_FILE)
