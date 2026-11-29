"""Figure style: every glyph renders, and each model has one label and one colour everywhere."""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.visualization.style import MODELS, use_style


def test_negative_ticks_render_without_missing_glyphs():
    """cmr10 has no Unicode minus: tick labels like -0.05 used to render as a box."""
    use_style()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, ax = plt.subplots()
        ax.plot([-1.0, 1.0], [-0.05, 0.05])
        ax.set_yscale("symlog")
        fig.canvas.draw()
    plt.close(fig)


def test_every_model_has_a_label_and_a_distinct_colour():
    assert set(MODELS) == {"fem", "pinn", "hybrid", "bb"}
    assert all(m["label"] and m["color"] for m in MODELS.values())
    assert len({m["color"] for m in MODELS.values()}) == len(MODELS)
