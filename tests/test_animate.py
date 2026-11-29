"""Training animation: frames are epochs, so models with different snapshot cadences stay in sync."""
import numpy as np
from PIL import Image

from src.visualization.animate_joint import animate, frame_epochs, latest_snapshot


def test_frames_are_the_union_of_all_snapshot_epochs():
    logs = {"pinn": {"snaps_epochs": np.array([20, 40, 60])},
            "bb": {"snaps_epochs": np.array([10, 20, 30])}}
    assert list(frame_epochs(logs)) == [10, 20, 30, 40, 60]
    assert list(frame_epochs(logs, stride=2)) == [10, 30, 60]       # the final epoch is always kept


def test_each_model_shows_its_latest_snapshot_at_the_frame_epoch():
    """Old behaviour paired the i-th PINN frame with the i-th BB frame, whatever their epochs."""
    epochs = np.array([10, 20, 30])
    assert latest_snapshot(epochs, 5) is None           # not logged yet
    assert latest_snapshot(epochs, 20) == 1
    assert latest_snapshot(epochs, 25) == 1
    assert latest_snapshot(epochs, 400) == 2             # finished training: holds its final state


def test_gif_has_one_frame_per_epoch_and_honest_legends(make_run, tmp_path):
    run = make_run("a", 1.2, epochs={"bb": np.arange(10, 101, 10)})    # BB: other cadence, shorter
    fig, path = animate(run, "tip_load", tmp_path / "anim", keep_figure=True)
    with Image.open(path) as gif:
        assert gif.n_frames == len(set(range(10, 101, 10)) | set(range(20, 201, 20)))
    legends = [t.get_text() for leg in [*fig.legends, *(ax.get_legend() for ax in fig.axes)] if leg
               for t in leg.get_texts()]
    assert "FEM (reference)" in legends
    pinn = next(t for t in legends if t.startswith("PINN:"))
    assert "data" not in pinn                                          # physics only
    assert any(t.startswith("hybrid PINN:") and "data" in t for t in legends)
    assert "P = 1.2, beyond data range [0.2, 1];  epoch 200" in fig.axes[0].get_title()


def test_runs_without_surrogates_animate(make_run, tmp_path):
    run = make_run("a", np.nan, models=("pinn",), case="hetero")
    _, path = animate(run, "hetero", tmp_path / "anim")
    assert path.exists()
