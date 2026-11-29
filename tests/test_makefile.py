"""`make reproduce` regenerates every published result from tracked configs."""
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")


def test_reproduce_runs_every_example_and_writes_every_banner():
    plan = subprocess.run(["make", "-n", "reproduce"], capture_output=True, text=True, check=True).stdout
    for cfg in Path("examples").glob("*.yaml"):
        assert str(cfg) in plan, f"{cfg} is not reproduced"
    assert "src.experiments.sweep_metrics" in plan
    for banner in ("banners/hero_full", "banners/anim_joint_extrap", "banners/environment.txt"):
        assert banner in plan
    assert "--out banners" in plan                                    # sweep plot


def test_environment_is_recorded_before_the_run_changes_tracked_files():
    """Recorded last, `git describe --dirty` saw the regenerated banners and always said -dirty."""
    plan = subprocess.run(["make", "-n", "reproduce"], capture_output=True, text=True, check=True).stdout
    assert plan.index("git describe") < plan.index("run_from_config")
