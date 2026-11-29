"""Package layout: models live in src.core; the other packages only hold scripts."""
import subprocess
import sys

SCRIPT_PACKAGES = ("src.training", "src.experiments", "src.visualization")


def test_script_packages_do_not_import_their_modules():
    """`python -m src.<pkg>.<script>` warns (RuntimeWarning) if the package __init__
    already imported the script; so the script packages must import nothing."""
    code = ("import sys, " + ", ".join(SCRIPT_PACKAGES) + "; "
            f"print([m for m in sys.modules if m.startswith({tuple(p + '.' for p in SCRIPT_PACKAGES)})])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_black_box_model_is_part_of_the_core_api():
    from src.core import BBConfig, BBNet, load_bb, save_bb, train_bb  # noqa: F401
