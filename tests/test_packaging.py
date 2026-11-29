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


def _declared_dependencies():
    import re
    from pathlib import Path
    block = re.search(r"^dependencies = \[(.*?)\]", Path("pyproject.toml").read_text(), re.S | re.M)
    entries = re.findall(r'^\s*"([^"]+)"', block[1], re.M)              # one per line; not comments
    return {re.match(r"[A-Za-z0-9_.-]+", d).group().lower() for d in entries}


def test_declared_dependencies_are_exactly_the_imported_ones():
    """scipy was declared (and pinned in env.yml) but never imported."""
    import re
    from pathlib import Path
    imported = {m for f in Path("src").rglob("*.py")
                for m in re.findall(r"^\s*(?:import|from) (\w+)", f.read_text(), re.M)}
    third_party = imported - set(sys.stdlib_module_names) - {"src"}
    dist = {"yaml": "pyyaml"}
    assert _declared_dependencies() == {dist.get(m, m) for m in third_party}


def test_env_yml_pins_the_versions_the_published_results_used():
    """env.yml pinned torch 2.4 while the banners were produced with torch 2.8."""
    import re
    from pathlib import Path

    import yaml
    deps = yaml.safe_load(Path("env.yml").read_text())["dependencies"]
    pins = [d for d in deps if isinstance(d, str)] + next(d["pip"] for d in deps if isinstance(d, dict))
    used = dict(re.findall(r"^(\S+)==(\S+)$", Path("banners/environment.txt").read_text(), re.M))
    used = {k.lower(): v for k, v in used.items()}
    used["python"] = re.search(r"^Python (\S+)$", Path("banners/environment.txt").read_text(), re.M)[1]
    assert "scipy" not in " ".join(pins)
    for pin in pins:
        m = re.match(r"([\w-]+)==?([\d.]+[\w+.]*)\*?$", pin.split("#")[0].strip())
        if m and m[1].lower() in used:
            assert used[m[1].lower()].startswith(m[2].rstrip(".")), pin
