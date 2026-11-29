"""The README describes the repository as it is: links resolve, commands exist, layout is complete."""
import re
import subprocess
from pathlib import Path

README = Path("README.md").read_text()


def test_links_and_images_resolve():
    targets = re.findall(r"\]\(([^)#]+)\)", README) + re.findall(r'src="([^"]+)"', README)
    local = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert local, "no local links found"
    assert [t for t in local if not Path(t).exists()] == []


def test_make_commands_are_makefile_targets():
    targets = set(re.findall(r"^([\w-]+):", Path("Makefile").read_text(), flags=re.M))
    used = set(re.findall(r"\bmake ([\w-]+)", README))
    assert used and used <= targets, used - targets


def test_layout_lists_every_source_module():
    tracked = subprocess.run(["git", "ls-files", "src"], capture_output=True, text=True,
                             check=True).stdout.split()               # not local, ignored scripts
    modules = {Path(p).name for p in tracked if p.endswith(".py") and not p.endswith("__init__.py")}
    listed = set(re.findall(r"[├└]── (\w+\.py)", README))
    assert listed == modules
