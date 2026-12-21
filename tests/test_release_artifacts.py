"""P9. The release files are built from this tree, and the checksum list covers every tracked file."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

import clipr_net

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "packages" / f"v{clipr_net.__version__}"


def tracked():
    if not (ROOT / ".git").exists():
        pytest.skip("needs the Git checkout")
    done = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True)
    if done.returncode:
        pytest.skip("needs git")
    return [name for name in done.stdout.decode().split("\0") if name]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_checksum_list_covers_every_tracked_file():
    names = [name for name in tracked() if name != "SHA256SUMS"]
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    listed = dict(reversed(line.split("  ", 1)) for line in lines)
    assert len(listed) == len(lines) and sorted(listed) == sorted(names)
    wrong = [name for name in names if digest(ROOT / name) != listed[name]]
    assert wrong == []


@pytest.mark.skipif(not PACKAGES.is_dir(), reason="the release files of this version are not built yet")
def test_release_files_are_built_from_this_tree():
    version = clipr_net.__version__
    wheel, sdist = PACKAGES / f"clipr_net-{version}-py3-none-any.whl", PACKAGES / f"clipr_net-{version}.tar.gz"
    lines = (PACKAGES / "SHA256SUMS").read_text().splitlines()
    assert lines == [f"{digest(wheel)}  {wheel.name}", f"{digest(sdist)}  {sdist.name}"]
    record = json.loads((PACKAGES / "BUILD.json").read_text())
    assert record["version"] == version
    assert {name: entry["sha256"] for name, entry in record["files"].items()} == {wheel.name: digest(wheel),
                                                                                 sdist.name: digest(sdist)}
    paths = tracked()  # the files were built from a commit of this history
    assert subprocess.run(["git", "merge-base", "--is-ancestor", record["commit"], "HEAD"], cwd=ROOT).returncode == 0
    spec = importlib.util.spec_from_file_location("build_release", ROOT / "tools" / "build_release.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    # A source file changed after the build fails here: the release files have to be built again.
    modules, shipped, generator = tool.check(ROOT, paths, wheel, sdist, version)
    assert modules >= 22 and shipped >= 58 and generator == f"setuptools ({record['setuptools']})"
