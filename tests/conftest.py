"""Guard pytest runs against stale installed clipr-net packages shadowing src/."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
TEST_INSTALLED = os.environ.get("CLIPR_TEST_INSTALLED") == "1"

if not TEST_INSTALLED and SRC.is_dir():
    src_str = str(SRC)
    if not sys.path or Path(sys.path[0]).resolve() != SRC.resolve():
        sys.path.insert(0, src_str)
    existing_pp = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing_pp.split(os.pathsep) if p]
    if not parts or Path(parts[0]).resolve() != SRC.resolve():
        os.environ["PYTHONPATH"] = os.pathsep.join([src_str, *parts])

import clipr_net  # noqa: E402

_resolved = Path(clipr_net.__file__).resolve()
if not TEST_INSTALLED and SRC.is_dir():
    assert _resolved.is_relative_to(SRC.resolve()), (
        f"Expected clipr_net from {SRC.resolve()}, got {_resolved} "
        f"(version {clipr_net.__version__}). Set CLIPR_TEST_INSTALLED=1 to test an installed wheel."
    )

_pyproject = ROOT / "pyproject.toml"
if _pyproject.is_file():
    _match = re.search(r'^version\s*=\s*"([^"]+)"', _pyproject.read_text(encoding="utf-8"), re.MULTILINE)
    if _match and clipr_net.__version__ != _match.group(1):
        raise RuntimeError(
            f"clipr_net.__version__ ({clipr_net.__version__}) does not match "
            f"pyproject.toml ({_match.group(1)}); loaded from {_resolved}"
        )


def pytest_report_header(config):
    return f"clipr_net: {clipr_net.__version__} ({_resolved})"
