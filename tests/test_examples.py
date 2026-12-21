"""P9. Each example runs in a new interpreter and ends with its own check."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
pytestmark = pytest.mark.skipif(not EXAMPLES.is_dir(), reason="needs the examples directory")
NAMES = sorted(path.name for path in EXAMPLES.glob("*.py"))


def test_the_examples_are_the_documented_ones():
    assert NAMES == ["ledger_feedback.py", "search_memo.py", "selective_board.py", "stream_default.py"]


@pytest.mark.parametrize("name", NAMES)
def test_example_runs_and_checks_itself(name, tmp_path):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    # A scratch directory as the working directory: an example must not depend on, or write into, the checkout.
    done = subprocess.run([sys.executable, str(EXAMPLES / name)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1].startswith("ok"), done.stdout[-500:]
    assert list(tmp_path.iterdir()) == []
