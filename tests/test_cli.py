"""P9. Release commands, self-check, support table and import hygiene."""

import json
import pkgutil
import subprocess
import sys
from pathlib import Path

import clipr_net
from clipr_net import policies, release, selfcheck

ROOT = Path(__file__).resolve().parents[1]


def clipr(*args, **env):
    import os

    return subprocess.run([sys.executable, "-m", "clipr_net.cli", *args], capture_output=True, text=True,
                          env={**os.environ, "OMP_NUM_THREADS": "1", **env})


def test_self_checks_pass():
    results = selfcheck.run()
    assert [r["name"] for r in results] == [name for name, _ in selfcheck.CHECKS] and len(results) == 10
    assert all(r["ok"] in (True, None) for r in results), [r for r in results if r["ok"] is False]
    assert [r["name"] for r in results if r["ok"] is None] in ([], ["quartz client"])
    assert [r["name"] for r in selfcheck.run(["memo", "ledger"])] == ["ledger", "memo"]


def test_support_table_matches_the_package():
    info = release.describe()
    assert info["version"] == clipr_net.__version__ == "1.3.0rc2.dev0"
    assert info["default"] == dict(policy=policies.DEFAULT, style=policies.DEFAULT_STYLE)
    assert info["research_policies"] == list(policies.RESEARCH)
    modules = {name for _, name, _ in pkgutil.iter_modules(clipr_net.__path__)}
    known_nodes = ({f"P{i}" for i in range(12)} | {f"R0{i}" for i in range(1, 7)}
                   | {f"J0{i}" for i in range(1, 9)} | {f"A0{i}" for i in range(1, 7)}
                   | {f"G0{i}" for i in range(1, 8)})
    for entry in info["supported"] + info["research"]:
        for name in entry["modules"].split(", "):
            assert name.split(".")[0] in modules, name
        assert all(node.strip() in known_nodes for node in entry["record"].split(","))
    tagged = {entry["module"] for entry in info["module_status"]}
    assert tagged == modules and len(tagged) == 28
    for entry in info["module_status"]:
        assert entry["stability"] in ("stable", "research_only")
        assert entry["evidence_level"] in (
            "PROVED_WITHIN_ASSUMPTIONS", "IMPLEMENTATION_VERIFIED", "NUMERICALLY_CHECKED", "NEGATIVE_RESULT"
        )
        assert all(node.strip() in known_nodes for node in entry["record"].split(","))
    pyproject = ROOT / "pyproject.toml"
    if pyproject.is_file():
        assert f'version = "{clipr_net.__version__}"' in pyproject.read_text()


def test_commands():
    info = clipr("info")
    assert info.returncode == 0 and json.loads(info.stdout)["default"]["policy"] == "direct"
    run = clipr("stream", "--blocks", "1", "--seed", "8701")
    out = json.loads(run.stdout)
    assert run.returncode == 0 and (out["policy"], out["style"], out["research"]) == ("direct", "mlp", False)
    assert "tables" not in out and len(json.loads(clipr("stream", "--blocks", "1", "--tables").stdout)["tables"]) == 1
    refused = clipr("stream", "--policy", "guard", "--blocks", "1")
    assert refused.returncode == 2 and "--research" in refused.stderr and refused.stdout == ""
    allowed = clipr("stream", "--policy", "guard", "--blocks", "2", "--research")
    assert allowed.returncode == 0 and json.loads(allowed.stdout)["research"] is True
    check = clipr("check")
    assert check.returncode == 0 and json.loads(check.stdout.splitlines()[-1])["failed"] == []
    legacy = clipr("reuse", "--mode", "direct", "--steps", "2", "--seed", "8701")  # an older command still runs
    assert legacy.returncode == 0 and json.loads(legacy.stdout)["mode"] == "direct"


def test_import_is_light_and_needs_no_research_dependency():
    light = subprocess.run([sys.executable, "-c", "import sys, clipr_net; print('torch' in sys.modules)"],
                           capture_output=True, text=True)
    assert light.stdout.strip() == "False", light.stderr
    names = sorted(name for _, name, _ in pkgutil.iter_modules(clipr_net.__path__))
    code = ("import sys\nfor blocked in ('scipy', 'matplotlib', 'pytest'):\n    sys.modules[blocked] = None\n"
            + "".join(f"import clipr_net.{name}\n" for name in names) + "print('ok')")
    blocked = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert blocked.stdout.strip() == "ok", blocked.stderr


def test_modules_import_without_the_posix_resource_module():
    # The meter once imported ``resource`` at module level, so the board and the search could not be imported
    # on a platform without it. Only the memory probe needs that module.
    names = sorted(name for _, name, _ in pkgutil.iter_modules(clipr_net.__path__))
    code = ("import sys\nsys.modules['resource'] = None\n" + "".join(f"import clipr_net.{name}\n" for name in names)
            + "from clipr_net.cost import Meter, peak_memory\nmeter = Meter()\n"
            + "with meter.phase('p', 3):\n    pass\n"
            + "print(peak_memory()['rss_bytes'], meter.summary()['p']['rows'])")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.stdout.split() == ["None", "3"], done.stderr
