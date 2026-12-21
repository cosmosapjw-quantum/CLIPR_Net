"""P9. The node records agree with the files they cite, with the raw records and with the package."""

import hashlib
import json
import lzma
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from clipr_net import policies

ROOT = Path(__file__).resolve().parents[1]
NODES = ROOT / "production" / "nodes"
STUDY = ROOT / "studies" / "production"
pytestmark = pytest.mark.skipif(not NODES.is_dir(), reason="needs the source checkout")

GRAPH = {  # docs/production_ko.md
    "P0": ["P1"], "P1": ["P2", "P3"], "P2": ["P4"], "P3": ["P5"], "P4": ["P6"], "P5": ["P6"],
    "P6": ["P7", "P8"], "P7": ["P9"], "P8": ["P9"], "P9": ["P10"], "P10": ["P11"], "P11": [],
}
PARENTS = {node: [p for p, children in GRAPH.items() if node in children] for node in GRAPH}
REQUIRED = {"node", "title", "purpose", "failure_conditions", "input", "commands", "results", "status", "next", "utc"}


def records():
    return {path.stem: json.loads(path.read_text()) for path in NODES.glob("P*.json")}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(script, *args):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.run([sys.executable, str(STUDY / script), *map(str, args)], capture_output=True, env=env)


def test_records_are_complete_and_follow_the_graph():
    recs = records()
    assert {f"P{i}" for i in range(9)} <= set(recs) <= set(GRAPH)
    for name, rec in recs.items():
        assert REQUIRED <= set(rec), (name, REQUIRED - set(rec))
        assert rec["node"] == name and rec["next"] == GRAPH[name]
        assert rec["status"] in ("passed", "blocked", "failed")
        assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", rec["utc"]), name
        assert rec["failure_conditions"] and rec["commands"], name
        assert sorted(rec["input"].get("depends_on", [])) == PARENTS[name], name
        for parent in PARENTS[name]:  # no node starts before the nodes it depends on have passed
            assert recs[parent]["status"] == "passed", (name, parent)


def test_evidence_files_match_their_hashes():
    seen = 0
    for name, rec in records().items():
        for item in rec.get("evidence", []):
            data = (ROOT / item["path"]).read_bytes()
            assert digest(data) == item["sha256"], (name, item["path"])
            if "sha256_json" in item:
                assert digest(lzma.decompress(data)) == item["sha256_json"], (name, item["path"])
            seen += 1
    assert seen >= 9
    protocol = records()["P6"]["protocol"]  # the registered protocol and rule are the locked ones
    assert digest((ROOT / protocol["path"]).read_bytes()) == protocol["protocol_sha256"]
    assert digest((ROOT / protocol["design"]).read_bytes()) == protocol["design_sha256"]


def test_the_registered_decision_sets_the_package_defaults():
    rule = json.loads((STUDY / "design.json").read_text())["decision"]
    summary = json.loads((STUDY / "confirm_capped.json").read_text())
    decision, meta = summary["decision"], summary["meta"]
    lock = records()["P6"]["protocol"]["lock_commit"]
    assert meta["protocol"] == lock and meta["design"] == rule["design"] and meta["seeds"] == rule["seeds"]
    primary, safety = decision["primary"], decision["safety"]
    assert [primary["name"], primary["kind"]] == rule["primary"] and primary["n"] == 128
    assert [safety["name"], safety["kind"]] == rule["safety"] and safety["margin"] == rule["margin"]
    # The rule, applied again to the stored contrasts.
    assert primary["superior"] is (primary["p_greater"] < rule["alpha"])
    assert safety["not_inferior"] is (safety["low"] > -rule["margin"])
    assert decision["gate_default"] is (primary["superior"] and safety["not_inferior"]) is False
    # A gate that does not win leaves the strongest verified direct path as the default of the package.
    means = decision["direct_mean_by_style"]
    assert decision["default_policy"] == rule["fallback"] == policies.DEFAULT == "direct"
    assert decision["default_style"] == max(means, key=means.get) == policies.DEFAULT_STYLE == "mlp"
    assert tuple(rule["candidate"]) != (policies.DEFAULT, policies.DEFAULT_STYLE)
    assert rule["candidate"][0] in policies.RESEARCH


def test_negative_results_stay_in_the_summaries():
    capped = json.loads((STUDY / "confirm_capped.json").read_text())
    fixed = json.loads((STUDY / "confirm_fixed.json").read_text())
    for summary in (capped, fixed):
        assert summary["hits_replayed"] == summary["streams"] and summary["meta"]["seeds"] == [9001, 9128]
        cells = summary["cells"]
        assert all(cell["n"] == 128 and cell["late_blocks"] == 0 for cell in cells.values())
        # The licence for reuse across refits was not earned in any stream.
        assert [cells[f"{kind}/licensed/mlp"]["reused"] for kind in ("mixed", "mux")] == [0.0, 0.0]
    by = {(c["name"], c["kind"]): c for c in capped["contrasts"]}
    assert by["gate-vs-strongest-simple", "mixed"]["mean"] < 0 and by["gate-vs-direct", "mux"]["mean"] < -0.25
    assert fixed["deep"] is True and capped["deep"] is False  # time-capped fits cannot be refitted exactly


def test_summaries_are_recomputed_from_the_raw_records():
    done = run("audit.py", STUDY / "confirm_capped.xz", "--design", STUDY / "design.json", "--board")
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == (STUDY / "confirm_capped.json").read_bytes()
    done = run("audit.py", STUDY / "confirm_fixed.xz", "--design", STUDY / "design.json", "--board")
    assert done.returncode == 0, done.stderr[-2000:]
    again, stored = json.loads(done.stdout), json.loads((STUDY / "confirm_fixed.json").read_text())
    assert again.pop("deep") is False and stored.pop("deep") is True  # the refit itself is the --deep audit
    assert again == stored


@pytest.mark.parametrize("script, record", [("search_check.py", "search_check.json.xz"),
                                            ("quartz_check.py", "quartz_check.json.xz")])
def test_stored_checks_are_judged_again(script, record):
    done = run(script, "--judge", STUDY / record)
    assert done.returncode == 0, (done.stdout[-1000:], done.stderr[-2000:])
