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

from clipr_net import policies, release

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


def evidence_bytes(item):
    """The bytes of an evidence file. An item with ``commit`` names a file that a later node replaced: it is read
    from that commit, or skipped (None) where the checkout has no Git history."""
    if "commit" not in item:
        return (ROOT / item["path"]).read_bytes()
    try:
        done = subprocess.run(["git", "-C", str(ROOT), "show", f"{item['commit']}:{item['path']}"], capture_output=True)
    except OSError:
        return None
    return done.stdout if done.returncode == 0 else None


def test_evidence_files_match_their_hashes():
    seen, live = 0, {}
    for name, rec in records().items():
        for item in rec.get("evidence", []):
            data = evidence_bytes(item)
            if data is None:
                continue
            assert digest(data) == item["sha256"], (name, item["path"])
            if "sha256_json" in item:
                assert digest(lzma.decompress(data)) == item["sha256_json"], (name, item["path"])
            seen += 1
            if "commit" not in item:
                live[item["path"]] = name
    assert seen >= 9
    for name, rec in records().items():  # a file read from an earlier commit was replaced by a later node
        for item in rec.get("evidence", []):
            if "commit" in item:
                assert int(live.get(item["path"], "P-1")[1:]) > int(name[1:]), (name, item["path"])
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


def test_quoted_numbers_follow_from_the_records():
    """P10. The statements that the independent audit found misquoted, derived again from the records."""
    flat = lambda path: " ".join(path.read_text().split())
    readme, notes, notes_ko = flat(STUDY / "README.md"), flat(ROOT / "docs/release_1.0.0.md"), \
        flat(ROOT / "docs/release_1.0.0_ko.md")
    cells = json.loads((STUDY / "confirm_capped.json").read_text())["cells"]
    calls = lambda kind, policy: cells[f"{kind}/{policy}/mlp"]["calls"]
    for kind in ("mixed", "mux"):
        shares = [100 * calls(kind, p) / calls(kind, "fresh") for p in ("forever", "ttl", "reuse")]
        span = f"{round(min(shares))}–{round(max(shares))} %"
        assert all(f"{v:.2f} %" in readme for v in shares)
        assert f"{span} on {kind}" in readme and f"{span} on {kind}" in notes
        assert f"{kind} {span}" in notes_ko
        assert f"{span} on {kind}" in flat(ROOT / "production/v1.0.0_corrected.md")
    # The random control asks for as many contexts as the gate and pays for more calls.
    assert (f"{calls('mixed', 'random'):.1f} against {calls('mixed', 'fresh'):.1f} per stream on `mixed`, "
            f"{calls('mux', 'random'):.1f} against {calls('mux', 'fresh'):.1f} on `mux`") in readme
    gain = lambda kind, policy: cells[f"{kind}/{policy}/mlp"]["expected"] - cells[f"{kind}/direct/mlp"]["expected"]
    assert (f"gain {gain('mixed', 'proxy'):.1f} and {gain('mixed', 'guard'):.1f} points on `mixed` and lose "
            f"{-gain('mux', 'proxy'):.1f} and {-gain('mux', 'guard'):.1f} points on `mux`") in readme
    # Policies without a request counter are shown as absent, not as zero calls.
    for policy in ("direct", "always", "cv"):
        assert f"| `{policy}` | {cells[f'mixed/{policy}/mlp']['expected']:.2f} |" in readme
        assert re.search(rf"^\| `{policy}` \|[^\n]*\| - \| - \|$", (STUDY / "README.md").read_text(), re.M), policy
    # Selective execution: partial selections against the dense pass, per device.
    def partial(name):
        rows = json.loads(lzma.open(STUDY / name).read())["rows"]
        p50 = {(r["shape"], r["batch"], r["select"]): r["p50_ms"] for r in rows if r["phase"] == "total" and r["mode"] == "infer"}
        return {k: v / p50[k[:2] + ("dense",)] for k, v in p50.items() if k[2] in ("0.0625", "0.25", "0.5")}
    cpu, gpu = partial("cost_cpu.json.xz"), partial("cost_cuda.json.xz")
    assert all(v > 1 for k, v in gpu.items() if k[0] != "9x9 board")  # every small-board one
    sixteenth = [v for k, v in cpu.items() if k[2] == "0.0625"]
    board = {name: why for name, why, _ in release.RESEARCH}["board"]
    for part in (f"slower than the dense pass in {sum(v > 1 for v in gpu.values())} of {len(gpu)} measured "
                 "configurations, every small-board one among them",
                 f"saved time in {sum(v < 1 for v in cpu.values())} of {len(cpu)}",
                 f"still cost {round(100 * min(sixteenth))} % to {round(100 * max(sixteenth))} % of the dense pass"):
        assert part in board and part in notes, part
    # The memo of the search study: fewer network evaluations at equal simulations.
    effort = json.loads(lzma.open(STUDY / "search_check.json.xz").read())["effort"]
    fewer = {(net, memo): 100 * (1 - effort[f"search32+memo-{memo}/{net}"]["forwards"] / effort[f"search32/{net}"]["forwards"])
             for net in ("full", "cnn") for memo in ("game", "match")}
    assert (f"relational `full` network: {fewer['full', 'game']:.1f} % and {fewer['full', 'match']:.1f} %; "
            f"convolutional `cnn` network: {fewer['cnn', 'game']:.1f} % and {fewer['cnn', 'match']:.1f} %") in readme

