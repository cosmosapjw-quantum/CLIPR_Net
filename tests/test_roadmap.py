"""Source-tree tests for the v1.3.0 roadmap contract."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / "tools" / "check_roadmap.py"
if CHECK.is_file():
    sys.path.insert(0, str(CHECK.parent))
    try:
        import check_roadmap as checker
    finally:
        sys.path.pop(0)
else:
    checker = None


def fixture():
    nodes, parents = [], []
    for version, gate in checker.MILESTONES.items():
        start = gate[0] + "01"
        for key, needs in ((start, parents), (gate, [start])):
            nodes.append(dict(id=key, version=version, requires=needs, goal="goal", test="test",
                              **{"pass": "pass", "fail": "fail", "evidence": "record"}))
        parents = [gate]
    return dict(schema=1, target="1.3.0", nodes=nodes)


@unittest.skipIf(checker is None, "needs the source checkout")
class RoadmapTests(unittest.TestCase):
    def test_repository_roadmap(self):
        deps = checker.validate(json.loads(checker.ROADMAP.read_text(encoding="utf-8")))
        self.assertEqual(list(deps)[-1], "G07")
        self.assertEqual(checker.readiness(deps, list(deps)), {"ready": [], "blocked": {}})

    def test_missing_blank_and_malformed(self):
        for key in (*checker.TEXT, "requires"):
            for value in (None, "  "):
                plan = fixture()
                if value is None:
                    plan["nodes"][0].pop(key)
                else:
                    plan["nodes"][0][key] = value
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    checker.validate(plan)
        for update in (dict(schema=True), dict(target="1.3"), dict(nodes=[])):
            with self.assertRaises(ValueError):
                checker.validate({**fixture(), **update})

    def test_broken_edges_and_milestones(self):
        for index, update, reason in [
            (0, dict(requires=["R06"]), "cycle"),
            (0, dict(requires=["missing"]), "unknown"),
            (0, dict(requires=["A01"]), "later version"),
            (1, dict(requires=[]), "orphan"),
            (1, dict(requires=["R01", "R01"]), "duplicate"),
            (2, dict(requires=["R01"]), "bypasses"),
            (3, dict(id="J01"), "duplicate"),
            (3, dict(id="J09"), "milestone"),
            (5, dict(version="1.3.0"), "milestone"),
            (7, dict(version="1.4.0"), "unknown version"),
        ]:
            plan = fixture()
            plan["nodes"][index].update(update)
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, reason):
                checker.validate(plan)

    def test_parallel_branches_and_closure(self):
        plan = fixture()
        plan["nodes"].append({**plan["nodes"][0], "id": "R02"})
        plan["nodes"][1]["requires"].append("R02")
        plan["nodes"].reverse()
        deps = checker.validate(plan)
        self.assertEqual(set(checker.readiness(deps, [])["ready"]), {"R01", "R02"})
        self.assertEqual(checker.readiness(deps, ["R01"])["blocked"]["R06"], ["R02"])
        self.assertEqual(checker.readiness(deps, ["R01", "R02"])["ready"], ["R06"])
        for done in (["R06"], ["R01", "R06"], ["R99"]):
            with self.assertRaises(ValueError):
                checker.readiness(deps, done)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            path.write_text(json.dumps(fixture()), encoding="utf-8")
            cmd = [sys.executable, str(CHECK), "--roadmap", str(path), "--done"]
            good = subprocess.run(cmd + ["R01"], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(good.stdout)["ready"], ["R06"])
            bad = subprocess.run(cmd + ["R06"], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("not closed", bad.stderr)
