"""Independent falsification tests for the role trial table."""
import json
from pathlib import Path
import unittest

from tools.check_rc2_pilots import check_budget


PILOT = Path(__file__).resolve().parents[1]/"production/rc2/pilots/budget.json"


class BudgetReplay(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(PILOT.read_text())

    def test_clock_excludes_zero_overlap(self):
        result = check_budget(self.data)
        self.assertEqual([s for s in result if not s["matched"]],
                         [dict(overlap=0., null=False, misses=1, matched=False)])

    def test_forged_time_and_score(self):
        for key, value in (("train_reads", 100), ("delay_batches", 0), ("replay", -1),
                           ("hits", 0), ("total_ms", 400.), ("train_ms", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                data = json.loads(PILOT.read_text())
                data["rows"][0][key] = value
                check_budget(data)

    def test_deadline_cannot_be_waived(self):
        late, = [r for r in self.data["rows"] if r["missed"]]
        late["missed"] = False
        with self.assertRaisesRegex(ValueError, "deadline"):
            check_budget(self.data)

    def test_summary_cannot_be_substituted(self):
        self.data["summary"][0]["means"]["roles"]["accuracy"] += .05
        with self.assertRaisesRegex(ValueError, "mean"):
            check_budget(self.data)

    def test_duplicated_seed_pair(self):
        self.data["rows"][1] = self.data["rows"][0]
        with self.assertRaisesRegex(ValueError, "unpaired"):
            check_budget(self.data)

    def test_missing_condition(self):
        self.data["rows"] = [r for r in self.data["rows"] if not r["null"]]
        with self.assertRaisesRegex(ValueError, "missing"):
            check_budget(self.data)
