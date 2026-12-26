"""The timing verdict depends on actual completed play, never projected moves."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from studies.games import az_general as az


class TestWallBudget(TestCase):
    def test_previous_complete_pairs_only(self):
        b = az.WallBudget(10., 20)
        self.assertEqual(b.cap(), (10/20 + 4*az.EQ_WALL_MOVE_CAP_S)/4)
        b.charge(dict(contender_moves=10, opponent_moves=8,
                      contender_wall_s=.08, opponent_wall_s=1.))
        self.assertAlmostEqual(b.cap(), ((10+.08-1)/18 + 5*az.EQ_WALL_MOVE_CAP_S)/4)
        self.assertFalse(b.summary()["matched_time"])

    def test_reject_archived_totals_and_incomplete_or_missing_measurements(self):
        for train, evaluation, opponent in [(13.7555, 1.9174, 7.8525), (35., 3.1507, 15.669)]:
            b = az.WallBudget(train, 60, 60, 236, 242, evaluation, opponent)
            self.assertEqual(b.summary()["reporting_mode"], "cost_curve_only")
        b = az.WallBudget(8., 60, 60, 236, 242, 2., 10.)
        self.assertTrue(b.summary()["matched_time"])
        self.assertFalse(b.summary()["promotion_allowed"])
        b.base_s = 9.51
        self.assertFalse(b.summary()["matched_time"])
        b.base_s = 10.54
        self.assertFalse(b.summary()["matched_time"])
        b.base_s = float("nan")
        with self.assertRaises(ValueError):
            b.summary()

    def test_rc2_lock_and_outputs_are_isolated(self):
        self.assertEqual(az.EVIDENCE_DIR, az.REPO_ROOT / "results/rc2/az")
        legacy = az.build_lock_payload()
        corrected = az.rc2_lock_payload()
        self.assertIn("est_moves_per_game", legacy["evaluation_separation"]["equal_wall_time"])
        section = corrected["evaluation_separation"]["equal_wall_time"]
        self.assertNotIn("est_moves_per_game", section)
        self.assertEqual(section["maximum_relative_wall_difference"], .05)
        self.assertNotIn("mnk_3x3_3_diagnostic", section["games"])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            lock = directory / "selfplay_lock.json"
            with patch.object(az, "EVIDENCE_DIR", directory), patch.object(az, "LOCK_PATH", lock):
                self.assertEqual(az.write_lock(), az.load_lock())
                lock.write_bytes(az._canonical_json_bytes(legacy))
                with self.assertRaises(ValueError):
                    az.load_lock()

    def test_paired_raw_times_add_up_and_opening_is_identical(self):
        game = az.make_game("ring_6")
        sink = []
        def maker(pair, color):
            return lambda state: int(np.flatnonzero(game.legal(state))[0])
        result = az._play_paired_matchup(
            game_name="ring_6", game=game, openings=[game.initial()], pair_offset=9,
            make_contender=maker, make_opponent=maker, contender_name="a",
            opponent_name="b", eval_mode="unit", seed=7, eval_seed=8,
            budget_label="unit", record_sink=sink)
        self.assertEqual([r["pair_idx"] for r in sink], [9, 9])
        self.assertEqual([r["contender_first"] for r in sink], [True, False])
        self.assertEqual(sink[0]["opening"], sink[1]["opening"])
        for k in ("contender_wall_s", "opponent_wall_s"):
            self.assertAlmostEqual(sum(r[k] for r in sink), result[k])
