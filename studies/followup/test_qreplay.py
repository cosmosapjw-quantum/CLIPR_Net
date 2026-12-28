"""Deliberate perturbations of independent archive replay and the minimax oracle."""
import unittest

from studies.followup.qreplay import ROOT, TIC, a_audit, cluster, q_audit, q_values, read, start


class IndependentReplay(unittest.TestCase):
    def test_perfect_play(self):
        self.assertEqual(max(q_values(start(TIC)).values()), 0)
        values = q_values((1, 1, 0, 2, 2, 0, 0, 0, 0))
        self.assertEqual(values[2], 1)
        self.assertEqual(values[6], -1)

    def test_three_nonzero_same_sign_blocks_cannot_reject(self):
        self.assertEqual(cluster([.25, .75, .25])['two_sided_sign_flip_if_exchangeable'], .25)

    def test_bad_opening_or_perspective(self):
        summary, rows = read(ROOT, 'Q1', 'factorial')
        game = next(r for r in rows if r['record_type'] == 'game')
        game['score'] = -1
        with self.assertRaisesRegex(ValueError, 'terminal score'):
            q_audit(summary, rows)

    def test_intervention_not_observed(self):
        summary, rows = read(ROOT, 'Q1', 'factorial')
        summary['equal_wall_track']['arms']['cpu_plus_gpu_active']['effective_way_counts']['cpu'] = 0
        with self.assertRaisesRegex(ValueError, 'switch count'):
            q_audit(summary, rows)

    def test_diagnostic_boundary(self):
        summary, rows = read(ROOT, 'A1', 'arena')
        game = next(r for r in rows if r['record_type'] == 'arena_game')
        game['diagnostic_only'] = not game['diagnostic_only']
        with self.assertRaisesRegex(ValueError, 'transfer boundary'):
            a_audit(summary, rows)


if __name__ == '__main__':
    unittest.main()
