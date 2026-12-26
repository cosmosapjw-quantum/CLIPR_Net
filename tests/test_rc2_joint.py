"""Causal and counterfactual probes for the prospective, non-archival study."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from studies.joint import prospective as p


class TestProspective(TestCase):
    def setUp(self):
        self.x = np.tile(np.arange(64), (4, 2))
        self.y = np.ones_like(self.x)
        self.y[0] = p.CHARACTERS[2, self.x[0]] == 1  # zero-marginal XOR
        self.slots = np.tile(np.arange(64), (4, 2)) + np.arange(4)[:, None] * 64
        self.slots[:, 64:] += p.CUT
        self.scores = np.full((4, 64), .5)
        self.scores[0, [0, 4, 8]] = [.59, .95, .95]
        self.zero = np.zeros(64, dtype=int)

    def update(self, labels=None, previous=()):
        return p.update(self.scores, self.x, self.y if labels is None else labels,
                        self.slots, 2, 1, previous, self.zero, self.zero)

    def test_frozen_candidate_and_dependent_proposals_and_attention(self):
        with patch.object(p.screen, "random_bundle_propose", wraps=p.screen.random_bundle_propose) as propose:
            chosen, passed, meta = self.update()
            self.assertEqual(propose.call_count, 4)
            for call in propose.call_args_list:
                self.assertEqual((call.kwargs["m"], call.kwargs["g"]), (1, 4))
                self.assertEqual(len(call.args[0]), 64)
        self.assertEqual(passed, (p.Pair(0, 3, 1),))
        self.assertEqual(chosen[0], 1)
        self.assertEqual(meta["paid"], 2)
        self.assertAlmostEqual(meta["tests"][0]["adjusted"], .60**32)
        with patch.object(p.screen, "random_bundle_propose", return_value={"proposed_masks": []}):
            no_bundle, _, info = self.update()
            self.assertEqual(no_bundle[0], 0)
            self.assertEqual(info["paid"], 0)
        with patch.object(p, "_attention", side_effect=lambda k: np.ones((len(k), len(k))) / len(k)):
            no_geometry, _, _ = self.update()
            self.assertEqual(no_geometry[0], 0)
        flipped = self.y.copy()
        flipped[0, 64:] = 1 - flipped[0, 64:]
        with patch.object(p, "_attention", side_effect=AssertionError("paid while unapproved")):
            rejected, inactive, flipped_meta = self.update(flipped, passed)
        self.assertEqual(meta["family"], flipped_meta["family"])
        self.assertEqual(flipped_meta["expired"], 1)
        self.assertEqual((rejected[0], inactive), (0, ()))
        self.assertEqual(self.update(previous=inactive)[1], passed)

    def test_delay_gap_and_duplicate_slot(self):
        self.slots[0, 63] = p.CUT - 1  # not released at discovery
        self.slots[1, 63] = p.CUT - p.D
        with patch.object(p.screen, "random_bundle_propose", wraps=p.screen.random_bundle_propose) as f:
            self.update()
        self.assertEqual([len(c.args[0]) for c in f.call_args_list], [63, 63, 64, 64])
        self.slots[2, 0] = self.slots[0, 0]
        with self.assertRaises(ValueError):
            self.update()

    def test_unmatched_probe_failure_not_charged(self):
        actual = self.zero.copy()
        actual[0] = 1
        self.y[1:, :] = 0
        selected, errors = p.matched_audit(self.zero, actual, self.x, self.y)
        self.assertEqual((selected.sum(), errors.sum()), (2, 0))
        self.y[0, 0] = 0
        self.assertEqual(p.matched_audit(self.zero, actual, self.x, self.y)[1].sum(), 1)

    def test_frozen_multiplicity_and_cost(self):
        family = (p.Pair(0, 3, 1), p.Pair(1, 3, -1))
        _, evidence = p.confirm(family, self.x, self.y, self.slots, 3)
        self.assertAlmostEqual(evidence[0]["adjusted"], .60**32 * 2 * 3)
        self.assertEqual(p._tail(0, 0), 1)
        values = [1., 1., 1., 10.]
        self.assertTrue(p.matched_cost(values, values)["matched"])
        self.assertFalse(p.matched_cost(values, [1.]*4)["matched"])
        with self.assertRaises(ValueError):
            p.matched_cost(values, [1., 0., 2., np.nan])

    def test_stream_single_read_and_budget(self):
        import torch
        torch.set_num_threads(1)
        for mode in p.MODES:
            row = p.run(22612001, 3, mode, steps=1, budget_ms=1.e-12)
            self.assertEqual(row["reads"], 3 * p.T)
            self.assertEqual(row["probe_reads"], 3 * p.ARMS * p.n)
            self.assertFalse(row["within_budget"])
            self.assertTrue(all(t["deadline_miss"] and not t["changed"] for t in row["history"]))
