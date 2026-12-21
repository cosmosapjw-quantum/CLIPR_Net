"""Exact fixtures for the exploratory relation screen. These are not trials."""
from math import exp, log, sqrt
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / "studies" / "joint" / "screen.py").is_file():
    sys.path.insert(0, str(ROOT))
    try:
        from studies.joint import screen as joint
    finally:
        sys.path.pop(0)
else:
    joint = None


def balanced(kind):
    # Replicated cells implement exact conditional means, only for algebra checks.
    x = np.tile(np.arange(64), 20)
    a, b, c = (joint.chars(x, [32, 2, 8]) * [-1, 1, -1]).T
    sign = np.where(a > 0, b, c) if kind == "mux" else a
    bit = np.repeat(np.arange(20), 64) < np.where(sign > 0, 17, 3)
    return x, bit, sign


@unittest.skipIf(joint is None, "needs the source checkout")
class JointScreenTests(unittest.TestCase):
    def test_spectrum_and_gain(self):
        x, bit, sign = balanced("mux")
        beta = (bit - 0.5) @ joint.chars(x, np.arange(1, 64)) / len(x)
        support = np.flatnonzero(beta)
        self.assertEqual((support + 1).tolist(), [2, 8, 34, 40])
        np.testing.assert_allclose(abs(beta[support]), 0.175)
        self.assertLess(max(abs(beta)), 0.10 + sqrt(log(126) / 256))
        rule, tests, accept = joint.screen(np.tile(x, 2), np.tile(bit, 2))
        self.assertTrue(accept)
        self.assertGreater(len(rule.masks), 1)
        np.testing.assert_array_equal(rule.ask(x), sign > 0)
        for key, expected in [("default", 0.125), ("always", 0.225), ("single", 0.0875)]:
            self.assertAlmostEqual(tests[key]["advantage"], expected)
        self.assertEqual(tests["single"]["disagreements"], 320)
        self.assertAlmostEqual(tests["single"]["p_bound"], exp(-2*112**2/(320*1.2**2)))

    def test_suffix_cannot_change_proposal(self):
        x, bit, _ = balanced("mux")
        rule, _, accept = joint.screen(np.tile(x, 2), np.tile(bit, 2))
        changed, _, accept_flip = joint.screen(np.tile(x, 2), np.r_[bit, ~bit])
        self.assertEqual(rule, changed)
        self.assertTrue(accept)
        self.assertFalse(accept_flip)

    def test_nulls_and_identical_rules(self):
        x, bit, _ = balanced("single")
        for y in [np.zeros_like(bit), np.ones_like(bit), bit]:
            _, _, accept = joint.screen(np.tile(x, 2), np.tile(y, 2))
            self.assertFalse(accept)
        x, bit, _ = balanced("mux")
        _, tests, accept = joint.screen(x, bit, terms=1)
        self.assertFalse(accept)
        self.assertEqual(tests["single"]["p_bound"], 1.0)
        self.assertEqual(tests["single"]["disagreements"], 0)

    def test_bounded_dictionary(self):
        x = [0, 1, 2**49, 2**49 + 1] * 5
        y = [0, 1, 1, 0] * 5
        args = dict(width=50, budget=7, terms=2, seed=29)
        rule, _, _ = joint.screen(x, y, **args)
        self.assertEqual(rule, joint.screen(x, y, **args)[0])
        self.assertLessEqual(len(rule.masks), 2)
        np.testing.assert_array_equal(joint.chars(x, [2**49 + 1])[:, 0], 1 - 2 * np.array(y))

    def test_rejects_wrong_feedback_shape_or_missing_bits(self):
        for x, y in [([1, 2], [[0, 1], [1, 0]]), ([1, 2], [0, np.nan]),
                     ([0], [0]), ([64, 1], [0, 1]), ([-1, 0], [0, 1])]:
            with self.assertRaises(ValueError):
                joint.screen(x, y)
