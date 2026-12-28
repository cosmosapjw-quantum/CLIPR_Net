from dataclasses import FrozenInstanceError
from fractions import Fraction as F
import unittest

from studies.followup.feedback import DelayedPair, exact_control, run


class TestDelayedPair(unittest.TestCase):
    def test_frozen_predictions_early_receipt_and_replay(self):
        p = DelayedPair(8)
        m = [.1, .8]
        row = p.issue(1, 2, 1, 0, .3, m)
        m[:] = [1., 0.]
        self.assertEqual(row.means, (.1, .8))
        with self.assertRaises(FrozenInstanceError):
            row.candidate = 0
        for receipt in [(0, 2, row.action, 1), (0, 3, 1-row.action, 1),
                        (0, 7, row.action, 7), (True, 4, row.action, 1)]:
            with self.assertRaises(ValueError):
                p.receive(*receipt)
        self.assertEqual((p.count, p.pending), (0, 1))
        with self.assertRaises(ValueError):
            p.final_mean()
        z = p.receive(row.serial, 3, row.action, 1)
        self.assertAlmostEqual(z.difference, .7 + (.2/.3 if row.action else -.9/.7))
        with self.assertRaises(ValueError):
            p.receive(row.serial, 4, row.action, 1)
        self.assertEqual((p.count, p.pending, p.final_mean()), (1, 0, z.difference))

    def test_support_and_no_divergence_on_identical_policies(self):
        p = DelayedPair(10)
        for prob in (.01, 1, float("nan"), -.1, True, 1j):
            with self.assertRaises(ValueError):
                p.issue(2, 1, 1, 0, prob)
        r = p.issue(0, 4, 0, 0, .2)
        s = p.issue(1, 1, 1, 1, .7)
        p.receive(s.serial, 2, s.action, 0)
        p.receive(r.serial, 4, r.action, 1)
        self.assertEqual(p.final_mean(), 0.)

    def test_exact_uniform_cancellation_is_contrast_only(self):
        z = exact_control(logging=(F(1, 2),)*2)
        self.assertEqual(z["true"], z["legacy"])
        self.assertNotEqual(z["true_candidate"], z["legacy_candidate"])
        self.assertEqual(z["true_candidate"], z["paired_candidate"])

    def test_exact_nonuniform_reversal_and_zero_effect(self):
        z = exact_control()
        self.assertEqual((z["true"], z["legacy"], z["paired"]), ("1/20", "-23/100", "1/20"))
        z = exact_control(p1=(F(4, 5),)*2)
        self.assertEqual((z["true"], z["legacy"], z["paired"]), ("0", "-6/25", "0"))

    def test_single_read_simulation(self):
        z = run()
        self.assertEqual(z["received"], z["issued"])
        self.assertLess(abs(z["paired_difference"]-.05), .03)
        self.assertLess(abs(z["legacy_difference"]+.23), .03)


if __name__ == "__main__":
    unittest.main()
