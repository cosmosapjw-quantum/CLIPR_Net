import unittest
import numpy as np
from clipr_discovery.retire import Gate


class DelayedGateTest(unittest.TestCase):
    def test_retire_and_new_epoch(self):
        gate = Gate(2, probe=1.)
        for t in range(26):
            # At tick 14 the 13th loss arrives. A win arriving on tick 15
            # predates retirement. Five new wins arrive on ticks 16..20.
            paid = gate.choose(None if t<2 else np.array([t>=15, False]))
            self.assertTrue(paid.all())
            self.assertEqual(gate.active.tolist(), [not 14<=t<20, True])
            gate.commit([1,1], [-1,1])

    def test_recent_and_no_probe(self):
        g=Gate(1, mode='recent',probe=0)
        for t in range(36):
            use=g.choose(None if t<2 else [t>=10])
            self.assertEqual(bool(use[0]),t<9)
            g.commit([1 if use[0] else -1],[-1])

    def test_causality(self):
        g=Gate(1, mode='never')
        with self.assertRaises(RuntimeError):
            g.commit([1],[-1])
        with self.assertRaises(ValueError):
            g.choose([True])
        for _ in range(2):
            mask=g.choose(None)
            mask[:]=True
            with self.assertRaises(ValueError):
                g.commit([1],[-1])
            with self.assertRaises(RuntimeError):
                g.choose(None)
            g.commit([-1],[-1])
        with self.assertRaises(ValueError):
            g.choose([1.])
        with self.assertRaises(ValueError):
            g.choose(None)
