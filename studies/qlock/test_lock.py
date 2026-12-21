"""Independent checks of the single-read protocol and the published aggregate audit."""

from copy import deepcopy
import json
import lzma
from pathlib import Path
import unittest

import numpy as np

import audit
from run_lock import B, D, History


class SingleRead(unittest.TestCase):
    def test_delay_and_tie(self):
        h = History()
        rec = np.zeros((B, 9, 8), dtype=np.float32)
        a = np.zeros(B, dtype=int)
        b = np.ones(B, dtype=int)
        y = np.ones(B, dtype=np.float32)
        n = np.full(B, 2)
        h.queue.append((D, rec, b, y, (n, a, b)))
        for t in range(D):
            h.advance(t)
            self.assertFalse(h.on)
            self.assertEqual(h.events, [])
            self.assertTrue(np.all(h.H == 0))
        h.advance(D)
        self.assertTrue(h.on)
        self.assertEqual(h.events[0], [2, 1., 1., B, B])
        np.testing.assert_equal(h.H[:, 1, 0], .5)
        h.queue.append((D + 8, rec, a, y, (n, a, a)))
        h.advance(D + 8)
        self.assertFalse(h.on)
        self.assertEqual(h.events[-1], [10, 0., 0., 0, 0])

    def test_exact_randomization(self):
        # Exhaust the logging action, holding predictions and potential outcomes fixed.
        rng = np.random.default_rng(772)
        for n in range(2, 10):
            y = rng.integers(0, 2, n).astype(np.float32)
            rec = rng.standard_normal((B, 9, 8)).astype(np.float32)
            for a, b in [(0, n-1), (n-1, 0), (0, 0)]:
                estimates = []
                for j in range(n):
                    h = History()
                    locked = tuple(np.full(B, v) for v in (n, a, b))
                    h.queue.append((D, rec, np.full(B, j), np.full(B, y[j]), locked))
                    h.advance(D)
                    estimates.append(h.events[-1][1:3])
                np.testing.assert_allclose(np.mean(estimates, axis=0), y[b]-y[a], atol=1e-12)


class Archive(unittest.TestCase):
    def test_archive_and_failure_modes(self):
        path = Path(__file__).with_name('lock.json.xz')
        with lzma.open(path, 'rt') as f:
            raw = json.load(f)
        summary = audit.check(raw)
        self.assertEqual(len(summary['groups']), 9)
        self.assertEqual(summary['sequential']['full']['pulses'], 288)
        row = next(r for r in raw['runs'] if r['mode'] == 'Lock')
        for key, column in [('pulses', 0), ('blocks', 2)]:
            corrupted = deepcopy(row)
            corrupted[key][0][column] += 1
            with self.assertRaises(AssertionError):
                audit.metrics(corrupted)

    def test_monitor_extremes(self):
        def design(gain, discord):
            return [{'pulses': [[8*t+2, gain, gain, discord, discord] for t in range(32)]}]
        self.assertEqual(audit.evidence(design(0, 0))['terminal_e'], 1.)
        self.assertTrue(audit.evidence(design(1, B))['crosses_60'])
        self.assertFalse(audit.evidence(design(-1, B))['crosses_60'])


if __name__ == '__main__':
    unittest.main()
