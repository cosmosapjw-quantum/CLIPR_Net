"""Causal invariants and aggregate checks for the board controller."""

from copy import deepcopy
import importlib.util
import json
import lzma
from pathlib import Path
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent


def module(path):
    spec = importlib.util.spec_from_file_location(
        "qreuse_" + path, HERE / (path + ".py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


run = module("run")
audit = module("audit")
B = run.B


class Gate(unittest.TestCase):
    def test_age_boundary(self):
        n = np.array([20, 20, 20, 20])
        for i, t in enumerate((0, 8, 24, 64, 256)):
            e = np.full(4, 2)
            if i < 4:
                e[i] = 3
            self.assertEqual(run.lifetime(n, e), t)
        self.assertEqual(run.lifetime([20, 0, 20, 20] * np.ones(4), np.zeros(4)), 8)

    def test_lock_before_access(self):
        mem = run.Cache()
        r = np.full(B, 17)
        base = np.zeros(B, int)
        fresh = np.arange(B) % 2 + 1
        g = np.ones(B)
        mem.issue(0, r, g, base, fresh, False)
        self.assertEqual(mem.lane[17], 0)
        self.assertEqual(mem.action[17], 1)
        old = mem.pending[1].copy()
        mem.release(1, None)
        self.assertFalse(mem.audit)
        self.assertTrue((old == 0).all())
        self.assertEqual(mem.cut, -1.0)
        rec = np.zeros((B, 9, 8))
        rec[:, :3, 3] = 1
        mem.release(2, (rec, base, np.ones(B)))
        self.assertEqual(mem.cut, 1.0)
        self.assertEqual(mem.ttl, 0)
        self.assertEqual(mem.audit[-1][11], 0)
        self.assertFalse(mem.route("Reuse", 3, r, g)[1].any())
        self.assertTrue(mem.route("Forever", 3, r, g)[1].all())
        mem.ttl = 8
        self.assertTrue(mem.route("Reuse", 8, r, g)[1].all())
        self.assertFalse(mem.route("Reuse", 9, r, g)[1].any())

    def test_margin_sufficient_condition(self):
        rng = np.random.default_rng(1)
        p = rng.standard_normal((1000, 9))
        mask = np.ones_like(p, dtype=bool)
        mask[:, 5:] = False
        d = rng.standard_normal(p.shape) / 3
        eligible = run.margin(p, mask) > np.ptp(d[:, :5], axis=1)
        self.assertTrue(eligible.any())
        self.assertTrue(
            np.array_equal(p[eligible, :5].argmax(1), (p + d)[eligible, :5].argmax(1))
        )

    def test_exact_transplant_contrast(self):
        rng = np.random.default_rng(81)
        for n in range(2, 10):
            rec = rng.standard_normal((B, 9, 8))
            rec[:, :, 3] = 0
            rec[:, :n, 3] = 1
            responses = rng.integers(2, size=n)
            out = []
            for j in range(n):
                cache = run.Cache()
                cache.cut = 2.0
                cache.ttl = 8
                cache.action[42] = 0
                cache.source[42] = 0
                cache.issue(
                    8,
                    np.full(B, 42),
                    np.ones(B),
                    np.zeros(B, int),
                    np.full(B, n - 1),
                    True,
                )
                cache.release(10, (rec, np.full(B, j), np.full(B, responses[j])))
                out.append(cache.audit[-1][-1] / B)
            self.assertAlmostEqual(
                float(np.mean(out)), responses[0] - responses[n - 1], places=12
            )

    def test_feedback_skipped(self):
        class Pattern:
            def __call__(self, x):
                return run.torch.zeros(len(x), 9)

        class Count:
            calls = rows = 0

            def __call__(self, x):
                self.calls += 1
                self.rows += len(x)
                return run.torch.zeros(len(x), 9)

        f = Count()
        v = run.gated(Pattern(), f, "Reuse", 801, "cpu")
        self.assertEqual((f.calls, f.rows), (32, 4096))
        self.assertEqual(v["blocks"][-1][2:], [32, 0, 4096, 0, 0])

    def test_archive(self):
        with lzma.open(HERE / "cache.json.xz", "rt") as f:
            raw = json.load(f)
        got = audit.report(raw)
        self.assertEqual(got, json.loads((HERE / "summary.json").read_text()))
        v = next(v for v in raw["runs"] if v["mode"] == "Reuse")
        for key, col in (
            ("cache", 2),
            ("cache", 3),
            ("cache", 11),
            ("blocks", 4),
            ("pulses", 0),
        ):
            q = deepcopy(v)
            q[key][0][col] += 1
            with self.assertRaises(AssertionError):
                audit.metrics(q)


if __name__ == "__main__":
    unittest.main()
