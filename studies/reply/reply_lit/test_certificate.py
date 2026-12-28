"""Boundary cases and independent exhaustive controls for one-reply bounds."""
import json
from pathlib import Path
import unittest

if __package__:
    from .certificate import bounds, decide, run
else:
    from certificate import bounds, decide, run


class TestCandidate(unittest.TestCase):
    def test_tied_predecision(self):
        self.assertEqual(decide(bounds((2,2),(2,2),(1,1))),'forced')

    def test_tied_postdecision(self):
        self.assertEqual(decide(bounds((2,2),(1,1),(1,1))),'safe')

    def test_incumbency_tightens_bound(self):
        self.assertEqual(decide(bounds((1,1),(0,4),(1,3))),'safe')

    def test_excluded_by_context(self):
        self.assertEqual(decide(bounds((4,4),(0,4),(0,4))),'unresolved')
        self.assertEqual(decide(bounds((4,4),(0,4),(0,4), (0,0))),'safe')

    def test_inconsistent_priority(self):
        self.assertIsNone(bounds((1,2),(3,3),(1,2)))

    def test_inconsistent_context(self):
        self.assertIsNone(bounds((4,4),(2,3),(1,2), (-2,-1)))

    def test_data_validation(self):
        with self.assertRaises(ValueError):
            bounds((1,0),(1,2),(1,2))

    def test_exact_enumeration(self):
        self.assertEqual(run(),json.loads(Path(__file__).with_name('evidence.json').read_text()))


if __name__=='__main__':
    unittest.main()
