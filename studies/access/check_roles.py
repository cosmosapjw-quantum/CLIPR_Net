from fractions import Fraction as F
import unittest
from roles import accuracy, decision_examples, exhaustive


class CaseTests(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(accuracy(2, 9, 1), 1)
        self.assertEqual(accuracy(4, 2, 1), F(9, 16))
        self.assertEqual(accuracy(4, 2, 2), F(3, 4))
        self.assertEqual(accuracy(4, 2, 3), F(3, 4))
        self.assertEqual(accuracy(4, 2, 4), 1)
        self.assertEqual(accuracy(4, 2, 5), 1)
        for args in [(1,0,1), (3,2,1), (4,-1,2), (4,2,0)]:
            with self.assertRaises(ValueError):
                accuracy(*args)

    def test_classes(self):
        self.assertEqual(decision_examples(),
                         {'shared_action': ('7/8','7/8'),
                          'conflicting_actions': ('1/2','3/4'),
                          'common_tie': ('5/8','5/8')})

    def test_small_oracles(self):
        for n, length in [(2,2),(4,0),(4,1)]:
            out = exhaustive(n,length)
            self.assertEqual(out['one_fewer_best'], '1/2')
            self.assertEqual(out['optimal_scores'][-1], '1')


if __name__ == '__main__':
    unittest.main()
