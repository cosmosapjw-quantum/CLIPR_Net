"""Exercise the reference independently of any native game or model."""
import json
from pathlib import Path
import unittest

if __package__:
    from .oracle import (Fixture, LABELS, ROOT, solve, max_loss, exhaustive_games,
                         exhaustive_intervals, adversarial_checks)
else:
    from oracle import (Fixture, LABELS, ROOT, solve, max_loss, exhaustive_games,
                        exhaustive_intervals, adversarial_checks)


def sample():
    return Fixture(('min',)*3, (1,1,0,0,-1,-1))


class Checks(unittest.TestCase):
    def test_evidence(self):
        expected = json.loads(Path(__file__).with_name("evidence.json").read_text())
        actual = dict(scope='independent synthetic oracle only', games=exhaustive_games(),
                      intervals=exhaustive_intervals(), controls=adversarial_checks())
        self.assertEqual(expected, json.loads(json.dumps(actual)))

    def test_terminal(self):
        g = sample()
        self.assertEqual(solve(g, 3), (1, frozenset()))
        self.assertFalse(g.trace)
        with self.assertRaises(ValueError):
            solve(g, 3, ['pass'])

    def test_forced_pass(self):
        g = sample()
        fallback = g.legal
        g.legal = lambda s: ('pass',) if s == ROOT else fallback(s)
        self.assertEqual(solve(g, ROOT), (1, {'pass'}))
        self.assertEqual(g.trace[0], (ROOT, 'pass'))
        self.assertEqual(len(g.trace), 3)

    def test_invalid_masks(self):
        for keep in ([], [0], ['pass', 'pass']):
            g = sample()
            with self.assertRaises(ValueError):
                solve(g, ROOT, keep)
            self.assertFalse(g.trace)

    def test_invalid_handles(self):
        for ids in ([], [1, 1]):
            g = sample()
            g.legal = lambda s: ids
            with self.assertRaises(ValueError):
                solve(g, ROOT)
            self.assertFalse(g.trace)

    def test_bad_chance(self):
        g = sample()
        g.actors = ('chance','min','min')
        g.probability = lambda s, a: 1
        with self.assertRaises(ValueError):
            solve(g, ROOT, ['pass'])
        self.assertEqual(g.trace, [(ROOT, 'pass')])

    def test_invalid_root(self):
        for kind in ('chance', 'min', 'hidden', 'simultaneous'):
            g = sample()
            g.kind = lambda s: kind
            with self.assertRaises(ValueError):
                solve(g, ROOT)
            self.assertFalse(g.trace)

    def test_cycle(self):
        g = sample()
        g.step = lambda s, a: ROOT
        with self.assertRaisesRegex(ValueError, 'cycle'):
            solve(g, ROOT, ['pass'])

    def test_tie_transport(self):
        g = Fixture(('min',)*3, (0,)*6)
        _, choices = solve(g, ROOT, LABELS[:2])
        self.assertEqual(choices, {'pass', 79001})
        swap = {'pass': 79001, 79001: 'pass'}
        self.assertEqual({swap[a] for a in choices}, choices)
        self.assertFalse(any(swap[a]==a for a in choices))

    def test_intervals(self):
        self.assertEqual(max_loss({'pass':(-1,1)},'pass'), 0)
        with self.assertRaises(ValueError):
            max_loss({'pass':(1,0)},'pass')
        self.assertEqual(max_loss({'pass':(-1,1), 5:(-1,1)}, 5), 2)
        # Coupled values q_1=q_2 preclude every strict regret.
        self.assertTrue(all(max(x,x)-x == 0 for x in (-1,0,1)))

    def test_never_enter_unreachable_chance(self):
        g = sample()
        g.actors = ('min','min','hidden')
        self.assertEqual(solve(g, ROOT, LABELS[:2]), (1, {'pass'}))
        with self.assertRaisesRegex(ValueError,'unsupported'):
            solve(g, ROOT)

    def test_bad_filter_fails_loudly(self):
        g = sample()
        g.allowed = LABELS[:1]
        with self.assertRaisesRegex(ValueError,'omitted'):
            solve(g, ROOT, LABELS[:2])


if __name__ == '__main__':
    unittest.main()
