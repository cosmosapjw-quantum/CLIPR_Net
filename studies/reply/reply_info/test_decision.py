"""Recheck signed classification by direct exhaustive policy evaluation."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import unittest

from .decision import signed_value, cases, binary_tests, crossing, run


def brute(rows):
    signals = list({z for p,t,z,a,b in rows if t})
    best = F(0)
    for switches in product([0,1], repeat=len(signals)):
        rule = dict(zip(signals,switches))
        best = max(best, sum(p*(b if rule[z] else a) for p,t,z,a,b in rows if t))
    no_signal = max(sum(p*r[j] for p,t,*r in rows if t) for j in (1,2))
    return best, best-no_signal


class Reply(unittest.TestCase):
    def test_grid(self):
        # 4 atoms, each of mass one fourth. Payoff pairs, receipts and timing vary.
        events = [(F(1,4),t,z,F(a,2),F(b,2))
                  for t,z,a,b in product([False,True],range(2),range(3),range(3))]
        anchor = (F(1,4),True,0,F(1),F(0))
        for triple in product(events, repeat=3):
            rows = [anchor,*triple]
            got = signed_value(rows)
            self.assertEqual((got['score'],got['premium']), brute(rows))
            self.assertTrue(0 <= got['premium'] <= min(got['positive'],got['negative']))

    def test_exact_signs(self):
        for t, gain in [(0,F(9,128)),(F(3,8),F(-3,128))]:
            s=signed_value(cases(t))
            self.assertEqual(s['score'], F(105,128))
            self.assertEqual(s['gain'], gain)
            self.assertEqual(s['posterior_guess'],1)
        for fail, gain in [(0,F(-2,128)), (F(1,64),F(-1,128)), (F(1,16),F(2,128))]:
            self.assertEqual(signed_value(cases(F(5,16),fail))['gain'],gain)

    def test_direction_and_area(self):
        for u,m,v in product(range(5),repeat=3):
            if m>u:
                continue
            flip,value=crossing(F(u,4),F(m,4),F(v,4))
            self.assertEqual(flip, u>m and min(u,v)<m)
            self.assertEqual(value,F(sum(v<=i<m for i in range(4)),4))
        flip,apparent=crossing(1,F(3,4),F(1,2))
        self.assertTrue(flip)
        self.assertEqual(apparent,F(1,4))
        # The rival actually loses 3/4 upon examining its own omitted reply.
        a=min(F(1),F(1,2))
        b=min(F(3,4),F(0))
        self.assertEqual(b-a,F(-1,2))
        self.assertEqual(b-a,(1-a)-(F(3,4)-b)-(1-F(3,4)))

    def test_overlapping_rescues(self):
        for m,x,y,z in product(range(5),repeat=4):
            before = m-min(m,x)
            both = m-min(m,x,y)
            self.assertEqual(both-before, max(0,min(m,x)-y))
            add = (m-min(m,x,z,y))-(m-min(m,x,z))
            self.assertTrue(0 <= add <= both-before <= m)

    def test_measuring_consequence_changes_decision(self):
        # One receipt, 3:1 odds of a positive gain, but larger harm on the minority.
        rows = [(F(3,4),True,0,F(1,2),F(5,8)),(F(1,4),True,0,F(1,2),0)]
        v=signed_value(rows)
        self.assertEqual(v['gain'],0)
        self.assertEqual(v['positive']-v['negative'],F(-1,32))
        self.assertEqual(v['posterior_guess'], F(4,7))

    def test_nonadditive(self):
        for q, expected in [(F(2,3),[0,0,F(1,72)]),(F(1),[0,F(1,8),F(1,8)])]:
            for n,gain in enumerate(expected):
                rows=list(binary_tests(n,q))
                result=signed_value(rows)
                self.assertEqual(gain,result['premium'])
                self.assertEqual((result['score'],gain),brute(rows))

    def test_zero_and_bad(self):
        for a,b,t in [(0,0,True),(1,1,True),(1,0,False)]:
            r=signed_value([(1,t,'x',a,b)])
            self.assertIsNone(r['posterior_guess'])
            self.assertEqual(r['gain'],0 if t else -a)
        for rows in ([],[(F(1,2),True,1,1,0)],[(1,True,0,1,2)],[(1,0,1,1,0)]):
            with self.assertRaises(ValueError):
                signed_value(rows)

    def test_regeneration(self):
        self.assertEqual(json.loads(json.dumps(run(),default=str)),
                         json.loads(Path(__file__).with_name('evidence.json').read_text()))
