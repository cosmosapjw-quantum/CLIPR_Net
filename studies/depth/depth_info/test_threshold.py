"""Independent bitstring and finite-horizon checks."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import unittest
import json

from .threshold import count_success, decision, frame, run


def brute(width, repeats, high=F(4,5), low=F(1,5)):
    """Fix the first move as target by symmetry. Enumerate ordered bits."""
    reward = 0
    for bits in product((0,1), repeat=width*repeats):
        p = F(1)
        counts = [0]*width
        for i,v in enumerate(bits):
            p1 = high if i<repeats else low
            p *= p1 if v else 1-p1
            counts[i//repeats] += v
        if counts[0] == max(counts):
            reward += p / counts.count(counts[0])
    return reward


class Checks(unittest.TestCase):
    def test_bitstrings(self):
        for width,repeats in [(8,1),(4,2),(2,3),(2,4),(1,8),(3,3)]:
            self.assertEqual(count_success(width,repeats), brute(width,repeats))

    def test_endpoints(self):
        for width in (1,2,8):
            for repeats in (1,4):
                for p in (F(0), F(1,3), F(1)):
                    self.assertEqual(count_success(width,repeats,p,p),F(1,width))
                self.assertEqual(count_success(width,repeats,F(1),F(0)),1)
        with self.assertRaises(ValueError):
            count_success(2,0)

    def test_cost_gate(self):
        self.assertEqual(8, 2+2*3)
        for joint,delta in [(7,F(-2842528,10**8)),(10,F(11288672,10**8))]:
            r=frame(F(joint,20))
            self.assertEqual(F(r["difference"]["exact"]),delta)
            offset=[F(v['exact']) for v in r['joint_probabilities']]
            self.assertEqual(sum(offset),1)
            self.assertEqual(sum(offset[:2]),F(17,20))
            self.assertEqual(offset[0]+offset[2],F(1,2))
        with self.assertRaises(ValueError):
            frame(F(6,20))

    def test_threshold(self):
        h = F(17,20)*brute(8,1)/brute(2,3)
        self.assertEqual(frame(h)['difference']['exact'],'0')
        self.assertGreater(frame(h+F(1,10**6))['difference']['value'],0)
        self.assertLess(frame(h-F(1,10**6))['difference']['value'],0)

    def test_general_utility(self):
        # q values are quarters. Enumerate thresholds in four equal parts.
        rows=[(F(1,2),0,[0,2],True,[F(1,4),1,F(3,4)],0),
              (F(1,4),0,[0,2],True,[1,F(1,4),F(1,2)],0),
              (F(1,8),1,[0,1],False,[1,0,1],1),
              (F(1,8),1,[0,1],True,[F(1,2),F(1,2),1],1)]
        answer=decision(rows)
        attainable=chosen=F(0)
        for p,_,m,on_time,q,a in rows:
            for k in range(1,5):
                winners={j for j in m if q[j]>=F(k,4)}
                attainable+=p*on_time*bool(winners)/4
                chosen+=p*on_time*(a in winners)/4
        self.assertEqual(answer["timely_coverage"],attainable)
        self.assertEqual(answer["score"],chosen)
        self.assertEqual(answer["best"],F(9,16))
        self.assertEqual(chosen,attainable*answer["vulnerability"]-answer["regret"])

    def test_hidden_action(self):
        with self.assertRaises(ValueError):
            decision([(F(1,2),0,[0,1],1,[1,0],0),(F(1,2),0,[0,1],1,[0,1],1)])
        with self.assertRaises(ValueError):
            decision([(F(1,2),0,[0,1],1,[1,0],0),(F(1,2),0,[0],1,[0,1],0)])
        with self.assertRaises(ValueError):
            decision([(F(1),0,[0],1,[1,0],1)])

    def test_zero_coverage(self):
        for ok,q in [(False,[1,1]),(True,[0,1])]:
            z=decision([(F(1),0,[0],ok,q,0)])
            self.assertIsNone(z["vulnerability"])
            self.assertEqual(z["best"],0)
            self.assertEqual(z["score"],0)

    def test_horizon(self):
        # Two-step game. Stop pays .5. Continue gives .75 under broad
        # then zero under selective. Broad continues 1/4 of the time.
        b,d=F(1,4),F(3,4)
        stop,base,new=F(1,2),F(3,4),F(0)
        old=(1-b)*stop+b*base
        alt=(1-d)*stop+d*new
        first=(d-b)*(base-stop)
        self.assertGreater(first,0)
        self.assertLess(alt-old,0)
        self.assertEqual(alt-old,first+d*(new-base))
        self.assertNotEqual(alt-old,first+b*(new-base))

    def test_evidence(self):
        observed=run()
        saved=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
        for a,b in zip(observed.pop("min_entropy_nats"),saved.pop("min_entropy_nats")):
            self.assertAlmostEqual(a,b,places=12)
        self.assertEqual(observed,saved)


if __name__ == '__main__':
    unittest.main()
