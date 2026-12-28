"""Counterexamples and negative controls for finite board interventions."""
from itertools import product, combinations
import unittest
import numpy as np

from .geometry import (bank, corr, family, hitting_cost, pack, episodes, panel,
                       projector, rowspace, run, reference)


class Tests(unittest.TestCase):
    def test_empty_and_redundant(self):
        self.assertEqual(hitting_cost([{3,4},{4,5}],[4]),0)
        self.assertEqual(hitting_cost([{3,4},{4,5}],[]),1)
        self.assertEqual(hitting_cost([{3,4},{4,5},{3,5}],[]),2)
        with self.assertRaises(ValueError):
            hitting_cost([set()],[])

    def test_all_ternary_miniatures(self):
        # Exhaustive check over all 19,683 arrays, including unreachable counts.
        groups={}
        for b in product(range(3),repeat=9):
            m=tuple(i for i,y in enumerate(b) if y)
            x=tuple(i for i in m if b[i]==1)
            o=tuple(i for i in m if b[i]==2)
            key=m,corr(x,3),corr(o,3)
            groups[key]=groups.get(key,0)+1
        self.assertEqual(max(groups.values()),2)

    def test_full_fibres_on_both_sides(self):
        for n in (5,7):
            seen=set()
            for board,c,x,y in family(n):
                m=tuple(np.flatnonzero(board))
                key=m,corr(np.flatnonzero(board==1),n)
                self.assertNotIn(key,seen)
                seen.add(key)
                self.assertTrue(np.array_equal(np.abs(board),np.abs(-board)))
                self.assertEqual(corr(np.flatnonzero(board==-1),n),key[1])
                self.assertEqual(c,reference(m,n))
                self.assertFalse(set(c)&{x,y})
                self.assertNotEqual(x,y)
                # Query at the first occupied site suffices for these swaps.
                self.assertNotEqual(board[m[0]],-board[m[0]])

    def test_single_missing_bit_detected(self):
        _,a,t,_=pack(5)
        s=episodes(a,t,1,0)
        with self.assertRaises(ValueError):
            panel([v[:-1] for v in s],a,5)
        with self.assertRaises(ValueError):
            panel(episodes(a,t,1,0,delay=7),a,5)

    def test_nonwrap_required(self):
        # Periodic autocorrelation on a four-cycle retains the four translations.
        mask={0,1,2,3}
        def periodic(cells):
            return tuple(sorted((i-j)%4 for i in cells for j in cells))
        pairs={(periodic({i}),periodic(mask-{i})) for i in mask}
        self.assertEqual(len(pairs),1)

    def test_response_space_and_rank(self):
        _,_,t,_=pack(5)
        d=rowspace(t,5)
        rank,p=projector(d)
        self.assertEqual(rank,18)
        np.testing.assert_allclose(p@p,p,atol=1e-12)
        np.testing.assert_allclose(d@p,d,atol=1e-12)
        # Rank equals vertex count less component count for signed incidence.
        groups=list(range(25))
        for x,y in t:
            a,b=groups[x],groups[y]
            groups=[a if z==b else z for z in groups]
        self.assertEqual(rank,25-len(set(groups)))

    def test_exact_direction_reduction(self):
        z=run()
        self.assertEqual((z['training_fibres'],z['test_fibres']),(258,2884))
        self.assertEqual(z['hit_costs'],[2])
        self.assertLess(z['linear_reduction_error'],1e-12)
        self.assertLess(z['gauge_error'],1e-12)
        self.assertEqual(z['frame_checks'],25136)
        self.assertTrue(z['heldout_quadratic']['coverage']>z['heldout_linear']['coverage']>.5)
        self.assertTrue(z['panels'][0]['rank_negative']>0)


if __name__=='__main__':
    unittest.main()
