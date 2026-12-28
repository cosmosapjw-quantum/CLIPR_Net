import unittest
import itertools
import torch
import numpy as np

from . import second, common
from .model import menu, Propose, planes
from .boards import audit_states, judge, rollout
from .recount import two
from .roles import support, noisy


class BoardTests(unittest.TestCase):
    def test_ties_and_short_lists(self):
        order=torch.tensor(list(itertools.product([-1.,0.,1.],repeat=4)))
        for m in range(1,16):
            legal=torch.tensor([bool(m & (1<<j)) for j in range(4)]).expand_as(order)
            proposed,move=menu(order.flip(1),order,legal)
            self.assertTrue(move.equal(order.masked_fill(~legal,-torch.inf).argmax(1)))
            for row in proposed.tolist():
                valid=[a for a in row if a>=0]
                self.assertEqual(len(set(valid)),min(3,m.bit_count()))
                self.assertTrue(all(m & (1<<a) for a in valid))

    def test_two_ply(self):
        for n in (5,7,9):
            x=audit_states(n,128,21)
            np.testing.assert_equal(judge(x,n),np.array([two(b,n) for b in x]))

    def test_delayed_trajectory(self):
        b,a,z,i=rollout(7,47,1700)
        self.assertTrue((b[np.arange(len(b)),a]==0).all())
        for j in np.unique(i):
            rewards=z[i==j]
            self.assertTrue((rewards[1:]==-rewards[:-1]).all())

    def test_no_self_attention(self):
        b=torch.tensor(audit_states(5,16,103))
        v=planes(b.reshape(-1,5,5))
        z,record=Propose('revise')(v,inspect=True)
        self.assertEqual(len(record),2)
        for a in record:
            self.assertEqual(float(a[2].diagonal(dim1=1,dim2=2).detach().sum()),0.)
            torch.testing.assert_close(a[2].sum(2),torch.ones_like(z))

    def test_action_relative_scores(self):
        b=torch.tensor(audit_states(9,9,83))
        a=(b==0).float().argmax(1)
        for role in (True,False):
            model=second.Offset(9,role)
            torch.testing.assert_close(model(b,a),model(b)[torch.arange(len(b)),a])
            x=b.numpy()
            base=second.Initial()
            j,p=common.choose(x,9,base,model)
            q=judge(x,9)
            rank=base(planes(b.reshape(-1,9,9))).detach().numpy()
            for row in range(len(b)):
                self.assertEqual(j[row],max(p[row],key=lambda u:(q[row,u],rank[row,u],-u)))

    def test_discovery(self):
        z=support.run()
        self.assertEqual(z['optima'],[21,51])
        main,low=z['rows']
        self.assertEqual(main['inferred_rank'],18)
        self.assertLess(main['crossing_fraction_upper'],1/258)
        self.assertEqual(main['crossings'],0)
        self.assertGreater(low['crossings'],0)
        self.assertIsNone(low['crossing_fraction_upper'])

    def test_noise(self):
        plan=noisy.cutoff(516,8256)
        self.assertEqual((plan["m"],plan["threshold"]),(19,8))
