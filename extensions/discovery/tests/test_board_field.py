import unittest
import torch
from clipr_discovery.board_field import BoardField, FAMILIES, margin


class TestBoardField(unittest.TestCase):
    def test_lag_independent_interface(self):
        torch.manual_seed(221)
        x=torch.randn(4,4,5,5)
        pair=torch.tensor([[0,11],[14,20],[1,19],[4,8]])
        for f in FAMILIES:
            model=BoardField(f,5)
            scores=model(x)
            self.assertEqual(tuple(scores.shape),(4,25))
            shifted=margin(scores+2,pair)
            torch.testing.assert_close(shifted,-margin(scores,pair.flip(1)))
            torch.testing.assert_close(scores[:1],model(x[:1]),atol=1e-5,rtol=1e-5)
            margin(scores,pair).square().mean().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())
            with self.assertRaises(ValueError):
                model(x[:,1:])

    def test_uniform_role_mixture(self):
        x=torch.randn(4,25,12)
        net=BoardField('capsule',5)
        with torch.no_grad():
            net.prior.weight.zero_()
            net.prior.bias.zero_()
            net.vote.weight.zero_()
            net.vote.bias.fill_(.5)
        h=net._lift(x)
        torch.testing.assert_close(h,h[:,:1].expand_as(h))
        self.assertTrue((torch.linalg.vector_norm(h,dim=-1)<1).all())
        with torch.no_grad():
            net.vote.bias.zero_()
        torch.testing.assert_close(net._lift(x),torch.zeros_like(h))

    def test_graph_and_ablation(self):
        g=BoardField('graph',3)
        torch.testing.assert_close(g.adj.sum(1),torch.ones(9))
        self.assertEqual(int((g.adj[0]!=0).sum()),3)
        self.assertEqual(int((g.adj[4]!=0).sum()),8)
        self.assertEqual(int(g.adj.diag().sum()),0)
        board=torch.randn(1,4,3,3)
        for f in ('capsule_se','capsule_attn','transformer'):
            m=BoardField(f,3)
            self.assertTrue(torch.isfinite(m(board,'flat')).all())
            if m.caps:
                self.assertTrue(torch.isfinite(m(board,'no_lift')).all())
        with self.assertRaises(ValueError):
            g(board,'flat')

    def test_alternative_attention(self):
        torch.manual_seed(889)
        for k in ('capsule_attn','transformer'):
            for n in (8,15):
                a,b=(BoardField(k,n,fused=f) for f in (False,True))
                b.load_state_dict(a.state_dict())
                x=torch.randn(4,4,n,n)
                torch.testing.assert_close(a(x),b(x),rtol=1e-4,atol=1e-5)
