from itertools import permutations
import unittest

import numpy as np
import torch
from clipr_discovery.context import locate, Field


class TestContext(unittest.TestCase):
    def test_exhaustive_screen(self):
        rng=np.random.default_rng(1515)
        x=rng.integers(0,3,(6,22,2,4))
        y=rng.choice([-1,1],(6,22))
        est,info=locate(x,y,3)
        for j in range(6):
            scores=[]
            for a in range(4):
                for b in range(4):
                    t=np.zeros((2,3,3))
                    for k,row in enumerate(x[j]):
                        t[:,row[0,a],row[1,b]]+=[y[j,k],1]
                    scores.append(((t[0]**2/np.maximum(t[1],1)).sum(),a,b,t))
            _,a,b,t=max(scores,key=lambda u:u[0])
            self.assertEqual([a,b],est[j].tolist())
            np.testing.assert_equal(info[j].numpy(),t)

    def test_constant_score(self):
        x=np.ones((2,6,2,3),np.uint8)
        est,info=locate(x,np.tile([1,-1],(2,3)),2)
        self.assertFalse(est.any())
        self.assertFalse(info[:,0].any())

    def test_bad_inputs(self):
        x=np.ones((2,6,2,3),int)
        for a,y in [(x.astype(float),np.ones((2,6))),(-x,np.ones((2,6))),
                    (x,np.ones((2,5))),(x,np.zeros((2,6))),(x*12,np.ones((2,6)))]:
            with self.assertRaises(ValueError):
                locate(a,y)
        with self.assertRaises(ValueError):
            Field(3)
        with self.assertRaises(ValueError):
            Field(1)(torch.zeros(3,2,4,4),exchange=True)

    def test_equivariance_and_graph(self):
        torch.manual_seed(300)
        torch.set_num_threads(1)
        a=torch.randint(-2,3,(4,4,4)).float()
        s=torch.stack([a,a.abs()],dim=1)
        for rounds in range(3):
            net=Field(rounds)
            out,m=net(s,trace=True)
            self.assertTrue(out.isfinite().all())
            out.square().sum().backward()
            for p in net.parameters():
                self.assertTrue(p.grad.isfinite().all() and p.grad.norm()>0)
            for values in m:
                for w in values:
                    torch.testing.assert_close(w.sum(2),torch.ones_like(w.sum(2)))
                    self.assertFalse(w.diagonal(dim1=-1,dim2=-2).any())
            with torch.no_grad():
                for p in permutations(range(4)):
                    q=[1,3,0,2]
                    torch.testing.assert_close(net(s[:,:,list(p)][:,:,:,q]),out[:,list(p)][:,:,q])

    def test_exchange_and_ties(self):
        s=torch.zeros(4,2,3,3)
        out,m=Field(2)(s,trace=True)
        self.assertTrue(out.isfinite().all())
        torch.testing.assert_close(m[0][0][0],(1-torch.eye(3))/2)
        a=Field(0)
        torch.testing.assert_close(a(s),a(s,exchange=True))
