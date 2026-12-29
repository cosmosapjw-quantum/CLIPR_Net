import unittest
import torch
from clipr_discovery.latent import ResponseField


class TestResponseField(unittest.TestCase):
    def test_permutation(self):
        torch.manual_seed(781)
        bags=torch.randn(12,6,2,8)
        for name in ("generic","narrow","dense","projected"):
            net=ResponseField(name)
            logits=net(bags)
            self.assertEqual(tuple(logits.shape),(12,4))
            torch.testing.assert_close(logits,net(bags.flip(1)))
            with self.assertRaises(ValueError):
                net(bags[:,:0])
            logits.square().sum().backward()
            for p in net.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_compilation(self):
        torch.manual_seed(773)
        bags=torch.randn(16,5,2,8,dtype=torch.double)
        for kind in ("projected","dense"):
            net=ResponseField(kind).double()
            m=net.matrix()
            expected=torch.einsum("bnd,kde,bne->bk",bags[:,:,0],m,bags[:,:,1])/5**.5
            torch.testing.assert_close(net(bags),expected)
        with self.assertRaises(ValueError):
            ResponseField("generic").matrix()

    def test_negative_control(self):
        torch.manual_seed(779)
        x=torch.randn(12,6,2,8)
        transformed=x.clone()
        transformed[:,1::2]*=-1
        net=ResponseField("projected")
        torch.testing.assert_close(net(x),net(transformed))
        for a in (x,transformed):
            a[:,:,1]=a[:,:,1].roll(1,1)
        torch.testing.assert_close(net(x),-net(transformed))
