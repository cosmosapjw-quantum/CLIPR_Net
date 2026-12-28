import unittest

import torch

from studies.followup.r5_isolation import IsolatedR5, audit


class TestIsolatedR5(unittest.TestCase):
    def test_frozen_reference_and_score_gradients(self):
        data = audit()
        self.assertGreater(data["archived_batch_max_drift"], 1e-12)
        self.assertLess(data["corrected_batch_max_drift"], 1e-12)
        self.assertEqual(data["archived_off_reconstructions"], 2)
        self.assertEqual(data["corrected_off_reconstructions"], 0)
        self.assertEqual(data["mixed_reconstructions"], 1)
        for name in ("query", "key"):
            self.assertEqual(data[f"k1_{name}_gradient_norm"], 0.)
            self.assertGreater(data[f"k2_{name}_gradient_norm"], 0.)

    def test_masked_path_executes_only_selected_rows(self):
        x = torch.randn(6, 4, 2, dtype=torch.double, generator=torch.Generator().manual_seed(125))
        c = torch.arange(6) % 2
        gate = torch.arange(6) % 3 == 0
        model = IsolatedR5(42).double().eval()
        calls = []
        h = model.net.msg_mlp.register_forward_hook(lambda m, a, y: calls.append(y.size(0)))
        try:
            base = model(x, c, False)
            half = model(x, c, gate)
            self.assertEqual(calls, [2])
            self.assertEqual(model.net.reconstruct_activations, 2)
            self.assertEqual(model.net.edges_executed, 8)
            self.assertEqual(model.net.routing_activations, 4)
        finally:
            h.remove()
        single = torch.cat([model.net(xx[None], cc[None]) for xx, cc in zip(x, c)])
        expected = torch.where(gate[:, None], single, base)
        torch.testing.assert_close(half, expected, atol=1e-12, rtol=1e-12)
        with self.assertRaises(ValueError):
            model(x, c, gate.int())

    def test_off_training_does_not_touch_graph(self):
        x = torch.randn(5, 4, 2, generator=torch.Generator().manual_seed(93))
        c = torch.arange(5) % 2
        model = IsolatedR5(9)
        model(x, c, False).sum().backward()
        self.assertIsNone(model.net.enc.weight.grad)
        self.assertIsNotNone(model.net.base_head[0].weight.grad)

    def test_unrelated_scene_has_zero_cross_gradient(self):
        for k in (1, 2):
            x = torch.randn(4, 4, 2, dtype=torch.double, requires_grad=True,
                            generator=torch.Generator().manual_seed(138))
            model = IsolatedR5(73, top_k=k).double()
            out = model(x, torch.arange(4) % 2)
            g, = torch.autograd.grad(out[0, 0], x)
            self.assertGreater(g[0].abs().max().item(), 0.)
            self.assertEqual(g[1:].abs().max().item(), 0.)


if __name__ == "__main__":
    unittest.main()
