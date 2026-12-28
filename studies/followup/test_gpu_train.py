"""Objective, data and serialization safeguards for the GPU policy experiment."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from clipr_net.quartz_gpu import load_canonical_weights, train_clipr_quartz_weights
from studies.followup.gpu_train import ARMS, compare, objective, policy_arena, train


class FeedbackPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_sign_and_mask(self):
        x = torch.zeros(3, 3, requires_grad=True)
        value = torch.zeros(3, requires_grad=True)
        mask = torch.tensor([[True, True, False]] * 3)
        selected = torch.tensor([[1.,0.,0.]] * 3)
        reward = torch.tensor([1.,0.,-1.])
        loss = objective(x, value, mask, selected, reward, 'terminal')
        loss.backward()
        target = torch.tensor([[-1/3,1/3,0.], [-1/6,1/6,0.], [0.,0.,0.]])
        torch.testing.assert_close(x.grad, target)
        torch.testing.assert_close(value.grad, -2*reward/3)

    def test_uniform_control_and_canonical_parity(self):
        with TemporaryDirectory() as folder:
            old = Path(folder)/'old.clprw'
            train_clipr_quartz_weights(old, seed=142, n_games=8, epochs=1)
            ref = load_canonical_weights(old)[0]
            rows = []
            for arm in ARMS:
                path = Path(folder)/(arm+'.clprw')
                meta = train(path, 142, 8, 1, arm)
                actual, spec, digest, _ = load_canonical_weights(path)
                self.assertEqual(spec['arm'], arm)
                self.assertEqual(meta['weights_sha256'], digest)
                self.assertEqual(ref.keys(), actual.keys())
                if arm == 'imitation':
                    for key in ref:
                        torch.testing.assert_close(ref[key], actual[key], rtol=0, atol=0)
                else:
                    self.assertTrue(any(not torch.equal(ref[key], actual[key]) for key in ref))
                outcome = policy_arena(path, 143, 12)
                self.assertEqual(sum(outcome['wdl']), 24)
                self.assertEqual(outcome, policy_arena(path,143,12))
                for i, (moves, score) in enumerate(zip(outcome['moves'], outcome['scores'])):
                    self.assertEqual(len(set(moves)), len(moves))
                    w = [set(moves[k::2]) for k in range(2)]
                    lines = ('012','345','678','036','147','258','048','246')
                    wins = [any(set(map(int,line)) <= player for line in lines) for player in w]
                    self.assertEqual(score, int(wins[i%2])-int(wins[1-i%2]))
                rows.append(dict(meta, policy=outcome, total_ms=1.))
            self.assertFalse(compare(rows)['superiority_claimed'])
            with self.assertRaises(ValueError):
                compare(rows[:1])
            rows[0]['updates'] += 1
            with self.assertRaises(ValueError):
                compare(rows)


if __name__ == '__main__':
    unittest.main()
