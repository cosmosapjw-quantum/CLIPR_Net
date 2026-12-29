"""Experimental environment. Never pass its hidden fields to the reader."""
from dataclasses import dataclass
import torch


def generator(seed):
    return torch.Generator().manual_seed(seed)


def frame(m, k, g):
    q, r = torch.linalg.qr(torch.randn(m, k, generator=g))
    return q * r.diag().sign()


def law(seed):
    g = generator(seed + 100000)
    u, v = frame(8, 2, g), frame(8, 2, g)
    a = frame(4, 4, g).reshape(4, 2, 2)
    return u @ a @ v.T


def sign(x):
    return torch.where(x >= 0, 1., -1.)


def chosen(field, query):
    return field.gather(1, query[:, None]).squeeze(1)


def shadow(pairs, w):
    x, z = pairs.unbind(2)
    # Independent of the candidate encoder and its normalization.
    return ((x[:, None] @ w) * z[:, None]).sum((2, 3))/pairs.shape[1]**.5


@dataclass
class Batch:
    pairs: torch.Tensor
    query: torch.Tensor
    cheap: torch.Tensor
    _outcome: torch.Tensor

    def feedback(self, answers):
        if answers.shape != self.query.shape or not answers.abs().eq(1).all():
            raise ValueError("one binary decision per trial")
        queue = torch.zeros((len(answers)+2,), dtype=torch.bool)
        queue[2:] = answers.eq(self._outcome)
        return queue[2:]  # Entire batch sealed before drain.


def draw(g, w, batch=128, length=6):
    x = torch.randn(batch, length, 2, 8, generator=g)
    j = torch.randint(4, (batch,), generator=g)
    r = 2*torch.randint(2, (batch,), generator=g).float()-1
    a, b = x.unbind(2)
    s = sign((torch.bmm(a,w[j])*b).sum((1,2)))
    y = sign(.7*s+.2*r-(2*torch.rand(batch,generator=g)-1))
    return Batch(x, j, r, y)
