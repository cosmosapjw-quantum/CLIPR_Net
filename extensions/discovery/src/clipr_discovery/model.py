"""Opt-in torch model. Only a selected pair's feature values enter prediction."""
from math import isqrt
import numpy as np
import torch
from torch import nn
from .screen import screen


class SignedInteraction(nn.Module):
    """Shared product binding followed by an odd scalar response on CPU."""
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, left, right):
        return self.scale * left * right

    @torch.no_grad()
    def predict(self, left, right):
        out = self(torch.as_tensor(np.ascontiguousarray(left)),
                   torch.as_tensor(np.ascontiguousarray(right)))
        return np.where(out.numpy() >= 0, 1, -1).astype(np.int8)


def fit(left, right, outcomes, *, errors=0, method="bands", check=None):
    """Profile squared loss and train the selected response in one step.

    Return (screen result, model or None). The selected binary product has
    square one, so half mean squared error has unit Hessian.
    """
    result = screen(left, right, outcomes, errors=errors, method=method, check=check)
    c = result.candidate
    if c is None:
        return result, None
    blocks, _, h = np.shape(left)
    a, u = divmod(c.left, h)
    b, v = divmod(c.right, h)
    k = isqrt(blocks)*a+b
    x, z, y = (torch.tensor(np.ascontiguousarray(t, dtype=np.float32)) for t in
               (np.asarray(left)[k, :, u], np.asarray(right)[k, :, v], np.asarray(outcomes)[k]))
    model = SignedInteraction()
    loss = (model(x, z)-y).square().mean() * 0.5
    loss.backward()
    with torch.no_grad():
        model.scale.sub_(model.scale.grad)
        model.scale.grad = None
    return result, model.eval()
