"""Four response predictions from matched objects. No query or label in the field."""
import torch
from torch import nn


def outer(x, y):
    return torch.bmm(x.transpose(1, 2), y).flatten(1) / (x.shape[1] ** .5)


class ResponseField(nn.Module):
    """Encode a batch of unordered bags [batch, pairs, 2, 8]. CPU or CUDA."""

    def __init__(self, kind="generic"):
        super().__init__()
        self.kind = kind
        if kind in ("generic", "narrow"):
            width = 8 if kind == "generic" else 3
            self.encoder = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, width))
        elif kind == "projected":
            self.left = nn.Linear(8, 3, bias=False)
            self.right = nn.Linear(8, 3, bias=False)
            width = 9
        elif kind == "dense":
            width = 64
        else:
            raise ValueError("unknown reader")
        self.lift = nn.Linear(width, 4, bias=False)

    def encode(self, pairs):
        if pairs.ndim != 4 or pairs.shape[2:] != (2, 8) or not pairs.shape[1]:
            raise ValueError("expected [batch, nonempty items, 2, 8]")
        if self.kind in ("generic", "narrow"):
            return self.encoder(pairs.flatten(2)).sum(1) / pairs.shape[1] ** .5
        x, y = pairs.unbind(2)
        if self.kind == "projected":
            x, y = self.left(x), self.right(y)
        return outer(x, y)

    def forward(self, pairs):
        return self.lift(self.encode(pairs))

    def matrix(self):
        """Equivalent direct decoder for the linear-in-products families."""
        if self.kind == "dense":
            return self.lift.weight.view(4, 8, 8)
        if self.kind == "projected":
            return self.left.weight.T @ self.lift.weight.view(4, 3, 3) @ self.right.weight
        raise ValueError("no global matrix for a nonlinear feature encoder")
