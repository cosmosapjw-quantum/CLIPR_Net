"""Small grid predictors. The controller and all delayed outcome tests live outside this file."""

import math
import random

import torch
from torch import nn
from torch.nn import functional as F


class _Squash(torch.autograd.Function):
    """Exact squash with unit-scaled backward to avoid float32 overflow and 0*inf NaNs."""

    @staticmethod
    def forward(ctx, x):
        n2 = x.square().sum(-1, keepdim=True)
        a = n2 / (1 + n2)
        b = torch.rsqrt(n2 + 1e-8)
        ctx.save_for_backward(x)
        return x * a * b

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        n2 = x.square().sum(-1, keepdim=True)
        a = n2 / (1 + n2)
        b = torch.rsqrt(n2 + 1e-8)
        u = x * b
        s = a * b
        inv = 1 / (1 + n2)
        k = 2 * inv * (inv / b) - s
        return grad_out * s + ((grad_out * k) * u).sum(-1, keepdim=True) * u


def squash(x):
    return _Squash.apply(x)


class CliprBoard(nn.Module):
    """A shared CNN with a conditional relation correction. Input is B,C,H,W.

    style='plain' removes the residual branch. 'chain' is the wiring control,
    'flat' replaces learned self-attention by uniform edges,
    'unbound' suppresses content-role products, 'nohr' removes signed correction.
    """

    def __init__(
        self, in_channels, height, width, outputs, style, width_hidden=12, seed=17
    ):
        super().__init__()
        self.style = style
        n = height * width
        self.size = (in_channels, height, width)
        self.n = n
        self.dim = d = width_hidden
        if n < 2 or d < 2:
            raise ValueError("at least two sites and two channels are required")
        if style == "mlp":
            self.mlp = nn.Sequential(
                nn.Flatten(),
                nn.Linear(n * in_channels, 64),
                nn.SiLU(),
                nn.Linear(64, 64),
                nn.SiLU(),
                nn.Linear(64, outputs),
            )
            return
        if style not in ("cnn", "plain", "full", "chain", "flat", "unbound", "nohr"):
            raise ValueError(style)
        kernel = (1, 3) if height == 1 else (3, 3)
        pad = (kernel[0] // 2, 1)
        self.stem = nn.Conv2d(in_channels, d, kernel, padding=pad)
        self.res = nn.Sequential(
            nn.Conv2d(d, d, kernel, padding=pad), nn.SiLU(), nn.Conv2d(d, d, 1)
        )
        self.base = nn.Sequential(
            nn.Flatten(), nn.Linear(n * d, 32), nn.SiLU(), nn.Linear(32, outputs)
        )
        if style in ("cnn", "plain"):
            return
        # A static, input-independent DAG. Each new node has a mandatory predecessor
        # and one earlier sampled parent. Learned edge strengths are global.
        rng = random.Random(seed)
        self.parents = (0, rng.randrange(2), rng.randrange(3))
        self.wire = nn.ModuleList(nn.Linear(d, d) for _ in self.parents)
        self.edge_logits = nn.Parameter(torch.zeros(len(self.parents)))
        self.cap = nn.Linear(d, 2 * d + 1)
        self.role = nn.Linear(d, 4)
        self.vote = nn.Linear(d, d)
        self.att = nn.Linear(d, 3 * d)
        self.msg = nn.Linear(2 * d, d)
        self.decode = nn.Linear(d, d)
        # HR sees raw sites other than its target. It never consumes the CNN halo.
        if style != "nohr":
            self.hr = nn.Linear(in_channels, in_channels)
            self.direction = nn.Linear(in_channels, d, bias=False)
            self.lc = nn.Linear(d, d)
        self.correction = nn.Linear(d * n, outputs)

    def held_out(self, x):
        a = x.flatten(2).transpose(1, 2)
        return self.hr((a.sum(1, keepdim=True) - a) / (self.n - 1))

    def forward(self, x, *, details=False):
        if tuple(x.shape[1:]) != self.size:
            raise ValueError("expected BCHW with the configured shape")
        if self.style == "mlp":
            y = self.mlp(x)
            return (y, {"base": y}) if details else y
        h = F.silu(self.stem(x))
        h = F.silu(self.res(h) + (0 if self.style == "plain" else h))
        y = self.base(h)
        if self.style in ("cnn", "plain"):
            return (y, {"base": y}) if details else y
        states = [h.flatten(2).transpose(1, 2)]
        states.append(F.silu(states[0]))
        gates = self.edge_logits.sigmoid()
        for j, op in enumerate(self.wire):
            prev = states[-1]
            if self.style != "chain":
                prev = prev + gates[j] * (states[self.parents[j]] - prev)
            states.append(F.silu(op(prev)))
        a0 = states[0] + states[-1]
        content, role, amp = self.cap(a0).split([self.dim, self.dim, 1], dim=-1)
        q = F.silu(content)
        u = self.vote(q)
        logits = self.role(role)
        weight = logits.softmax(-1)
        # First round of capsule votes; then agreement-dependent role reassignment.
        activation = amp.sigmoid()
        initial = squash((activation * weight).transpose(1, 2) @ u)
        w = (logits + u @ initial.transpose(1, 2)).softmax(-1)
        field = (activation * w).transpose(1, 2) @ q
        if self.style == "unbound":
            field = (activation * q).sum(1, keepdim=True).expand(-1, 4, -1) / 4
        z = squash(field)
        query, key, value = self.att(z).chunk(3, dim=-1)
        score = query @ key.transpose(1, 2) / math.sqrt(self.dim)
        if self.style == "flat":
            idx = (
                torch.arange(4, device=x.device).view(1, 1, 4).expand(x.shape[0], 4, 4)
            )
            probs = torch.full_like(score, 0.25)
        else:
            top, idx = score.topk(2, dim=-1)
            probs = top.softmax(-1)

        # Only selected pairs enter the nonlinear message network.
        def gather(t):
            return torch.gather(
                t, 1, idx.flatten(1).unsqueeze(-1).expand(-1, -1, self.dim)
            ).reshape(*idx.shape, self.dim)

        receiver = z.unsqueeze(2).expand(-1, -1, idx.shape[-1], -1)
        messages = F.silu(self.msg(torch.cat((receiver, gather(value)), dim=-1)))
        z = z + (probs.unsqueeze(-1) * messages).sum(2)
        rel = self.decode(w @ z)
        aux = {"base": y, "role": w, "field": field, "index": idx, "weight": probs}
        if self.style != "nohr":
            target = x.flatten(2).transpose(1, 2)
            prediction = self.held_out(x)
            signed = self.direction(target - prediction)
            adj = self.lc(a0).sigmoid()
            rel = rel + adj * (signed + rel * signed)
            aux.update(prediction=prediction, crs=signed, gate=adj)
        change = self.correction(rel.flatten(1))
        out = y + change
        return (out, aux) if details else out
