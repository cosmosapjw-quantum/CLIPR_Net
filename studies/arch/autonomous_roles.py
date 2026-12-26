"""CPU pilot. Learn contextual response coordinates from a delayed one-bit log.

Run python -B -m studies.arch.autonomous_roles from the source checkout.
Equal reads, updates and parameter counts do not imply equal total compute.
The simulator keeps its axes, latent variables and response sign private.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits


class Direct(nn.Module):
    """Six scalar local nonlinearities, pooled without an entity order."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Linear(3, 6), nn.SiLU())
        self.out = nn.Linear(6, 2)

    def forward(self, x, c):
        centered = x - x.mean(1, keepdim=True)
        context = c[:, None, None].to(x).expand(-1, x.size(1), 1)
        return self.out(self.features(torch.cat([centered, context], -1)).mean(1))


class Roles(nn.Module):
    """Learn four projections, with no named roles or provided edge list."""

    def __init__(self):
        super().__init__()
        self.axes = nn.Parameter(torch.randn(2, 4, 2) * .4)
        self.register_buffer("ij", torch.triu_indices(4, 4))
        self.out = nn.Linear(10, 2)

    def forward(self, x, c):
        centered = x - x.mean(1, keepdim=True)
        z = centered @ self.axes[c].transpose(1, 2)
        cov = z.transpose(1, 2) @ z / (x.size(1) - 1)
        return self.out(cov[:, self.ij[0], self.ij[1]])

    def response_form(self):
        """2 x 2 quadratic form of the logit contrast in each context.

        Channel names are arbitrary. This form is unchanged by a relabeling
        of channels with compensating decoder weights.
        """
        v = self.out.weight[1] - self.out.weight[0]
        q = v.new_zeros(4, 4)
        q[self.ij[0], self.ij[1]] = v
        return self.axes.transpose(1, 2) @ ((q + q.T) / 2) @ self.axes


def _axes(seed, overlap):
    if not 0 <= overlap <= 1:
        raise ValueError("overlap must be in [0, 1]")
    rng = torch.Generator().manual_seed(seed)
    first = 2 * math.pi * torch.rand((), generator=rng)
    angle = first + torch.tensor([0., math.pi / 3])
    theta = torch.stack([angle, angle + math.acos(overlap)], 1)
    return torch.stack([theta.cos(), theta.sin()], 1), 2 * int(torch.randint(2, (), generator=rng)) - 1


def _scene(rng, n, axes):
    c = torch.randint(2, (n,), generator=rng)
    z = torch.randn(n, 4, 2, generator=rng)
    noise = .06 * torch.randn(z.shape, generator=rng)
    return c, z, noise, z @ axes[c].transpose(1, 2) + noise


def _read(rng, z, sign, action, null):
    # Draw just the selected arm's bit. Under the null a private fair sign
    # changes independently per scene, so both arms have conditional mean .5.
    u = z - z.mean(1, keepdim=True)
    score = (u[:, :, 0] * u[:, :, 1]).sum(1) / (z.size(1) - 1)
    if null:
        sign = 2 * torch.randint(2, score.shape, generator=rng) - 1
    p = torch.sigmoid(4 * sign * score * action)
    return (torch.rand(p.shape, generator=rng) < p).float()


def released(seed, overlap, rounds, batch, delay, null=False):
    """Issue a fresh uniform action per scene. Yield only mature batches.

    Each clock tick is a batch of distinct scenes. The last delay ticks
    drain the queue. No completion or sign information is in the public inputs.
    """
    if min(rounds, batch, delay) < 1:
        raise ValueError("rounds, batch and delay must be positive")
    axes, sign = _axes(seed, overlap)
    rng = torch.Generator().manual_seed(seed + 1_000_000)
    queue = deque()
    for t in range(rounds + delay):
        if queue and queue[0][0] + delay == t:
            yield (t, *queue.popleft())
        if t < rounds:
            c, z, _, x = _scene(rng, batch, axes)
            action = torch.randint(2, (batch,), generator=rng)
            queue.append((t, x, c, action, _read(rng, z, sign, action, null)))


def update(model, opt, x, c, action, bit):
    # The unselected logit receives no supervised target.
    opt.zero_grad(set_to_none=True)
    selected = model(x, c).gather(1, action[:, None]).squeeze(1)
    loss = binary_cross_entropy_with_logits(selected, bit)
    loss.backward()
    opt.step()


@torch.no_grad()
def evaluate(model, seed, overlap, n, null):
    """A fresh greedy read on each test scene. Diagnostics never train the model."""
    axes, sign = _axes(seed, overlap)
    rng = torch.Generator().manual_seed(seed + 2_000_000)
    c, z, noise, x = _scene(rng, n, axes)
    logits = model(x, c)
    action = logits.argmax(1)
    y = _read(rng, z, sign, action, null)
    out = dict(test_reads=n, hits=int(y.sum()), accuracy=float(y.mean()),
               arm1_rate=float(action.float().mean()))
    # Unlabelled interventions only. Keep latent contents under a change of view.
    # In the second intervention flip one latent component before mixing.
    # No counterfactual outcome is sampled.
    other = z @ axes[1 - c].transpose(1, 2) + noise
    flip = (z * z.new_tensor([1., -1.])) @ axes[c].transpose(1, 2) + noise
    out.update(view_consistency=float((model(other, 1 - c).argmax(1) == action).float().mean()),
               intervention_flip=float((model(flip, c).argmax(1) != action).float().mean()),
               permutation_max_abs=float((model(x.flip(1), c) - logits).abs().max()),
               noiseless_form_cosine=None)
    # A geometric diagnostic relative to the noiseless inverse, not the Bayes
    # rule of the noisy system. Coincident columns do not admit an inverse.
    if isinstance(model, Roles) and not null and overlap < 1:
        inv = torch.linalg.inv(axes.double())
        target = inv.transpose(1, 2) @ inv.new_tensor([[0., sign], [sign, 0.]]) @ inv
        out["noiseless_form_cosine"] = torch.cosine_similarity(
            model.response_form().double().flatten(1), target.flatten(1), dim=1).tolist()
    return out


def trial(name, seed, overlap, *, rounds=160, batch=64, delay=2, null=False, n_test=2048):
    if n_test < 1:
        raise ValueError("n_test must be positive")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed + 3_000_000)
        start = perf_counter()
        model = {"direct": Direct, "roles": Roles}[name]()
        opt = torch.optim.Adam(model.parameters(), lr=.025)
        for _, _, x, c, action, bit in released(seed, overlap, rounds, batch, delay, null):
            update(model, opt, x, c, action, bit)
        model.eval()
        split = perf_counter()
        result = evaluate(model, seed, overlap, n_test, null)
        end = perf_counter()
    return dict(model=name, seed=seed, overlap=overlap, null=null, delay_batches=delay,
                params=sum(p.numel() for p in model.parameters()), train_reads=rounds * batch,
                updates=rounds, train_ms=1000*(split-start), test_including_probes_ms=1000*(end-split),
                total_ms=1000*(end-start), **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[26012601, 26012602, 26012603])
    p.add_argument("--overlaps", type=float, nargs="+", default=[0., .7, 1.])
    p.add_argument("--rounds", type=int, default=160)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--delay", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(1)
    # Warm up both implementations, including PyTorch's lazy optimizer setup.
    for name in ("direct", "roles"):
        trial(name, 26012000, .2, rounds=2, n_test=32)
    records = []
    for j, seed in enumerate(a.seeds):
        for k, (rho, null) in enumerate([(v, False) for v in a.overlaps] + [(0., True)]):
            order = ("direct", "roles") if (j+k) % 2 == 0 else ("roles", "direct")
            for name in order:
                records.append(trial(name, seed, rho, rounds=a.rounds, batch=a.batch,
                                     delay=a.delay, null=null))
    print(json.dumps(dict(scope="CPU pilot; equal reads, updates and parameters, unmatched wall time",
                          torch_version=str(torch.__version__), records=records), allow_nan=False))


if __name__ == "__main__":
    main()
