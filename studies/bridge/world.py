"""Simulator and delayed public channel. No target is ever a probe."""
from dataclasses import dataclass

import torch
from clipr_discovery.bridge import menus

SIZE = (8, 12, 16)
LONG = (10, 14, 20)


def release(answer, truth):
    """Binary correctness only, with no decisions depending on in-flight bits.

    Place each bit in the slot two ticks after commitment and drain all.
    Each row of the last dimension is a stream within one context.
    """
    if answer.shape != truth.shape or not (answer.abs() == 1).all():
        raise ValueError("a single sign is required")
    queue = torch.zeros((*answer.shape[:-1], answer.size(-1)+2), dtype=torch.bool)
    queue[..., 2:] = answer == truth
    return torch.where(queue[..., 2:], answer, -answer)


@dataclass
class Record:
    b: torch.Tensor
    old: torch.Tensor
    reserve: torch.Tensor
    targets: torch.Tensor
    _truth: torch.Tensor
    _noise: torch.Tensor

    def observe(self, k):
        """Two reserved positions. Gather only those committed before release."""
        use = torch.arange(2)[None] < k[:, None]
        batch, slot = torch.where(use)
        j = self.reserve[batch, 1+slot]
        truth = self._truth[batch, j] * self._noise[batch, 1+slot]
        evidence = self.old.clone()
        evidence[batch, j] = release(torch.ones_like(truth), truth)
        return evidence

    def score(self, scores):
        logits = scores.gather(1, self.targets)
        choice = torch.where(logits.detach() >= 0, 1., -1.)
        truth = release(choice, self._truth.gather(1, self.targets))
        return logits, truth, (choice == truth).sum(1)


def draw(n, size, g, p=.25):
    records = []
    for length in size:
        def rand(*shape):
            return torch.rand(shape, generator=g)
        j = torch.arange(length)[None]
        start = torch.randint(length, (n, 1), generator=g)
        span = torch.randint(1, length, (n, 1), generator=g)
        arc = ((j-start) % length < span) & (rand(n, 1) < .5)
        y = torch.where(rand(n, 1) < .5, -1., 1.) * (1-2*(j%2)) * (1-2*arc.long())
        b = .5*(y+y.roll(1, 1))
        order = torch.stack([torch.randperm(length, generator=g) for _ in range(n)])
        errors = torch.where(rand(n, 3) < p, -1., 1.)
        batch = torch.where(rand(n) < .5)[0]
        old = torch.zeros_like(b)
        ind = order[batch, 0]
        values = y[batch, ind]*errors[batch, 0]
        old[batch, ind] = release(torch.ones_like(values), values)
        records.append(Record(b, old, order[:, :4], order[:, 4:], y, errors))
    return records


def states(records):
    return torch.stack([2*r.b.ne(0).any(1).long()+r.old.ne(0).any(1)
                        for r in records], 1)


def random_actions(n, g):
    options = torch.tensor(menus())
    return options[torch.randint(len(options), (n,), generator=g)]


def execute(records, actions, reader):
    if (actions.dtype != torch.long or actions.shape != (len(records[0].b), 3)
            or (actions < 0).any() or (actions.sum(1) > 2).any()):
        raise ValueError("out of budget")
    # Freeze all actions. Evaluate target logits for the batch before any score.
    observed = [r.observe(actions[:, i]) for i, r in enumerate(records)]
    scores = [reader(r.b, z) for r, z in zip(records, observed)]
    rows = [r.score(s) for r, s in zip(records, scores)]
    return torch.cat([a*t for a, t, _ in rows], 1), torch.stack([v for _, _, v in rows], 1)
