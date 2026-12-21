"""Train an internally routed CLIPR model on a delayed single-action stream."""

import argparse
import json
import lzma
import os
import platform
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from clipr_net.decision import BASE, N, action, proposal
from clipr_net.model import CliprBoard, squash
from clipr_net.world import B, X, block, world

MODES = ("base", "full", "random", "margin", "proxy")
SEEDS = range(8401, 8409)
KINDS = ("mixed", "mux")
CAP = 1.05
TARGET = 1.00
LIMIT = 16


def choose(y, mode, sketch, gen):
    """Run before the paid branch. No gradient through the selector."""
    if mode == "random":
        return torch.randperm(len(y), generator=gen)[:LIMIT]
    with torch.no_grad():
        prob = torch.cat((y.new_full((len(y), 1), BASE), y.sigmoid()), 1)
        top = prob.topk(2, 1).values
        margin = top[:, 0] - top[:, 1]
        if mode == "margin":
            return torch.argsort(margin, stable=True)[:LIMIT]
        if mode != "proxy":
            raise ValueError(mode)
        d = prob.argmax(1, keepdim=True)
        score = sketch.max(1).values - sketch.gather(1, d).flatten()
        # Stable lexicographic order. Equal proxy gaps favor smaller margins.
        order = torch.argsort(margin, stable=True)
        return order[torch.argsort(-score[order], stable=True)[:LIMIT]]


class Routed(CliprBoard):
    """Reuse the existing parameters, split execution before static wiring."""

    def run(self, x, mode, sketch, gen):
        h = F.silu(self.stem(x))
        h = F.silu(self.res(h) + h)
        base = self.base(h)
        if mode == "base":
            return base, base, base.new_zeros(()), torch.empty(0, dtype=torch.long)
        if mode == "full":
            selected = torch.arange(len(x))
        else:
            selected = choose(base, mode, sketch, gen)
            x = x.index_select(0, selected)
            h = h.index_select(0, selected)

        # All subsequent feature, capsule and interaction shapes are now sparse.
        states = [h.flatten(2).transpose(1, 2)]
        states.append(F.silu(states[0]))
        gates = self.edge_logits.sigmoid()
        for j, op in enumerate(self.wire):
            prev = states[-1]
            states.append(
                F.silu(op(prev + gates[j] * (states[self.parents[j]] - prev)))
            )
        a0 = states[0] + states[-1]
        q, role, amp = self.cap(a0).split([self.dim, self.dim, 1], dim=-1)
        q = F.silu(q)
        u = self.vote(q)
        logits = self.role(role)
        act = amp.sigmoid()
        initial = squash((act * logits.softmax(-1)).transpose(1, 2) @ u)
        w = (logits + u @ initial.transpose(1, 2)).softmax(-1)
        z = squash((act * w).transpose(1, 2) @ q)
        q, k, v = self.att(z).chunk(3, -1)
        top, idx = (q @ k.transpose(1, 2) / self.dim**0.5).topk(2, -1)
        send = torch.gather(
            v, 1, idx.flatten(1).unsqueeze(-1).expand(-1, -1, self.dim)
        ).reshape(*idx.shape, self.dim)
        recv = z.unsqueeze(2).expand_as(send)
        msg = F.silu(self.msg(torch.cat((recv, send), -1)))
        rel = self.decode(w @ (z + (top.softmax(-1).unsqueeze(-1) * msg).sum(2)))
        pred = self.held_out(x)
        target = x.flatten(2).transpose(1, 2)
        signed = self.direction(target - pred)
        rel = rel + self.lc(a0).sigmoid() * (signed + rel * signed)
        update = self.correction(rel.flatten(1))
        out = base + update if mode == "full" else base.index_add(0, selected, update)
        return out, base, F.mse_loss(pred, target), selected


def table(arr):
    return action(arr.sigmoid().T.numpy()).astype(np.uint8)


def fit(grid, x, y, seed, mode, deadline, steps=0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 5000000)
    net = Routed(1, 2, 3, 4, "cnn" if mode == "base" else "full")
    opt = torch.optim.Adam(net.parameters(), lr=0.012, foreach=True)
    idx = torch.from_numpy(x)
    label = torch.from_numpy(y.astype("float32"))
    sketch = None
    if mode == "proxy":
        values, _ = proposal(x, y)
        sketch = torch.tensor(
            np.column_stack((np.full(N, BASE), values.T)), dtype=torch.float64
        )
    start = perf_counter()
    k = 0
    while (
        k < steps
        if steps
        else k == 0 or perf_counter() + (perf_counter() - start) / k < deadline
    ):
        z, d, hr, _ = net.run(grid, mode, sketch, gen)
        loss = F.binary_cross_entropy_with_logits(z.T.gather(1, idx), label)
        if mode != "base":
            loss = (
                loss
                + 0.25 * F.binary_cross_entropy_with_logits(d.T.gather(1, idx), label)
                + 0.10 * hr
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        k += 1
    with torch.no_grad():
        z, d, _, selected = net.run(grid, mode, sketch, gen)
        return table(z), table(d), selected.numpy().astype(np.uint8), k


def trial(seed, kind, mode, steps=0):
    t0 = perf_counter()
    grid = torch.from_numpy(X.reshape(N, 1, 2, 3))
    p, cuts = world(seed, kind)
    z = d = np.zeros(N, dtype=np.uint8)
    selected = np.array([], dtype=np.uint8)
    k = 0
    rows = []
    for b in range(B):
        x, y, hits = block(seed, b, z, p, cuts)
        rows.append(
            [
                hits,
                z.tobytes().hex(),
                d.tobytes().hex(),
                selected.tobytes().hex(),
                k,
                perf_counter() - t0,
            ]
        )
        if b < B - 1:
            z, d, selected, k = fit(
                grid,
                x,
                y,
                seed * 1000 + 10 * b + 2,
                mode,
                t0 + TARGET * (b + 1) / (B - 1),
                steps,
            )
    return dict(seed=seed, kind=kind, mode=mode, rows=rows, seconds=perf_counter() - t0)


def encode(v):
    """Store a pair of digit strings and the set of dispatched contexts."""
    for row in v["rows"]:
        for j in (1, 2):
            row[j] = "".join(str(a) for a in bytes.fromhex(row[j]))
        row[3] = sum(1 << i for i in bytes.fromhex(row[3]))
    return json.dumps(v, separators=(",", ":"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    meta = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        cpu=sorted(os.sched_getaffinity(0)),
        target=TARGET,
        cap=CAP,
    )
    for mode in MODES:
        trial(8400, "mixed", mode, steps=2)
    jobs = [(seed, kind, mode) for seed in SEEDS for kind in KINDS for mode in MODES]
    random.Random(841).shuffle(jobs)
    with lzma.open(args.output, "xt", preset=6) as out:
        out.write(json.dumps(meta) + "\n")
        for i, job in enumerate(jobs):
            v = trial(*job)
            out.write(encode(v) + "\n")
            print(
                i + 1,
                job,
                round(v["seconds"], 4),
                sum(r[4] for r in v["rows"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
