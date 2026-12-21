"""Paid role cache. Probe the feedback net before seeing one uniform move.

Each evaluation creates a private cache. The public board index never changes
meaning during an evaluation. The action is transported, not the hidden state.
"""

import argparse
import json
import lzma
from pathlib import Path
import random
import sys
from time import perf_counter as clock

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "qlock"))
from run_lock import ENV, B, T, D, History, fit, evaluate, torch

SEEDS = [901, 902, 903, 904]
STYLES = ["cnn", "full"]
MODES = ["P", "All", "Lock", "Screen", "Reuse", "Forever"]
REPS = 2
EDGE = np.array([8, 24, 64, T])
IX = np.arange(B)


def margin(p, mask):
    top = np.partition(np.where(mask, p, -np.inf), -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]


def lifetime(n, errors):
    """Operational policy. Unseen bins and those above 10% mismatch stop the prefix."""
    size = np.logical_and(n > 0, 10 * errors <= n).cumprod().sum()
    return int(EDGE[size - 1]) if size else 0


class Cache:
    def __init__(self):
        k = len(ENV.x)
        self.source = np.full(k, -T - 1)
        self.lane = np.full(k, -1)
        self.action = np.zeros(k, int)
        self.n = np.zeros(len(EDGE), int)
        self.errors = np.zeros_like(self.n)
        self.gaps = []
        self.cut = -1.0
        self.ttl = 0
        self.audit = []
        self.pending = None

    def issue(self, t, r, gap, base, fresh, on):
        """Forecast using the previous cache. No logging move or outcome is visible."""
        assert self.pending is None
        old = self.action[r]
        age = t - self.source[r]
        valid = on & (age <= self.ttl) & (gap <= self.cut)
        self.pending = (t + D, old, age, valid, gap, base, fresh)
        _, idx = np.unique(r, return_index=True)
        self.action[r[idx]] = fresh[idx]
        self.lane[r[idx]] = idx
        self.source[r[idx]] = t

    def release(self, t, mature):
        if self.pending is None or t != self.pending[0]:
            return
        due, old, age, valid, gap, base, fresh = self.pending
        rec, a, y = mature
        # The pulse is the same uniform trial as in the original Lock policy.
        # Score transplant minus fresh at selected validation opportunities.
        q = 1 / (1 + np.exp(-rec[:, :, 0].astype(float)))
        nlegal = rec[:, :, 3].sum(1)
        w = ((a == old).astype(int) - (a == fresh)) * nlegal
        z = q[IX, old] - q[IX, fresh] + w * (y - q[IX, a])
        delta = float(z[valid].sum())
        bucket = np.searchsorted(EDGE, age)
        counts = np.bincount(bucket, minlength=5)[:4]
        bad = np.bincount(bucket[old != fresh], minlength=5)[:4]
        self.n += counts
        self.errors += bad
        self.ttl = lifetime(self.n, self.errors)
        self.gaps.extend(gap[base != fresh].tolist())
        if self.gaps:
            a0 = np.asarray(self.gaps)
            rank = (9 * len(a0) - 1) // 10
            self.cut = float(np.partition(a0, rank)[rank])
        self.audit.append(
            [
                due,
                self.cut,
                self.ttl,
                *counts.tolist(),
                *bad.tolist(),
                int(valid.sum()),
                int(((old != fresh) & valid).sum()),
                delta,
            ]
        )
        self.pending = None

    def route(self, mode, t, r, gap):
        keep = gap <= self.cut
        if mode == "Screen":
            return keep, np.zeros(len(r), bool)
        ttl = self.ttl if mode == "Reuse" else T
        reuse = keep & (t - self.source[r] <= ttl)
        return keep & ~reuse, reuse


@torch.inference_mode()
def gated(net, fnet, mode, test, device="cuda"):
    start = clock()
    deck = ENV.deck(test, 2)
    mem = History()
    cache = Cache()
    calls = wins = flips = paid = hits = eligible = 0
    control = forward = pattern = 0.0
    blocks = []
    for t in range(T + D):
        mark = clock()
        if mem.queue and mem.queue[0][0] == t:
            cache.release(t, mem.queue[0][1:4])
        mem.advance(t)
        control += clock() - mark
        if t >= T:
            continue
        mark = clock()
        r = deck["r"][t]
        p = net(torch.from_numpy(ENV.x[r]).to(device)).cpu().numpy()
        pattern += clock() - mark
        mark = clock()
        mask = ENV.mask[r]
        base = np.where(mask, p, -np.inf).argmax(1)
        rec = mem.context(r, p)
        act = base.copy()
        pulse = t % 8 == 0
        lock = None
        if pulse:
            gap = margin(p, mask)
            markf = clock()
            q = fnet(torch.from_numpy(rec)).numpy()
            forward += clock() - markf
            calls += 1
            paid += B
            fresh = np.where(mask, q, -np.inf).argmax(1)
            cache.issue(t, r, gap, base, fresh, mem.on)
            lock = (ENV.n[r], base, fresh)
            act = deck["u"][t]
        elif mem.on:
            live, cached = cache.route(mode, t, r, margin(p, mask))
            eligible += int(live.sum() + cached.sum())
            hits += int(cached.sum())
            act[cached] = cache.action[r[cached]]
            if live.any():
                markf = clock()
                q = fnet(torch.from_numpy(rec[live])).numpy()
                forward += clock() - markf
                calls += 1
                paid += int(live.sum())
                act[live] = np.where(mask[live], q, -np.inf).argmax(1)
            flips += int((act != base).sum())
        control += clock() - mark
        y, _ = ENV.play(r, act, deck["tape"][t], deck["mode"][t])
        mem.queue.append((t + D, rec, act, y, lock))
        wins += int(y.sum())
        if t % 8 == 7:
            blocks.append([clock() - start, wins, calls, flips, paid, hits, eligible])
    assert not mem.queue and cache.pending is None and len(cache.audit) == 32
    blocks[-1][0] = clock() - start
    return dict(
        blocks=blocks,
        control=control,
        forward=forward,
        pattern=pattern,
        pulses=mem.events,
        cache=cache.audit,
    )


def trial(seed, style, device):
    net, fnet, train = fit(seed, style, device)
    modes = [(m, i) for m in MODES for i in range(REPS)]
    random.Random(seed + 90).shuffle(modes)
    for m, i in modes:
        test = 93000 + seed * 10 + i
        fn = evaluate if m in MODES[:3] else gated
        event = fn(net, fnet, m, test, device)
        yield dict(seed=seed, style=style, mode=m, test=test, train=train, **event)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    assert torch.cuda.is_available()
    rows = []
    for style in STYLES:
        n, f, _ = fit(900, style)
        gated(n, f, "Reuse", 92000)
    jobs = [(s, k) for s in SEEDS for k in STYLES]
    random.Random(61).shuffle(jobs)
    for seed, style in jobs:
        rows.extend(trial(seed, style, "cuda"))
        print("completed", seed, style, len(rows), flush=True)
    with lzma.open(opts.output, "xt", preset=3) as f:
        json.dump(
            dict(
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),
                runs=rows,
            ),
            f,
        )


if __name__ == "__main__":
    main()
