"""Quartz-style GPU pattern network and CPU feedback model on paired legal boards."""
from collections import deque
import json
import lzma
import os
from pathlib import Path
import random
import sys
from time import perf_counter as clock

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'qgain'))
from board import B, D, T, Env
from nets import Feedback
from clipr_net.model import CliprBoard

I = np.arange(B)
ENV = Env()
STYLES = ['mlp', 'cnn', 'full']
MODES = ['P', 'All', 'Lock']
SEEDS = [613, 614, 615]
REPS = 3
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.benchmark = False


class History:
    def __init__(self):
        self.H = np.zeros((B, 9, 4), np.float32)
        self.queue = deque()
        self.on = False
        self.events = []

    def context(self, r, p):
        own = ENV.x[r, :2].reshape(B, 2, 9).transpose(0, 2, 1)
        return np.concatenate((p[..., None], own, ENV.mask[r, :, None], self.H), 2)

    def advance(self, t):
        if self.queue and self.queue[0][0] == t:
            due, rec, a, y, lock = self.queue.popleft()
            prob = 1 / (1 + np.exp(-rec[I, a, 0]))
            err = y - prob
            one = np.eye(9, dtype=np.float32)[a]
            self.H *= .96
            self.H += np.stack((one * err[:, None], rec[:, :, 1] * err[:, None],
                                rec[:, :, 2] * err[:, None], one), -1)
            if lock is not None:
                moves, p0, p1 = lock
                # Only the chosen outcome and the predictions made before that move.
                h = 1 / (1 + np.exp(-rec[:, :, 0].astype(float)))
                w = ((a == p1).astype(int) - (a == p0)) * moves
                z = h[I, p1] - h[I, p0] + w * (y - h[I, a])
                scores = [float(z[::2].mean()), float(z[1::2].mean())]
                self.on = sum(scores) > 0
                self.events.append([due, *scores, int((p0 != p1).sum()), int((w != 0).sum())])


def optimize(model, inputs, a, y, seed, device):
    net = model.to(device)
    opt = torch.optim.Adam(net.parameters(), lr=.004)
    rng = torch.Generator().manual_seed(seed)
    idx = torch.from_numpy(a.reshape(-1, 1))
    targets = torch.from_numpy(y.reshape(-1))
    loss_log = []
    for j in torch.randperm(B * T, generator=rng).split(256):
        vals = net(inputs[j].to(device)).gather(1, idx[j].to(device)).flatten()
        loss = bce(vals, targets[j].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        loss_log.append(loss.item())
    assert len(loss_log) == 128 and np.isfinite(loss_log).all()
    return net.eval(), float(np.mean(loss_log))


def fit(seed, style, device='cuda'):
    if device == 'cuda':
        torch.cuda.synchronize()
    start = clock()
    d = ENV.deck(seed, 0)
    # A batch of independent uniform opening moves, fit only after all bits are released.
    y, _ = ENV.play(d['r'].ravel(), d['u'].ravel(), d['tape'].reshape(-1, 8), d['mode'].ravel())
    data = torch.from_numpy(ENV.x[d['r'].ravel()])
    torch.manual_seed(seed)
    net = CliprBoard(17, 3, 3, 9, style)
    net, p_loss = optimize(net, data, d['u'], y, seed + 500, device)
    if device == 'cuda':
        torch.cuda.synchronize()
    stamp = clock()
    d = ENV.deck(seed, 1)
    m = History()
    xs, ys = [], []
    with torch.no_grad():
        h = torch.from_numpy(ENV.x[d['r'].ravel()])
        p = torch.cat([net(z.to(device)).cpu() for z in h.split(256)]).numpy().reshape(T,B,9)
    for t in range(T + D):
        m.advance(t)
        if t >= T:
            continue
        r, a = d['r'][t], d['u'][t]
        rec = m.context(r, p[t])
        y, _ = ENV.play(r, a, d['tape'][t], d['mode'][t])
        xs.append(rec)
        ys.append(y)
        m.queue.append((t + D, rec, a, y, None))
    assert not m.queue
    torch.manual_seed(seed + 1000)
    f, f_loss = optimize(Feedback(1), torch.from_numpy(np.concatenate(xs)), d['u'],
                         np.concatenate(ys), seed + 1500, 'cpu')
    return net, f, dict(P=stamp-start, F=clock()-stamp, p_loss=p_loss, f_loss=f_loss,
                        nP=sum(p.numel() for p in net.parameters()),
                        nF=sum(p.numel() for p in f.parameters()))


@torch.inference_mode()
def evaluate(pnet, fnet, mode, test, device='cuda'):
    start = clock()
    d = ENV.deck(test, 2)
    m = History()
    calls = wins = flips = 0
    control = forward = pattern = 0.
    blocks = []
    for t in range(T + D):
        at = clock()
        m.advance(t)
        control += clock() - at
        if t >= T:
            continue
        at = clock()
        r = d['r'][t]
        p = pnet(torch.from_numpy(ENV.x[r]).to(device)).cpu().numpy()
        pattern += clock() - at
        at = clock()
        base = np.where(ENV.mask[r], p, -np.inf).argmax(1)
        pulse = (t % 8 == 0)
        use = mode == 'All' or (mode == 'Lock' and m.on)
        lock = None
        a = base
        if mode != 'P':
            rec = m.context(r, p)
            if use or (mode == 'Lock' and pulse):
                s = clock()
                q = fnet(torch.from_numpy(rec)).numpy()
                forward += clock() - s
                calls += 1
                candidate = np.where(ENV.mask[r], q, -np.inf).argmax(1)
                if pulse and mode == 'Lock':
                    lock = (ENV.n[r], base, candidate)
                if use:
                    a = candidate
        # Logging move is accessed only after the two proposals are fixed.
        if pulse:
            a = d['u'][t]
        else:
            flips += int((a != base).sum())
        control += clock() - at
        y, _ = ENV.play(r, a, d['tape'][t], d['mode'][t])
        if mode != 'P':
            m.queue.append((t + D, rec, a, y, lock))
        wins += int(y.sum())
        if t % 8 == 7:
            blocks.append([clock() - start, wins, calls, flips])
    assert not m.queue and len(blocks) == T // 8
    blocks[-1][0] = clock() - start
    return dict(blocks=blocks, control=control, forward=forward, pattern=pattern, pulses=m.events)


def main():
    assert torch.cuda.is_available()
    z = []
    # Common startup and one warm-up per style are outside the per-trial clock.
    for style in STYLES:
        n, f, _ = fit(612, style)
        evaluate(n, f, 'Lock', 72001)
    jobs = [(s, k) for s in SEEDS for k in STYLES]
    random.Random(171).shuffle(jobs)
    for s, k in jobs:
        n, f, train = fit(s, k)
        group = [(m, i) for m in MODES for i in range(REPS)]
        random.Random(2000+s).shuffle(group)
        for mode, i in group:
            test = 72000 + 10*s + i
            r = evaluate(n, f, mode, test)
            z.append(dict(seed=s, style=k, mode=mode, test=test, train=train, **r))
        print('done', s, k, train, flush=True)
        with lzma.open(ROOT/'lock.json.xz', 'wt') as fp:
            json.dump(dict(torch=str(torch.__version__), cuda=torch.version.cuda, runs=z), fp)


if __name__ == '__main__':
    main()
