"""Matched single-read experiment. Fitting and monitoring are on the measured clock."""

import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .decision import ARMS, N, action, advantage, proposal, radius, recover
from .world import B, T, X, block, world

XT = torch.from_numpy(X)
K = ARMS
now = time.perf_counter_ns
MODES = ("Direct", "Split", "Always", "Structure", "Value", "Bound", "Cheap", "Sketch")


def network():
    return nn.Sequential(
        nn.Linear(6, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 4)
    )


def build_detector():
    l = np.arange(64)
    v = np.arange(1, 64)[:, None]
    i = np.broadcast_to(l, (63, 64))[l < (v ^ l)].reshape(63, 32)
    tab = np.zeros((33, 33))
    for m in range(33):
        for a in range(m + 1):
            tab[m, a] = (
                math.lgamma(a + 0.5)
                + math.lgamma(m - a + 0.5)
                - math.lgamma(m + 1)
                - math.log(math.pi)
                + m * math.log(2)
            )
    return i, i ^ v, tab


def monitor(det, ids, y):
    # First observation per occupied cell from the training half only.
    mark = np.zeros((K, 65), dtype=np.int16)
    pos = np.full((K, N), 64, dtype=np.int64)
    np.minimum.at(pos, (np.arange(K)[:, None], ids[:, :64]), np.arange(64)[None, :])
    mark[:, :64] = 2 * y[:, :64] - 1
    s = mark[np.arange(K)[:, None], pos]
    i, j, L = det
    xy = s[:, i] * s[:, j]
    m = np.count_nonzero(xy, axis=2)
    a = (xy > 0).sum(2)
    return float(np.logaddexp.reduce(L[m, a].sum(0)) - math.log(63))


def fit(seed, x, y, deadline, steps):
    torch.manual_seed(seed)
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.012)
    m = x.shape[1]
    I = torch.from_numpy(x[:, :m])
    Y = torch.from_numpy(y[:, :m]).float()
    count = 0
    while count < steps if steps else now() < deadline:
        z = net(XT).T.gather(1, I)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        count += 1
    with torch.inference_mode():
        pred = net(XT).T.sigmoid().numpy().astype(float)
    return pred, count


def select(mode, seed, x, y, deadline, detector=None, steps=0):
    """Only the matured stratified log and no latent state enters this decision."""
    if mode not in MODES:
        raise ValueError(mode)
    m = 128 if mode == "Direct" else 96
    data, target = x[:, :m], y[:, :m]
    if mode == "Sketch":
        return action(proposal(data, target)[0]), (0, 0, 0, 0.0, 0.0, 0, 0)
    f, k = fit(seed, data, target, deadline, steps)
    direct = action(f)
    if mode in ("Direct", "Split"):
        return direct, (k, 0, 0, 0.0, 0.0, 0, 0)
    start = now()
    score, mass = 0.0, 0.0
    if mode == "Structure":
        score = monitor(detector, data, target)
        if score <= 0:
            return direct, (k, 0, 0, score, 0.0, now() - start, 0)
    sketch, mask = proposal(data, target)
    use = True
    if mode in ("Value", "Bound", "Cheap"):
        proxy = action(sketch)
        score, mass = advantage(direct, proxy, x[:, m:], y[:, m:])
        use = score > (radius(mass, 32) if mode == "Bound" else 0)
    stamp = now()
    full = use and mode != "Cheap"
    if full:
        out = action(recover(f, mask))
    elif use:
        out = proxy
    else:
        out = direct
    return out, (
        k,
        int(use),
        int(full),
        score,
        mass,
        stamp - start,
        now() - stamp if full else 0,
    )


def run(seed, kind, mode, ms, steps=0, guard=5.0):
    start = now()
    detector = build_detector() if mode == "Structure" else None
    table = np.zeros(N, dtype=int)
    p, cuts = world(seed, kind)
    log = []
    for b in range(B):
        x, y, hits = block(seed, b, table, p, cuts)
        if b == B - 1:
            log.append([hits, 0, 0, 0, 0.0, 0.0, 0, 0])
            break
        deadline = start + int(
            1e6 * (ms * (b + 1) / (B - 1) - (guard if b == B - 2 else 0.0))
        )
        table, s = select(mode, seed * 100 + b, x, y, deadline, detector, steps)
        log.append([hits, *s])
    elapsed = (now() - start) / 1e6
    outcome = sum(r[0] for r in log)
    row = dict(
        seed=seed,
        kind=kind,
        mode=mode,
        ms=ms,
        steps=steps,
        elapsed=elapsed,
        correct=outcome,
        net=outcome / (T * B) - 0.0025,
        updates=sum(r[1] for r in log),
        used=sum(r[2] for r in log),
        recovered=sum(r[3] for r in log),
        gate_ms=sum(r[6] for r in log) / 1e6,
        recovery_ms=sum(r[7] for r in log) / 1e6,
    )
    return row, log


def suite(out, fixed=False):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    for mode in MODES:
        run(7, "mixed", mode, 0, 3)
    jobs = [
        (s, kind, mode, ms, 0)
        for s in range(1700, 1712)
        for mode in MODES
        for kind, ms in [
            ("mixed", 280),
            ("mux", 280),
            ("reverse", 280),
            ("mixed", 160),
            ("mixed", 560),
        ]
    ]
    if fixed:
        jobs = [(s, "mixed", mode, 0, 48) for s in range(1740, 1752) for mode in MODES]
    random.Random(20261221).shuffle(jobs)
    stem = "fixed" if fixed else "clock"
    with (
        (out / (stem + ".csv")).open("w", newline="") as fr,
        (out / (stem + "_trace.csv")).open("w", newline="") as ft,
    ):
        wt = csv.writer(ft)
        wt.writerow(
            [
                "job",
                "block",
                "correct",
                "updates",
                "used",
                "full",
                "score",
                "mass",
                "gate_ns",
                "full_ns",
            ]
        )
        for j, args in enumerate(jobs):
            row, log = run(*args)
            if not j:
                wr = csv.DictWriter(fr, fieldnames=list(row))
                wr.writeheader()
            wr.writerow(row)
            for i, r in enumerate(log):
                wt.writerow([j, i, *r])
            if j % 40 == 0:
                fr.flush()
                ft.flush()
                print(stem, j, len(jobs), flush=True)
    env = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        numpy=np.__version__,
        threads=torch.get_num_threads(),
        guard_ms=5,
        seed_order=20261221,
    )
    (out / "runtime.json").write_text(json.dumps(env, indent=2) + "\n")


if __name__ == "__main__":
    suite(sys.argv[1], "--fixed" in sys.argv[2:])
