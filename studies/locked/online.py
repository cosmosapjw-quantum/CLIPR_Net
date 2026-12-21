"""Exploratory causal alternative: one fit, validation on every new block."""

import argparse, json, lzma, random
from time import perf_counter as clock
import torch
import numpy as np
from clipr_net.world import B, X, block, world
from clipr_net.locked import STYLES, advantage, boundary, pair


def trial(s, kind, style):
    start = clock()
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    p, cuts = world(s, kind)
    d = r = np.zeros(64, dtype=int)
    total = mass = 0.0
    rows = []
    for b in range(B):
        low = total - boundary(mass)
        take = low > 0
        x, y, h = block(s, b, r if take else d, p, cuts)
        g, m = advantage(d, r, x, y)
        total += g
        mass += m
        row = [
            int(take),
            low,
            g,
            m,
            h,
            np.stack([d, r]).astype("uint8").tobytes().hex(),
            0,
        ]
        rows.append(row)
        if b < B - 1:
            d, r, _, row[-1] = pair(
                x,
                y,
                grid,
                style,
                s * 1000 + 10 * b + 2,
                0,
                start + 1.5 * (b + 1) / (B - 1),
            )
    return dict(seed=s, kind=kind, style=style, seconds=clock() - start, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for st in STYLES:
        trial(6100, "mixed", st)
    jobs = [
        (s, k, a) for s in range(7101, 7109) for k in ("mixed", "mux") for a in STYLES
    ]
    random.Random(516).shuffle(jobs)
    with lzma.open(args.output, "xt") as f:
        for j, job in enumerate(jobs):
            v = trial(*job)
            f.write(json.dumps(v) + "\n")
            print(j + 1, job, v["seconds"], flush=True)
