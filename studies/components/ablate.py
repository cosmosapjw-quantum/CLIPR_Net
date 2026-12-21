"""Single-read direct-policy ablations, retaining all decisions for replay."""

import argparse
import json
import lzma
import platform
import random
from hashlib import sha256
from time import perf_counter

import numpy as np
import torch
from clipr_net.decision import action
from clipr_net.locked import fit
from clipr_net.world import B, X, block, world

STYLES = ("mlp", "plain", "cnn", "full", "chain", "flat", "unbound", "nohr")
KINDS = ("mixed", "mux")
SEEDS = tuple(range(7101, 7109))
STEPS = 6


def observe(seed, b, table, env, digest):
    x, y, hits = block(seed, b, table, *env)
    digest.update(x.astype("uint8").tobytes())
    digest.update(y.astype("uint8").tobytes())
    return x, y, hits


def trial(seed, kind, style):
    t0 = perf_counter()
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    env = world(seed, kind)
    table = np.zeros(64, dtype=int)
    digest = sha256()
    decisions = bytearray()
    totals = []
    for b in range(B):
        decisions.extend(table.astype("uint8").tobytes())
        x, y, hits = observe(seed, b, table, env, digest)
        totals.append(hits)
        if b + 1 < B:
            scores, _, updates = fit(
                x, y, grid, style, seed * 1000 + 10 * b + 2, STEPS, 0.0
            )
            assert updates == STEPS and np.isfinite(scores).all()
            table = action(scores)
    return {
        "seed": seed,
        "kind": kind,
        "style": style,
        "elapsed": perf_counter() - t0,
        "probes": digest.hexdigest(),
        "hits": totals,
        "tables": decisions.hex(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    args = ap.parse_args()
    torch.set_num_threads(1)
    for style in STYLES:
        fit(
            np.zeros((4, 128), dtype=int),
            np.zeros((4, 128)),
            torch.from_numpy(X.reshape(64, 1, 2, 3)),
            style,
            42,
            1,
            0.0,
        )
    order = [(s, k, t) for s in SEEDS for k in KINDS for t in STYLES]
    random.Random(7401).shuffle(order)
    with lzma.open(args.output, "xt") as f:
        f.write(
            json.dumps(
                {
                    "torch": str(torch.__version__),
                    "numpy": np.__version__,
                    "python": platform.python_version(),
                    "steps": STEPS,
                    "blocks": B,
                }
            )
            + "\n"
        )
        for i, cell in enumerate(order):
            row = trial(*cell)
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            if i % 16 == 15:
                print(i + 1, cell, row["elapsed"], flush=True)


if __name__ == "__main__":
    main()
