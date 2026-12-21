"""Retrospective replay. No result here is fed back into training or selection."""

import argparse, json, lzma
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.stats import t

import train
from clipr_net.world import B, T, X, block, n, schedule, world
from train import CAP, KINDS, LIMIT, MODES, SEEDS, TARGET, choose, proposal


def interval(values):
    a = np.array(values)
    width = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return [round(float(v), 5) for v in (a.mean(), a.mean() - width, a.mean() + width)]


class Frozen(train.Routed):
    """Record the cheap head at deployment without changing its fit."""

    cheap = None

    def run(self, *args):
        output = super().run(*args)
        if not torch.is_grad_enabled():
            Frozen.cheap = output[1]
        return output


def check(v, deep):
    seed, kind, mode = [v[k] for k in ("seed", "kind", "mode")]
    rows = v["rows"]
    assert len(rows) == B
    p, cuts = world(seed, kind)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    paid = 0 if mode == "base" else 64 if mode == "full" else LIMIT
    net = truncated = updates = reads = 0
    last = positive = real = proxy = margin = 0.0
    x = y = None
    for b, (h, zh, dh, sh, k, elapsed) in enumerate(rows):
        assert last <= elapsed <= v["seconds"]
        last = elapsed
        z, d = [np.array(list(map(int, q)), dtype=np.uint8) for q in (zh, dh)]
        assert 0 <= sh < 2**64
        sel = np.array([i for i in range(64) if (sh >> i) & 1], dtype=np.uint8)
        assert len(d) == len(z) == 64 and max(d.max(), z.max()) <= 4
        assert len(sel) == len(np.unique(sel)) == (paid if b else 0)
        if not b:
            assert not (k or d.any() or z.any())
        else:
            assert k > 0
            mask = np.ones(64, dtype=bool)
            mask[sel] = False
            assert (z[mask] == d[mask]).all()
            if mode == "full" or deep:
                with patch.object(train, "Routed", Frozen):
                    ref = train.fit(
                        grid, x, y, seed * 1000 + 10 * (b - 1) + 2, mode, 0, steps=k
                    )
                for a, c in zip(
                    (ref[0], ref[1], np.sort(ref[2])), (z, d, sel), strict=True
                ):
                    np.testing.assert_array_equal(a, c)
            # Only non-probe timestamps, marginalizing the context exactly.
            slots = schedule(seed, n, b)[2]
            free = np.ones(T, dtype=bool)
            free[slots] = False
            phase = np.searchsorted(cuts, np.flatnonzero(free) + b * T, side="right")
            weights = np.bincount(phase, minlength=len(p)).astype(np.int64)
            values = weights @ np.rint(20 * p).astype(np.int64).reshape(len(p), -1)
            values = values.reshape(5, 64)
            delta = values[z, np.arange(64)] - values[d, np.arange(64)]
            real += int(delta.sum())
            if mode == "full":
                # Offline diagnostic under one common frozen set of weights.
                s, _ = proposal(x, y)
                sketch = torch.tensor(np.column_stack((np.full(64, 0.60), s.T)))
                pos = np.maximum(delta, 0)
                positive += int(pos.sum())
                proxy += int(
                    pos[choose(Frozen.cheap, "proxy", sketch, None).numpy()].sum()
                )
                margin += int(
                    pos[choose(Frozen.cheap, "margin", None, None).numpy()].sum()
                )
        x, y, count = block(seed, b, z, p, cuts)
        assert h == count
        net += h
        if elapsed <= CAP:
            truncated += h
            reads += T
        updates += k
    return dict(
        score=100 * net / (T * B) - 0.25,
        capscore=100 * truncated / (T * B) - 0.25,
        reads=reads,
        updates=updates,
        messages=(updates + B - 1) * paid * 8,
        seconds=v["seconds"],
        positive=positive,
        proxy=proxy,
        margin=margin,
        real=100 * real / (20 * 64 * B * T),
    )


def summarize(path, deep):
    with lzma.open(path, "rt") as f:
        meta = json.loads(next(f))
        assert meta["target"] == TARGET and meta["cap"] == CAP
        runs = [json.loads(line) for line in f]
    checked = {(v["seed"], v["kind"], v["mode"]): check(v, deep) for v in runs}
    assert len(checked) == len(runs) == len(SEEDS) * len(KINDS) * len(MODES)
    out = {
        "meta": meta,
        "range": [min(v["seconds"] for v in runs), max(v["seconds"] for v in runs)],
    }
    for kind in KINDS:
        out[kind] = {}
        for mode in MODES:
            items = [checked[s, kind, mode] for s in SEEDS]
            row = {
                k: round(sum(v[k] for v in items) / len(items), 6)
                for k in (
                    "score",
                    "capscore",
                    "updates",
                    "messages",
                    "seconds",
                    "real",
                    "reads",
                )
            }
            row["over"] = sum(v["seconds"] > CAP for v in items)
            row["limited"] = sum(v["reads"] < B * T for v in items)
            if mode == "full":
                total = sum(v["positive"] for v in items)
                row["positive_units"] = int(total)
                for name in ["proxy", "margin"]:
                    row[name + "_recall"] = (
                        round(100 * sum(v[name] for v in items) / total, 6)
                        if total
                        else None
                    )
            if mode in ("proxy", "margin", "random"):
                for alt in ("base", "full", "random"):
                    for metric in ("score", "capscore"):
                        row[metric + "_vs_" + alt] = interval(
                            [
                                checked[s, kind, mode][metric]
                                - checked[s, kind, alt][metric]
                                for s in SEEDS
                            ]
                        )
            out[kind][mode] = row
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path(__file__).with_name("early.xz")
    )
    parser.add_argument("--deep", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(json.dumps(summarize(options.path, options.deep), indent=2))
