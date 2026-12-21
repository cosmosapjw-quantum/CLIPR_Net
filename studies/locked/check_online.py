"""Verify the secondary decision rule and conditional coverage on every prefix."""

import csv, json, lzma
from pathlib import Path
import numpy as np
from audit import interval
from clipr_net.world import world, block, B, T, schedule, n
from clipr_net.locked import advantage, boundary, STYLES

here = Path(__file__).resolve().parent


def check(v):
    s = v["seed"]
    p, cuts = world(s, v["kind"])
    mass = total = truth = 0.0
    on = breach = hits = off = prev = 0
    assert len(v["rows"]) == B
    for b, (take, low, g, m, h, hexdata, k) in enumerate(v["rows"]):
        assert low == total - boundary(mass) and int(low > 0) == take
        d, r = np.frombuffer(bytes.fromhex(hexdata), dtype=np.uint8).reshape(2, 64)
        assert max(d.max(), r.max()) <= 4 and (b or not (d.any() or r.any()))
        assert (k > 0) == (b < B - 1)
        x, y, score = block(s, b, r if take else d, p, cuts)
        assert score == h and advantage(d, r, x, y) == (g, m)
        hits += score
        _, _, slots = schedule(s, n, b)
        phase = np.searchsorted(cuts, slots + b * T, side="right")
        for a in range(4):
            w = (r == a + 1).astype(float) - (d == a + 1)
            truth += float(((p[phase[a], a + 1, :] - 0.60) * w).mean())
        total += g
        mass += m
        breach |= int(abs(total - truth) > boundary(mass) + 1e-12)
        on += take
        off += int(prev and not take)
        prev = take
    return 100 * (hits / (B * T) - 0.0025), on, breach, off


if __name__ == "__main__":
    with open(here / "timed.csv") as f:
        refs = {
            (int(r["seed"]), r["kind"], r["style"]): float(r["score"])
            for r in csv.DictReader(f)
            if r["mode"] == "direct"
        }
    with lzma.open(here / "online.xz", "rt") as f:
        runs = [json.loads(row) for row in f]
    seen = {(v["seed"], v["kind"], v["style"]): check(v) for v in runs}
    assert len(runs) == len(seen) == 48 and refs.keys() == seen.keys()
    out = {}
    for kind in ("mixed", "mux"):
        for st in STYLES:
            keys = [(s, kind, st) for s in range(7101, 7109)]
            a = np.array([seen[k] for k in keys])
            out[kind + "_" + st] = dict(
                score=round(a[:, 0].mean(), 5),
                adopt=int(a[:, 1].sum()),
                breach=int(a[:, 2].sum()),
                withdrawals=int(a[:, 3].sum()),
                minus_direct=interval(a[:, 0] - np.array([refs[k] for k in keys])),
            )
    secs = [v["seconds"] for v in runs]
    out["seconds"] = [min(secs), max(secs), sum(t > 1.5 for t in secs)]
    (here / "online.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)
