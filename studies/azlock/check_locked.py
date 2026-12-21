"""Retrospective audit only. Uses outcomes from independently played matched controls."""

import csv
import json
import lzma
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "azopen"))
import run as a


def verify_seed(seed, records, deep):
    assert len(records) == 7 and all(len(r["log"]) == 72 for r in records.values())
    rng = np.random.default_rng(seed + 730000)
    traces = {key: [] for key in records if key.endswith("lock")}
    targets = {key: [] for key in traces}
    fold_logs = []
    if deep:
        p, q, v = a.load(seed)
        first, tail = a.g.Search(p, v), a.g.Search(p, v)
    cache = {}
    for b in range(72):
        state, perm = rng.choice(a.TEST, 96), rng.permutation(96)
        for key, rec in records.items():
            active, calls, split, out, *_ = rec["log"][b]
            split = np.array(split)
            y = np.array(out)
            assert np.isin(split, [0, 1, 2]).all() and np.isin(y, [-1, 1]).all()
            if key == "equal":
                assert not active and not calls and (split == 1).all()
            elif key.endswith("direct"):
                assert active and calls == 96
            else:
                old = traces[key][max(0, b - 7) : max(0, b - 1)]
                lock = int(sum(old) > 0)
                ids = perm[:12] if not lock else np.r_[perm[:12], perm[24:]]
                mask = np.zeros(96, dtype=bool)
                mask[ids] = 1
                assert active == lock and calls == len(ids)
                alt = records[key.replace("lock", "direct")]["log"][b]
                y0 = np.array(records["equal"]["log"][b][3])
                y1 = np.array(alt[3])
                assert (y == np.where(mask, y1, y0)).all(), (
                    seed,
                    b,
                    key,
                    "paired result",
                )
                assert (split == np.where(mask, alt[2], 1)).all(), (
                    seed,
                    b,
                    key,
                    "paired action",
                )
                # Disjoint balanced folds at this block. All 24 are used in future locks.
                z = []
                for k in (0, 6):
                    z.append(
                        (y[perm[k : k + 6]].sum() - y[perm[12 + k : 18 + k]].sum()) / 12
                    )
                x1, x2 = z
                # Preserve exact zero ties in the six-block decision statistic.
                probes = y[perm[:24]]
                traces[key].append(int(probes[:12].sum() - probes[12:].sum()))
                tau = (y1[perm[24:]] - y0[perm[24:]]).mean() / 2
                h1, h2 = int(x1 > 0), int(x2 > 0)
                reuse = (h1 * x1 + h2 * x2) / 2
                cf = (h1 * x2 + h2 * x1) / 2
                ref = (h1 + h2) * tau / 2
                seq = lock * (x1 + x2) / 2
                seqref = lock * tau
                targets[key].append(
                    [reuse, cf, ref, seq, seqref, reuse - ref, cf - ref, seq - seqref]
                )
                fold_logs.append(
                    [seed, key, b, x1, x2, lock, tau, reuse, cf, ref, seq, seqref]
                )
            if deep:
                for s, j, win in zip(state, split, y, strict=True):
                    # Re-express the prior exchange as reversing the branch budgets.
                    j2 = int(2 - j if 12 <= b % 36 < 24 else j)
                    k = int(s), j2
                    if k not in cache:
                        move, _ = a.g.root(first, int(s), q, 3 * (j2 + 1))
                        cache[k] = a.g.play(tail, int(s), move)
                    assert cache[k] == win, (seed, s, key, win, cache[k])
    summary = []
    for key, rec in records.items():
        stamps = np.array([row[4:] for row in rec["log"]])
        assert (np.diff(stamps, axis=0) > 0).all()
        wins = np.array([sum(v > 0 for v in r[3]) for r in rec["log"]])
        row = {
            "seed": seed,
            "mode": key,
            "params": rec["params"],
            "prep": rec["prep"],
            "pct": 100 * wins.sum() / 6912,
            "calls": sum(r[1] for r in rec["log"]),
            "on": sum(r[0] for r in rec["log"]),
            "tail": rec["tail"],
        }
        for i, label in enumerate(("cpu", "elapsed")):
            keep = stamps[:, i] <= 2.0
            row[label] = stamps[-1, i]
            row[label + "_games"] = 96 * keep.sum()
            row[label + "_wins"] = wins[keep].sum()
        if key in targets:
            values = np.mean(np.array(targets[key]), 0) * 100
            row.update(
                zip(
                    (
                        "reuse",
                        "cross",
                        "audit",
                        "seq",
                        "seqref",
                        "bias_reuse",
                        "bias_cross",
                        "bias_seq",
                    ),
                    values,
                    strict=True,
                )
            )
        summary.append(row)
    return summary, fold_logs


def interval(x):
    x = np.asarray(x, dtype=float)
    diff = t.ppf(0.975, 7) * x.std(ddof=1) / np.sqrt(8)
    return [round(float(f), 6) for f in (x.mean(), x.mean() - diff, x.mean() + diff)]


def main():
    parts = [
        json.loads(lzma.decompress((HERE / f"blocks-{part}.json.xz").read_bytes()))
        for part in ("a", "b")
    ]
    runs = [r for part in parts for r in part["runs"]]
    assert len(runs) == 56
    rows = []
    folds = []
    for seed in a.SEEDS:
        records = {r["mode"]: r for r in runs if r["seed"] == seed}
        summary, logs = verify_seed(seed, records, "--deep" in sys.argv)
        rows.extend(summary)
        folds.extend(logs)
    with (HERE / "scores.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(max(rows, key=len)))
        w.writeheader()
        w.writerows(rows)
    if "--diagnostics" in sys.argv:
        with (HERE / "diagnostic.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "seed",
                    "mode",
                    "block",
                    "first",
                    "second",
                    "lock",
                    "tau",
                    "reuse",
                    "cross",
                    "audit",
                    "seq",
                    "seqref",
                ]
            )
            w.writerows(folds)
    labels = sorted({r["mode"] for r in rows})

    def get(tag, k):
        val = [r[k] for r in rows if r["mode"] == tag]
        assert len(val) == 8
        return np.array(val)

    means = {
        name: {
            k: interval(get(name, k))
            for k in next(x for x in rows if x["mode"] == name)
            if k not in ("seed", "mode")
        }
        for name in labels
    }
    pairs = {
        f"{a}-{b}": {
            k: interval(get(a, k) - get(b, k))
            for k in ("pct", "cpu", "elapsed", "cpu_wins", "elapsed_wins")
        }
        for a in labels
        for b in labels
        if a != b
    }
    (HERE / "summary.json").write_text(
        json.dumps({"means": means, "contrasts": pairs}, indent=2) + "\n"
    )
    print(
        len(rows) * 72 * 96,
        "actions and causal locks verified. Independent game replay:",
        "--deep" in sys.argv,
    )


if __name__ == "__main__":
    main()
