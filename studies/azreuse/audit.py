"""Recompute the chosen-outcome controller; paired oracles are strictly offline."""

import csv
import hashlib
import json
import lzma
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t
from play_reuse import a, g, N, B, MODES, CAP, WINDOWS


def report(seed, path, deep):
    assert set(path) == set(MODES)
    rng = np.random.default_rng(seed + 987000)
    p, q, v = a.load(seed)
    first, tail = g.Search(p, v), g.Search(p, v)
    done = {}
    hist = []
    loss = np.zeros(4)
    releases = {}
    prev = []
    table = {}
    masks = []
    simple = []
    old = []
    flips = []
    gaps = []
    pairs = {}
    agegap = []
    probe = []
    witness = None
    for b in range(B):
        states, perm = rng.choice(a.TEST, N), rng.permutation(N)
        frame = 12 <= b % 36 < 24
        ids = np.array(
            [
                2 * (np.argmax(p[s]) != np.argmax(q[s])) + int(len(g.LEGAL[s]) >= 6)
                for s in states
            ]
        )
        if b >= 2:
            prev.append(old[b - 2])
        if b in releases:
            ids0, obs, pred = releases.pop(b)
            hist.append((ids0, obs))
            loss += np.square(pred - obs).sum(1)
        pred = np.zeros((4, 4))
        for j, h in enumerate(WINDOWS):
            if hist:
                types = np.concatenate([c for c, y in hist[-h:]])
                signs = np.concatenate([y for c, y in hist[-h:]])
                for index in set(types):
                    pred[j, index] = signs[types == index].mean()
        winner = int(np.argmin(loss))
        result = {}
        splits = {}
        for key, rec in path.items():
            sel, paid, calls, raw, _, _ = rec["log"][b]
            assert sel == (
                winner if key in ("age", "reuse") else (0 if key == "short" else -1)
            )
            x = np.frombuffer(bytes.fromhex(raw), dtype=np.int8)
            assert ((0 <= x) & (x <= 5)).all()
            result[key] = np.where(x >= 3, 1, -1)
            splits[key] = x % 3
            use = np.full(N, key in ("mlp", "always"), dtype=bool)
            if key == "lock":
                use[:] = sum(prev[-6:]) > 0
                use[perm[:12]] = True
                use[perm[12:24]] = False
            if sel >= 0:
                use = pred[sel, ids] > 0
                if b % 4 == 0:
                    use[perm[:48]] = True
                    use[perm[48:]] = False
                elif key == "age":
                    masks.append(use.copy())
                elif key == "short":
                    simple.append(use.copy())
            assert paid == use.sum()
            if key == "reuse":
                new = set(states[use]) - table.keys()
                assert calls == len(new)
                for s, j in zip(states[use], splits[key][use], strict=True):
                    if s in table:
                        assert table[s] == j
                    table[s] = int(j)
            else:
                assert calls == paid
            if deep:
                for s, j, y in zip(states, splits[key], result[key], strict=True):
                    k = (int(s), 2 - int(j) if frame else int(j))
                    if k not in done:
                        move, _ = g.root(first, k[0], q, 3 * (k[1] + 1))
                        done[k] = g.play(tail, k[0], move)
                    assert done[k] == y
        assert (splits["equal"] == 1).all()
        assert (splits["age"] == splits["reuse"]).all() and (
            result["age"] == result["reuse"]
        ).all()
        old.append(
            int(result["lock"][perm[:12]].sum() - result["lock"][perm[12:24]].sum())
        )
        if b % 4 == 0:
            route = np.ones(N, dtype=int)
            route[perm[48:]] = -1
            obs = result["age"] * route
            releases[b + 2] = (ids, obs, pred[:, ids])
            arm = np.eye(4)[ids] * obs[:, None]
            probe.append((arm[perm[:48]] + arm[perm[48:]]) / 2)
            assert np.array_equal(
                splits["age"], np.where(route == 1, splits["always"], 1)
            )
            assert np.array_equal(splits["short"], splits["age"])
        else:
            tau = (result["always"] - result["equal"]) // 2
            gaps.extend(tau)
            agegap.extend([winner] * N)
            for key, mask in [("age", masks[-1]), ("short", simple[-1])]:
                assert np.array_equal(
                    result[key], np.where(mask, result["always"], result["equal"])
                )
                assert np.array_equal(splits[key], np.where(mask, splits["always"], 1))
            for i, z in enumerate(tau):
                s = int(states[i])
                c = int(ids[i])
                d = (
                    s,
                    int(splits["always"][i]),
                    int(result["equal"][i]),
                    int(result["always"][i]),
                )
                if z:
                    pairs[(frame, c, int(z))] = d
                    if not witness and (frame, c, int(-z)) in pairs:
                        witness = dict(
                            seed=seed,
                            frame=bool(frame),
                            cell=c,
                            positive=pairs[frame, c, 1],
                            negative=pairs[frame, c, -1],
                        )
                oldd = pairs.get((not frame, s, 2))
                if oldd:
                    assert d[:3] == oldd[:3]
                    if d[3] != oldd[3]:
                        flips.append((d, oldd))
                pairs[frame, s, 2] = d
        # Smoke gate check even when no expensive board replay is requested.
        for k in ("lock", "short", "age", "reuse"):
            assert np.logical_or(splits[k] == 1, splits[k] == splits["always"]).all()
            assert (
                result[k] == np.where(splits[k] == 1, result["equal"], result["always"])
            ).all()
    # Score cells for a fixed family of historical plans. No labels enter play here.
    z0 = np.concatenate(probe, axis=0)
    elapsed = np.arange(1, len(z0) + 1)[:, None]
    mean = z0.cumsum(axis=0) / elapsed
    rad = np.minimum.reduce(
        [
            (np.log(2 * 8 * 4 * 3 / 0.05) / rate + rate * (z0 * z0).cumsum(axis=0))
            / elapsed
            for rate in (0.125, 0.25, 0.5)
        ]
    )
    box = dict(
        ever_positive=int(((mean - rad) > 0).any(0).sum()),
        ever_negative=int(((mean + rad) < 0).any(0).sum()),
        midpoint=mean[-1].tolist(),
        radius=rad[-1].tolist(),
    )
    rows = []
    for k, rec in path.items():
        logs = rec["log"]
        assert len(logs) == B
        games = np.array(
            [np.frombuffer(bytes.fromhex(log[3]), dtype=np.int8) for log in logs]
        )
        win = (games >= 3).sum(1)
        row = dict(
            seed=seed,
            mode=k,
            pct=100 * win.sum() / (B * N),
            requests=sum(r[1] for r in logs),
            computed=sum(r[2] for r in logs),
            batches=sum(r[2] > 0 for r in logs),
            prep=rec["prep"],
            tail=rec["tail"],
        )
        for j, label in enumerate(("cpu", "wall")):
            times = np.array([r[4 + j] for r in logs])
            assert np.all(np.diff(times) > 0)
            row[label] = times[-1]
            row[label + "_games"] = int((times <= CAP).sum() * N)
            row[label + "_wins"] = int(win[times <= CAP].sum())
        rows.append(row)
    m = np.concatenate(masks)
    z = np.array(gaps)
    info = dict(
        seed=seed,
        age=np.bincount(agegap, minlength=4).tolist(),
        expected_nominal=sum(WINDOWS[j] for j in agegap) / len(agegap),
        positive=int((z > 0).sum()),
        negative=int((z < 0).sum()),
        activated=int(m.sum()),
        captured=int(((z > 0) & m).sum()),
        harmful=int(((z < 0) & m).sum()),
        flips=len(flips),
        example=flips[:1],
        collision=witness,
        box=box,
    )
    return rows, info


def ci(x):
    q = np.asarray(x)
    avg = q.mean()
    half = t.ppf(0.975, len(q) - 1) * q.std(ddof=1) / np.sqrt(len(q))
    return [round(float(v), 5) for v in (avg, avg - half, avg + half)]


def audit(raw, deep):
    rows = []
    selection = []
    assert len(raw["runs"]) == len(MODES) * 8
    for seed in a.SEEDS:
        path = {r["mode"]: r for r in raw["runs"] if r["seed"] == seed}
        summary, sel = report(seed, path, deep)
        rows.extend(summary)
        selection.append(sel)
    files = (
        "play_reuse.py",
        "../azlock/play_locked.py",
        "../../src/clipr_net/model.py",
        "../azopen/run.py",
        "../azopen/engine/frozen.npz",
        "../azopen/engine/board8.py",
    )
    source = {
        p: hashlib.sha256(
            (Path(__file__).resolve().parent / p).read_bytes()
        ).hexdigest()
        for p in files
    }
    stats = {"source": source, "diagnostics": selection}

    def col(name, field):
        return np.array([r[field] for r in rows if r["mode"] == name])

    for key in MODES:
        stats[key] = {k: ci(col(key, k)) for k in rows[0] if k not in ("mode", "seed")}
    for key, other in [("reuse", x) for x in MODES[:-1]] + [("age", "short")]:
        stats[f"{key}-{other}"] = {
            k: ci(col(key, k) - col(other, k))
            for k in rows[0]
            if k not in ("mode", "seed")
        }
    text = json.dumps(stats, indent=2) + "\n"
    with open("scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    Path("summary.json").write_text(text)
    for key in list(MODES) + ["reuse-lock", "reuse-always", "reuse-age", "age-short"]:
        print(key, *[stats[key][k] for k in ("pct", "computed", "cpu", "cpu_wins")])
    print(
        "total",
        {
            k: sum(s[k] for s in selection)
            for k in (
                "positive",
                "negative",
                "activated",
                "captured",
                "harmful",
                "flips",
            )
        },
    )
    print("windows", np.sum([s["age"] for s in selection], axis=0) / N)
    print("witness", selection[0])


def read():
    runs = []
    for part in ("a", "b"):
        with lzma.open(f"games-{part}.xz", "rt") as f:
            data = json.load(f)
        assert len(data["runs"]) == 28
        runs.extend(data["runs"])
    return {"runs": runs}


if __name__ == "__main__":
    audit(read(), "--deep" in sys.argv)
