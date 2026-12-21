"""Sequential role-cache checks. Only NumPy and the standalone board adapter are needed."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import lzma
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "qgain"))
from board import Env

ENV = Env()
MODES = ("P", "All", "Lock", "Screen", "Reuse", "Forever")
STYLES = ("cnn", "full")
SEEDS = (901, 902, 903, 904)
EDGES = np.array([8, 24, 64, 256])
CAPS = (1.25, 2.50)
B, T = 128, 256


@lru_cache(maxsize=8)
def ages(test):
    r = ENV.deck(test, 2)["r"]
    where = {}
    out = []
    for i in range(0, T, 8):
        count = [0, 0, 0, 0]
        for b in r[i]:
            if b in where:
                g = int(np.searchsorted(EDGES, i - where[b]))
                count[g] += 1
        for b in r[i]:
            where[b] = i
        out.append(count)
    return np.array(out)


def diff(x):
    return np.diff(np.r_[0, x])


def metrics(x):
    m = x["mode"]
    tr = x["train"]
    assert tr["nP"] == dict(full=10672, cnn=7097)[x["style"]] and tr["nF"] == 1089
    assert tr["P"] > 0 and tr["F"] > 0 and np.isfinite(list(tr.values())).all()
    train = tr["P"] + (0 if m == "P" else tr["F"])
    b = np.array(x["blocks"])
    assert b.shape == (32, 4 if m in MODES[:3] else 7)
    assert np.isfinite(b).all() and (np.floor(b[:, 1:]) == b[:, 1:]).all()
    time, wins, calls, changes = b[:, :4].T
    assert (diff(time) > 0).all() and ((0 <= diff(wins)) & (diff(wins) <= 8 * B)).all()
    assert ((0 <= diff(changes)) & (diff(changes) <= 7 * B)).all()
    assert 0 <= x["forward"] <= x["control"] <= time[-1] - x["pattern"]
    assert x["pattern"] > 0 and (x["forward"] > 0) == (m != "P")
    if m in MODES[:2]:
        assert not x["pulses"]
        assert (diff(calls) == (8 if m == "All" else 0)).all()
        if m == "P":
            assert changes[-1] == 0
    else:
        pulse = np.array(x["pulses"])
        assert pulse.shape == (32, 5) and np.isfinite(pulse).all()
        due, left, right, discord, hit = pulse.T
        assert np.array_equal(due, np.arange(32) * 8 + 2)
        assert ((hit >= 0) & (hit <= discord) & (discord <= 128)).all()
        assert (64 * (abs(left) + abs(right)) <= discord + 9 * hit).all()
        on = (left + right) > 0
        prev = np.r_[False, on[:-1]]
        active = 6 * on + prev
        assert (diff(changes) <= active * B).all()
        if m == "Lock":
            assert np.array_equal(diff(calls), 1 + active)
    extras = {}
    total = B * calls[-1]
    reuse = 0
    if m in MODES[3:]:
        paid, hits, chosen = map(diff, b[:, 4:].T)
        assert (chosen == paid - B + hits).all() and (
            (hits >= 0) & (chosen <= active * B)
        ).all()
        assert ((diff(calls) >= 1) & (diff(calls) <= 1 + active)).all()
        assert ((paid >= B + diff(calls) - 1) & (paid <= B * diff(calls))).all()
        assert (diff(changes) <= chosen).all()
        if m == "Screen":
            assert hits.sum() == 0
        total = paid.sum()
        reuse = hits.sum()
        a = np.array(x["cache"])
        assert a.shape == (32, 14) and np.isfinite(a).all()
        assert np.array_equal(a[:, 0], due)
        assert ((a[:, 1] == -1) | (a[:, 1] >= 0)).all()
        assert (np.floor(a[:, 2:13]) == a[:, 2:13]).all()
        assert np.array_equal(a[:, 3:7], ages(x["test"]))
        assert ((a[:, 7:11] >= 0) & (a[:, 7:11] <= a[:, 3:7])).all()
        n = a[:, 3:7].cumsum(axis=0)
        err = a[:, 7:11].cumsum(axis=0)
        end = ((n > 0) & (10 * err <= n)).cumprod(axis=1).sum(1)
        ttl = np.r_[0, EDGES][end]
        assert np.array_equal(ttl, a[:, 2])
        support = (EDGES[None, :] <= np.r_[0, ttl[:-1]][:, None]) & prev[:, None]
        possible = (support * a[:, 3:7]).sum(1)
        possible_errors = (support * a[:, 7:11]).sum(1)
        valid, mis, z = a[:, 11:].T
        assert (
            (valid <= possible) & (0 <= mis) & (mis <= valid) & (mis <= possible_errors)
        ).all()
        assert (abs(z) <= 9 * mis).all()
        extras = dict(
            eligible=chosen.sum(),
            expires=int((np.diff(ttl) < 0).sum()),
            revives=int(((ttl[:-1] == 0) & (ttl[1:] > 0)).sum()),
            ttl_mean=ttl.mean(),
            ttl_zero=(ttl == 0).sum(),
        )
    result = dict(
        win=100 * wins[-1] / (T * B),
        train=train,
        total=train + time[-1],
        control=1000 * x["control"],
        pattern=1000 * x["pattern"],
        forward=1000 * x["forward"],
        calls=calls[-1],
        computed=total,
        cached=reuse,
        flips=changes[-1],
        **extras,
    )
    for i, cap in enumerate(CAPS):
        done = np.where(train + time <= cap)[0]
        result["games" + str(i)] = len(done) * 8 * B
        result["wins" + str(i)] = wins[done[-1]] if len(done) else 0
    return result


def interval(a):
    means = np.array(a).reshape(4, 2).mean(axis=1)
    m = means.mean()
    delta = 3.182446305284263 * np.std(means, ddof=1) / 2
    return [round(float(v), 6) for v in (m, m - delta, m + delta)]


def validation(rows):
    # For 2 networks and 3 slopes. Original eligible rows frozen before the move.
    data = np.vstack([np.array(x["cache"]) for x in rows])
    graded = data[:, 3:7].sum(0)
    errors = data[:, 7:11].sum(0)
    n, disagree, contrast = data[:, 11:].sum(0)
    radius = min(
        [
            81 * lam * disagree + math.log(12 / 0.05) / lam
            for lam in (0.0025, 0.01, 0.04)
        ]
    )
    lo = max(-disagree, contrast - radius)
    hi = min(disagree, contrast + radius)
    ttl_dist = {str(k): int((data[:, 2] == k).sum()) for k in (0, *EDGES)}
    return dict(
        graded=graded.astype(int).tolist(),
        errors=errors.astype(int).tolist(),
        mismatch_pct=(100 * errors / graded).round(5).tolist(),
        eligible=int(n),
        disagree=int(disagree),
        score_sum=round(float(contrast), 6),
        rate=round(float(100 * contrast / n), 5) if n else None,
        limits=[round(float(100 * k / n), 5) for k in (lo, hi)]
        if n and hi >= lo
        else None,
        ttl=ttl_dist,
    )


def report(raw):
    assert len(raw["runs"]) == 96
    runs = {(x["seed"], x["style"], x["mode"], x["test"]): x for x in raw["runs"]}
    keys = [(s, 93000 + s * 10 + i) for s, i in product(SEEDS, range(2))]
    assert len(runs) == 96
    for s, test in keys:
        for style in STYLES:
            tr = [runs[s, style, m, test]["train"] for m in MODES]
            assert all(t == tr[0] for t in tr)
            assert tr[0] == runs[s, style, "P", 93000 + s * 10]["train"]
    result = {k: raw[k] for k in raw if k != "runs"}
    for st in STYLES:
        by = {m: [metrics(runs[s, st, m, t]) for s, t in keys] for m in MODES}
        out = {
            m: {k: round(float(np.mean([v[k] for v in g])), 6) for k in g[0]}
            for m, g in by.items()
        }
        out["delta"] = {
            k: {
                m: interval([a[k] - b[k] for a, b in zip(by["Reuse"], by[m])])
                for m in MODES
                if m != "Reuse"
            }
            for k in ("win", "control", "computed", "total", "wins0", "wins1")
        }
        out["checks"] = validation([runs[s, st, "Reuse", t] for s, t in keys])
        result[st] = out
    return result


if __name__ == "__main__":
    with lzma.open(ROOT / "cache.json.xz", "rt") as f:
        print(json.dumps(report(json.load(f)), indent=2, allow_nan=False))
