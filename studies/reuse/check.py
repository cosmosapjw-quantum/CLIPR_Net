"""Recreate selected reads and event-time survival forecasts from compact records."""

import json, lzma, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.stats import t
from clipr_net.reuse import Bank, trial, POLICIES
from clipr_net.world import B, T, world, block

BASE = Path(__file__).resolve().parent


def load(path):
    with lzma.open(path, "rt") as f:
        meta = json.loads(next(f))
        raw = [json.loads(z) for z in f]
    return meta, raw


def replay(z, refit):
    s, k, st, m = [z[f] for f in ("seed", "kind", "style", "mode")]
    p, cuts = world(s, k)
    bank = Bank()
    hits = updates = fits = 0
    rows = z["rows"]
    assert len(rows) == B
    pending = []
    for b, r in enumerate(rows):
        table = np.frombuffer(bytes.fromhex(r["table"]), dtype=np.uint8)
        assert table.shape == (64,) and table.max() <= 4 and (b or table.max() == 0)
        x, y, h = block(s, b, table, p, cuts)
        assert h == r["hits"]
        hits += h
        fs = 0 if b == B - 1 else (3 if m == "cv" else 1)
        assert r["fits"] == fs and r["steps"] >= fs
        updates += r["steps"]
        fits += fs
        if fs:
            _, _, now, hs, rho = bank.screen(x, y, np.zeros(64, dtype=int))
            pending.append((now, rho, hs))
            if "gate" in r:
                g = r["gate"]
                assert g["arms"] == int((now != 0).sum()) and g["rho"] == rho
                assert (
                    g["h"] == int(hs.sum())
                    and g["calls"] + g["hits"] == g["requests"] <= g["active"]
                )
                if m == "fresh":
                    assert not g["hits"]
                if m == "proxy":
                    assert not g["calls"]
    if refit:
        new = trial(s, k, st, m, steps=12)
        assert new["check"] == z["check"]
        for a, b in zip(rows, new["rows"]):
            assert all(a[attr] == b[attr] for attr in a if attr != "head_us")
    stats = {
        f: sum(row.get("gate", {}).get(f, 0) for row in rows)
        for f in ("active", "calls", "requests", "hits", "h", "arms", "age")
    }
    stats["head_ms"] = sum(row.get("head_us", 0) for row in rows) / 1000
    stats.update(
        net=100 * (hits / (B * T) - 0.0025),
        seconds=z["seconds"],
        steps=updates,
        fits=fits,
    )
    check = z.get("check", [0] * 8)
    assert check[0] == stats["active"]
    stats.update(
        dict(
            zip(
                (
                    "asked",
                    "wins",
                    "found",
                    "missed",
                    "flip",
                    "reuse",
                    "netover",
                    "changed",
                ),
                check,
            )
        )
    )
    return stats, pending


def interval(values):
    a = np.array(values)
    x = a.mean()
    h = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return [round(float(v), 5) for v in (x, x - h, x + h)]


def frac(a, b):
    return round(float(a / b), 6) if b else None


def summarize(path, deep):
    meta, raw = load(path)
    fixed = meta["fixed"]
    capped = "cap" in meta
    seeds = range(8501, 8509) if capped else range(8301, 8309)
    data = defaultdict(dict)
    states = {}
    for z in raw:
        s, k, st, m = [z[f] for f in ("seed", "kind", "style", "mode")]
        key = k + "_" + st
        assert (m, s) not in data[key]
        data[key][m, s], pending = replay(z, deep and fixed)
        if capped:
            assert len(z["finished"]) == B and np.all(np.diff(z["finished"]) >= 0)
            earned = sum(
                row["hits"]
                for row, q in zip(z["rows"], z["finished"])
                if q <= meta["cap"]
            )
            data[key][m, s]["net"] = 100 * (earned / (B * T) - 0.0025)
        if (k, s) not in states:
            states[k, s] = pending
    assert len(raw) == (96 if fixed else 280)
    assert set(data) == {
        k + "_" + a
        for k in ("mixed", "mux", "reverse")
        for a in (("mlp",) if k == "reverse" or fixed else ("mlp", "full"))
    }
    secs = [z["seconds"] for z in raw]
    results = dict(
        runtime=meta,
        trials=len(raw),
        seconds=[min(secs), max(secs)],
        above_target=None if fixed else sum(q > 0.8 for q in secs),
    )
    if capped:
        results["censored"] = sum(v["finished"][-1] > meta["cap"] for v in raw)
    modes = ("fresh", "ttl", "reuse", "proxy") if fixed else POLICIES
    for key, values in sorted(data.items()):
        tab = {}
        for m in modes:
            rows = [values[m, s] for s in seeds]
            fields = {f: sum(r[f] for r in rows) for f in rows[0]}
            z = {
                f: round(fields[f] / 8, 6)
                for f in (
                    "net",
                    "seconds",
                    "steps",
                    "fits",
                    "calls",
                    "requests",
                    "head_ms",
                )
            }
            z.update(
                active=frac(fields["active"], 8 * 15 * 64),
                recall=frac(fields["found"], fields["wins"]),
                precision=frac(fields["found"], fields["asked"]),
                reused=frac(fields["hits"], fields["requests"]),
                age=frac(fields["age"], fields["hits"]),
                h=frac(fields["h"], fields["arms"]),
                forgone=frac(fields["missed"] * 100, 8 * 15 * 64 * T * 20),
                flip=frac(fields["flip"], 8 * 15 * 64),
                versus_fresh_table=frac(fields["reuse"] * 100, 8 * 15 * 64 * T * 20),
                versus_direct_table=frac(fields["netover"] * 100, 8 * 15 * 64 * T * 20),
            )
            for ref in modes:
                if ref == m:
                    continue
                if m in ("reuse", "fresh", "ttl") and ref in (
                    "direct",
                    "cv",
                    "fresh",
                    "ttl",
                    "proxy",
                    "always",
                ):
                    z["minus_" + ref] = interval(
                        [values[m, s]["net"] - values[ref, s]["net"] for s in seeds]
                    )
            tab[m] = z
        results[key] = tab
    if not fixed:
        results["survival"] = {}
        for k in ("mixed", "mux", "reverse"):
            out = {}
            for h in (1, 2, 3):
                pairs = []
                for s in seeds:
                    q = states[k, s]
                    for i, (now, rho, hs) in enumerate(q[:-h]):
                        for a in np.flatnonzero(now):
                            truth = all(
                                now[a] == future[0][a]
                                for future in q[i + 1 : i + 1 + h]
                            )
                            pairs.append((rho**h, float(truth), float(hs[a] >= h)))
                if pairs:
                    f, y, valid = np.array(pairs).T
                    out[h] = dict(
                        count=len(y),
                        pred=round(f.mean(), 6),
                        observed=round(y.mean(), 6),
                        brier=round(((f - y) ** 2).mean(), 6),
                        always=round(((1 - y) ** 2).mean(), 6),
                        valid=frac((valid * y).sum(), valid.sum()),
                        eligible=int(valid.sum()),
                    )
                else:
                    out[h] = dict(count=0)
            results["survival"][k] = out
    return results


if __name__ == "__main__":
    for mode in (
        ("timed", "fixed") if "--host" in sys.argv else ("timed", "fixed", "capped")
    ):
        out = summarize(BASE / (mode + ".xz"), "--deep" in sys.argv)
        report = json.dumps(out, indent=2, sort_keys=True) + "\n"
        if "--write" in sys.argv:
            (BASE / (mode + ".json")).write_text(report)
        else:
            assert json.loads((BASE / (mode + ".json")).read_text()) == json.loads(
                report
            )
        print(mode, out["trials"], out["seconds"], out["above_target"])
