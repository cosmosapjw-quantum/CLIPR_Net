"""Blind-policy replay and an offline, simulator-only validation of the estimand."""

import csv
import json
import lzma
from pathlib import Path
import numpy as np
from scipy.stats import t
from clipr_net.world import B, T, n, schedule, block, world
from clipr_net.locked import ETA, boundary, STYLES, MODES
from clipr_net.decision import advantage

ROOT = Path(__file__).resolve().parent


def check(v):
    seed, kind, mode, style = [v[k] for k in ("seed", "kind", "mode", "style")]
    p, cuts = world(seed, kind)
    # Exact numerators for this generator only. Do not quantize a new reward law.
    units = np.rint(20 * p).astype(np.int64)
    if (
        not np.allclose(units / 20, p, atol=1e-15, rtol=0)
        or not (units[:, 0] == 12).all()
    ):
        raise ValueError("Expected twentieths and the known 0.60 default")
    correction = mass = total = oracle = errors = naive = internal = 0.0
    count = positive = negative = miss = hits = updates = breach = 0
    assert len(v["rows"]) == B
    for b, row in enumerate(v["rows"]):
        d, r, base = np.frombuffer(
            bytes.fromhex(row["tables"]), dtype=np.uint8
        ).reshape(3, 64)
        assert max(d.max(), r.max(), base.max()) <= 4 and row["b"] == b
        if b == 0:
            assert not (d.any() or r.any() or base.any() or row["raw"])
        u = row["updates"]
        assert len(u) == (0 if b == B - 1 else 1 if mode == "direct" else 3)
        assert all(k > 0 and (not v["steps"] or k == v["steps"]) for k in u)
        updates += sum(u)
        forecast = row["raw"] + correction
        take = mode != "direct" and forecast > 0
        assert row["take"] == take and row["f"] == forecast
        if mode == "direct":
            assert (d == r).all()
        x, y, h = block(seed, b, r if take else d, p, cuts)
        g, m = advantage(d, r, x, y)
        assert row["hits"] == h and (row["g"], row["m"]) == (g, m)
        hits += h
        _, _, slots = schedule(seed, n, b)
        phase = np.searchsorted(cuts, slots + b * T, side="right")

        # Conditional expectation on each arm's own assigned probe times.
        def numerator(act):
            count = 12 * n * int((act == 0).sum())
            for a in range(4):
                freq = np.bincount(phase[a], minlength=len(p)).astype(np.int64)
                count += int(freq @ units[:, a + 1, :] @ (act == a + 1))
            return count

        denom = 20 * n * 64
        direct = numerator(d)
        truth = (numerator(r) - direct) / denom
        internal += (direct - numerator(base)) / denom
        if take:
            count += 1
            miss += int(truth < -1e-12)
            mass += m
            errors += forecast - truth
            naive += row["raw"] - truth
            total += g
            oracle += truth
            radius = boundary(mass)
            positive |= int(total > radius)
            negative |= int(total < -radius)
            breach |= int(abs(total - oracle) > radius + 1e-12)
            if mode == "adjust":
                correction += ETA * (g - forecast)
    if mode == "adjust":
        assert abs(errors - (total - oracle - correction / ETA)) < 1e-10
    return dict(
        seed=seed,
        kind=kind,
        style=style,
        mode=mode,
        score=100 * (hits / (T * B) - 0.0025),
        seconds=v["elapsed"],
        updates=updates,
        on=count,
        bad=miss,
        oracle=oracle,
        observed=total,
        naive=naive,
        resid=errors,
        radius=boundary(mass),
        positive=positive,
        negative=negative,
        breach=breach,
        internal=100 * internal / (B - 1),
    )


def read(path):
    with lzma.open(path, "rt") as f:
        meta = json.loads(next(f))
        runs = [json.loads(row) for row in f]
    fixed = meta["fixed"]
    seen = {}
    rows = []
    for v in runs:
        key = (v["seed"], v["kind"], v["style"], v["mode"])
        assert key not in seen
        assert v["steps"] == (6 if fixed else 0) and v["budget"] == (
            None if fixed else 1.5
        )
        seen[key] = v
        rows.append(check(v))
    for s in range(7101, 7109):
        for k in ("mixed", "mux"):
            for st in ("mlp", "full") if fixed else STYLES:
                for mode in ("cv", "adjust") if fixed else MODES:
                    assert (s, k, st, mode) in seen
                if fixed:
                    for a, b in zip(
                        seen[s, k, st, "cv"]["rows"], seen[s, k, st, "adjust"]["rows"]
                    ):
                        assert all(
                            a[field] == b[field]
                            for field in ("raw", "g", "m", "tables", "updates")
                        )
    assert len(rows) == (64 if fixed else 144)
    return meta, rows


def interval(diff):
    a = np.asarray(diff)
    return [
        round(float(v), 5)
        for v in (
            a.mean(),
            a.mean() - t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)),
            a.mean() + t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a)),
        )
    ]


def summary(rows):
    out = {}
    for kind in ("mixed", "mux"):
        groups = {}
        for row in sorted(rows, key=lambda r: r["seed"]):
            if row["kind"] == kind:
                groups.setdefault(row["style"] + "_" + row["mode"], []).append(row)
        d = {}
        for name, group in sorted(groups.items()):
            z = {
                k: sum(r[k] for r in group)
                for k in group[0]
                if k not in ("seed", "kind", "style", "mode")
            }
            e = {
                k: z[k] / len(group)
                for k in ("score", "seconds", "updates", "internal")
            }
            e.update({k: z[k] for k in ("on", "bad", "positive", "negative", "breach")})
            if z["on"]:
                e.update(
                    {
                        k: 100 * z[k] / z["on"]
                        for k in ("naive", "resid", "oracle", "observed")
                    }
                )
            d[name] = {k: round(v, 5) for k, v in e.items()}
        for x, y in [
            ("cnn_direct", "mlp_direct"),
            ("full_direct", "cnn_direct"),
            ("full_direct", "mlp_direct"),
        ] + [(s + "_adjust", s + "_" + m) for s in STYLES for m in ("direct", "cv")]:
            if x in groups and y in groups:
                d[x + " minus " + y] = interval(
                    [a["score"] - b["score"] for a, b in zip(groups[x], groups[y])]
                )
        out[kind] = d
    return out


if __name__ == "__main__":
    for name in ("timed", "fixed"):
        meta, rows = read(ROOT / (name + ".xz"))
        print(
            name,
            meta,
            len(rows),
            min(r["seconds"] for r in rows),
            max(r["seconds"] for r in rows),
        )
        with (ROOT / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (ROOT / (name + ".json")).write_text(json.dumps(summary(rows), indent=2) + "\n")
