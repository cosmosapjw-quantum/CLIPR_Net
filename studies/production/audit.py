"""Independent evaluation of the production comparison from its raw records.

    python studies/production/audit.py RECORDS.xz [--design design.json] [--deep [--drift]] [--workers N] [--board]

The audit is the only place where simulator truth is read. For every stream it

* replays the committed tables and checks every recorded hit count,
* checks the bookkeeping of fits, updates and gate counters,
* computes the expected score of the committed tables in integer units of
  1/20 reward, so that summaries are byte-stable across hosts,
* in the capped design, credits a block only if its read finished by the cap.

``expected`` is the mean of the realized score given the context tape and the
probe design, taken over the outcome draws only. Contrasts are paired by seed.
``--deep`` refits every stream of a fixed design and compares all tables; a
difference stops the audit. Floating-point kernels differ between processors
and builds, so on another host a close decision can come out differently.
``--drift`` reports such differences instead of stopping: which streams, how
many table entries, and what they change in the expected score.
``--board`` prints the ranking of all policy and style pairs (exploratory).
The v1.0 release decision requires the archived capped run, locked design
and complete registered stream matrix. Custom decisions outside the reserved
seeds are labelled exploratory and cannot establish a release default.
"""

import argparse
import hashlib
import io
import json
import lzma
import sys
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.stats import t as student

from clipr_net.decision import ARMS
from clipr_net.world import B, T, block, n, schedule, world

HERE = Path(__file__).resolve().parent
UNIT = 5 / (T * B)  # points per 1/20 reward
LOCK = "14395842f2cfcea4203cfc1bfd61f85599c7e9f1"
PROTOCOL_SHA = "e0799e72ef1f9d0ac4dcec2d49d07ec100a4fd36fa80e61f899734722d84dc7f"
DESIGN_SHA = "25904d024d11a6cae02f5dd164c430b008f2ea6f718a09e5d04d0ebdd0d133f2"
RECORD_SHA = {
    "capped": "999a9efb352c48f63d648677b8eec15148b0fd6efdac47a27c4c5106e3941042",
    "fixed": "a633d9323639734be38bcbbcd83d1a71b54784c34efae3901db2609f8c5da513",
}
POLICIES = ["direct", "always", "proxy", "fresh", "ttl", "reuse", "forever", "random", "licensed", "guard", "cv"]


def validate_streams(meta, raw):
    """Check every key before replay. Neither a header nor a seed intersection is evidence of pairing."""
    if type(meta) is not dict:
        raise ValueError("malformed stream metadata")
    bounds = meta.get("seeds")
    if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(i) is not int for i in bounds)
            or bounds[0] > bounds[1]):
        raise ValueError("invalid seed range")
    lo, hi = bounds
    registered = meta.get("protocol") == LOCK or (lo <= 9128 and hi >= 9001)
    if registered:
        capped = meta.get("design") == "capped"
        expected = dict(protocol=LOCK, seeds=[9001, 9128], design="capped" if capped else "fixed",
                        steps=0 if capped else 12, target=0.8, cap=0.85, workers=6 if capped else 8,
                        pinned=capped, streams="registered", format=2, kinds=["mixed", "mux"],
                        styles=["mlp", "full"], policies=POLICIES if capped else POLICIES + ["direct3"])
        for field, value in expected.items():
            if type(meta.get(field)) is not type(value) or meta[field] != value:
                raise ValueError(f"registered {field} mismatch")
    mode = meta.get("streams", "all")
    if mode not in ("all", "registered"):
        raise ValueError("unknown stream selection")
    if any(k not in meta or type(meta[k]) is not list or any(type(x) is not str for x in meta[k])
           for k in ("kinds", "policies", "styles")):
        raise ValueError("malformed stream metadata")
    if type(raw) not in (list, tuple):
        raise ValueError("malformed stream records")
    cells = {(k, p, s) for k in meta["kinds"] for p in meta["policies"] for s in meta["styles"]
             if mode == "all" or s == "mlp" or p in ("direct", "guard", "direct3")}
    seen = set()
    for z in raw:
        if (type(z) is not dict or "seed" not in z
                or any(type(z.get(k)) is not str for k in ("kind", "policy", "style"))):
            raise ValueError("malformed stream record")
        key, seed = (z["kind"], z["policy"], z["style"]), z["seed"]
        if type(seed) is not int or not lo <= seed <= hi or key not in cells:
            raise ValueError(f"unexpected stream {key} seed {seed}")
        if (key, seed) in seen:
            raise ValueError(f"duplicate stream {key} seed {seed}")
        seen.add((key, seed))
    if not cells or len(seen) != len(cells) * (hi - lo + 1):
        raise ValueError("incomplete seed-by-control matrix")
    return registered


def validate_lock(meta, records, design):
    """The protocol specified one run only. A rerun cannot replace its measured timings."""
    if hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest() != PROTOCOL_SHA:
        raise ValueError("registered protocol file mismatch")
    if design is not None and hashlib.sha256(design).hexdigest() != DESIGN_SHA:
        raise ValueError("registered design mismatch")
    if hashlib.sha256(records).hexdigest() != RECORD_SHA[meta["design"]]:
        raise ValueError("registered record mismatch")


def load(path):
    with lzma.open(path, "rt") as f:
        meta = json.loads(next(f))
        return meta, [json.loads(line) for line in f]


def units(seed, kind, tables):
    """Expected reward of each block in twentieths, given contexts and probe slots."""
    p, cuts = world(seed, kind)
    q = np.rint(20 * p).astype(np.int64)
    assert np.abs(20 * p - q).max() < 1e-9
    out = []
    for b, table in enumerate(tables):
        x, _, slots = schedule(seed, n, b)
        act = table[x]
        act[slots] = np.arange(1, ARMS + 1)[:, None]
        phase = np.searchsorted(cuts, np.arange(T) + b * T, side="right")
        out.append(int(q[phase, act, x].sum()))
    return out


def replay(z, meta):
    """Check one stream against the simulator. Returns its audited numbers."""
    seed, kind, policy = z["seed"], z["kind"], z["policy"]
    rows = z["rows"]
    assert len(rows) == B
    p, cuts = world(seed, kind)
    tables = [np.frombuffer(bytes.fromhex(r["table"]), dtype=np.uint8).astype(np.int64) for r in rows]
    assert tables[0].max() == 0 and all(t.shape == (64,) and t.max() <= ARMS for t in tables)
    capped = meta["design"] == "capped"
    credit = [not capped or r["done"] <= meta["cap"] for r in rows]
    hits = 0
    for b, (r, table) in enumerate(zip(rows, tables)):
        assert block(seed, b, table, p, cuts)[2] == r["hits"]
        want = 0 if b == B - 1 else (3 if policy == "cv" else 1)
        assert r["fits"] == want and r["steps"] >= want
        if not capped:
            assert r["steps"] == meta["steps"] * want * (3 if policy == "direct3" else 1)
        g = r.get("gate")
        if g and "requests" in g:
            assert g["calls"] + g["hits"] == g["requests"] <= g["active"]
            if policy in ("fresh", "random"):
                assert g["hits"] == 0
            if policy == "proxy":
                assert g["calls"] == 0
        hits += r["hits"] * credit[b]
    expected = sum(u * c for u, c in zip(units(seed, kind, tables), credit))
    gates = [r.get("gate", {}) for r in rows]
    return dict(
        expected=expected, hits=hits, late=B - sum(credit),
        steps=sum(r["steps"] for r in rows), fits=sum(r["fits"] for r in rows),
        calls=sum(g.get("calls", 0) for g in gates), reused=sum(g.get("hits", 0) for g in gates),
        requests=sum(g.get("requests", 0) for g in gates), asked=sum(g.get("active", 0) for g in gates),
        audits=sum(g.get("audits", 0) for g in gates),
        head_ms=sum(r.get("head_us", 0) for r in rows) / 1000, seconds=z["seconds"],
        withdrawn=int(any(g.get("withdrawn") or g.get("state") == "withdrawn" for g in gates)),
        tables=tables,
    )


def interval(values, level=0.95):
    a = np.asarray(values, dtype=np.float64)
    k = len(a)
    mean, sd = float(a.mean()), float(a.std(ddof=1)) if k > 1 else 0.0
    half = float(student.ppf(0.5 + level / 2, k - 1) * sd / np.sqrt(k)) if k > 1 else float("nan")
    return mean, sd, mean - half, mean + half


def contrast(data, kind, a, b):
    """Paired difference a - b of expected score in points, over identical seed sets."""
    da, db = data[(kind, *a)], data[(kind, *b)]
    if not da or da.keys() != db.keys():
        raise ValueError("contrast needs identical nonempty seed sets")
    seeds = sorted(da)
    diff = [(da[s]["expected"] - db[s]["expected"]) * UNIT for s in seeds]
    mean, sd, lo, hi = interval(diff)
    k = len(diff)
    tstat = mean / (sd / np.sqrt(k)) if sd > 0 else 0.0
    return dict(
        kind=kind, a="/".join(a), b="/".join(b), n=k, mean=mean, sd=sd, low=lo, high=hi,
        t=float(tstat), p_greater=float(student.sf(tstat, k - 1)), p_two_sided=float(2 * student.sf(abs(tstat), k - 1)),
        wins=sum(d > 0 for d in diff), ties=sum(d == 0 for d in diff),
    )


def holm(pvalues):
    """Holm step-down adjusted p-values, in the input order."""
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def decide(rule, rows, cells, meta):
    """The registered release rule as a function of the summary of the deciding design.

    The gate becomes the default only if it beats the strongest simple control
    on the primary task (one-sided test) and the interval of its difference to
    the direct table on the safety task stays above minus the margin. Otherwise
    the default is the direct table of the style with the higher mean over the
    tasks.
    """
    by_name = {(r["name"], r["kind"]): r for r in rows}
    primary, safety = by_name[tuple(rule["primary"])], by_name[tuple(rule["safety"])]
    superior = bool(primary["p_greater"] < rule["alpha"])
    safe = bool(safety["low"] > -rule["margin"])
    direct = {style: float(np.mean([cells[f"{kind}/{rule['fallback']}/{style}"]["expected"] for kind in meta["kinds"]]))
              for style in meta["styles"]}
    gate = superior and safe
    policy, style = rule["candidate"] if gate else (rule["fallback"], max(direct, key=direct.get))
    return dict(
        primary=dict(name=primary["name"], kind=primary["kind"], mean=primary["mean"], low=primary["low"],
                     high=primary["high"], p_greater=primary["p_greater"], n=primary["n"], superior=superior),
        safety=dict(name=safety["name"], kind=safety["kind"], mean=safety["mean"], low=safety["low"],
                    high=safety["high"], margin=rule["margin"], not_inferior=safe),
        gate_default=gate, default_policy=policy, default_style=style, direct_mean_by_style=direct,
    )


def rounded(obj):
    if isinstance(obj, float):
        return round(obj, 6)
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v) for v in obj]
    return obj


def _refit(cell):
    """Train one stream of a fixed design again and return every committed table."""
    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(HERE))
    import run

    seed, kind, style, steps = cell
    return seed, kind, style, [(rec["policy"], [r["table"] for r in rec["rows"]])
                               for rec in run.fixed_streams(seed, kind, style, steps)]


def summarize(path, design=None, deep=False, board=False, workers=1, drift=False):
    if not __debug__:
        raise RuntimeError("the replay audit requires Python assertions enabled")
    records = Path(path).read_bytes()
    meta, raw = load(io.BytesIO(records))
    design_bytes = Path(design).read_bytes() if design else None
    registered = validate_streams(meta, raw)
    if registered:
        validate_lock(meta, records, design_bytes)
    data = defaultdict(dict)
    for z in raw:
        key = (z["kind"], z["policy"], z["style"])
        data[key][z["seed"]] = replay(z, meta)
    if deep:
        assert meta["design"] == "fixed"
        cells = sorted({(z["seed"], z["kind"], z["style"], meta["steps"]) for z in raw})
        differing = []
        with get_context("spawn").Pool(workers) as pool:
            for seed, kind, style, records in pool.imap_unordered(_refit, cells):
                for policy, tables in records:
                    if seed not in data.get((kind, policy, style), {}):
                        continue  # not recorded under --streams registered
                    old = data[(kind, policy, style)][seed]["tables"]
                    data[(kind, policy, style)][seed]["refit"] = True
                    if [bytes(t.astype(np.uint8)).hex() for t in old] == tables:
                        continue
                    assert drift, (seed, kind, style, policy)
                    new = [np.frombuffer(bytes.fromhex(t), dtype=np.uint8).astype(np.int64) for t in tables]
                    differing.append(dict(
                        seed=seed, kind=kind, style=style, policy=policy,
                        blocks=[b for b, (a, c) in enumerate(zip(old, new)) if not np.array_equal(a, c)],
                        entries=int(sum((a != c).sum() for a, c in zip(old, new))),
                        score_gap=(sum(units(seed, kind, new)) - sum(units(seed, kind, old))) * UNIT,
                    ))
        assert all(v.get("refit") for runs in data.values() for v in runs.values()), "a stream was not refitted"
        deep = not differing
    cells = {}
    for (kind, policy, style), runs in sorted(data.items()):
        vals = list(runs.values())
        score = [v["expected"] * UNIT - 0.25 for v in vals]
        mean, sd, lo, hi = interval(score)
        cells[f"{kind}/{policy}/{style}"] = dict(
            n=len(vals), expected=mean, sd=sd, low=lo, high=hi,
            realized=float(np.mean([100 * v["hits"] / (T * B) - 0.25 for v in vals])),
            **{f: float(np.mean([v[f] for v in vals])) for f in
               ("steps", "fits", "calls", "reused", "requests", "asked", "audits", "head_ms", "seconds")},
            late_blocks=sum(v["late"] for v in vals), withdrawn=sum(v["withdrawn"] for v in vals),
        )
    out = dict(meta=meta, streams=len(raw), hits_replayed=len(raw), deep=bool(deep), cells=cells)
    if drift:
        differing.sort(key=lambda d: (d["kind"], d["style"], d["policy"], d["seed"]))
        out["refit"] = dict(streams=len(raw), identical=len(raw) - len(differing), differing=differing)
    if design:
        spec = json.loads(design_bytes)
        rows = []
        for c in spec["contrasts"]:
            if meta["design"] not in c.get("designs", (meta["design"],)):
                continue
            for kind in c.get("kinds", meta["kinds"]):
                r = contrast(data, kind, tuple(c["a"]), tuple(c["b"]))
                rows.append(dict(name=c["name"], family=c["family"], **r))
        secondary = [r for r in rows if r["family"] == "secondary"]
        for r, adj in zip(secondary, holm([r["p_two_sided"] for r in secondary])):
            r["holm_two_sided"] = adj
        out["contrasts"] = rows
        rule = spec.get("decision")
        if rule and rule["design"] == meta["design"] and list(meta["seeds"]) == rule["seeds"]:
            out["decision"] = decide(rule, rows, cells, meta)
            if not registered:
                out["decision"]["exploratory"] = True
    if board:
        ranking = defaultdict(list)
        for name, c in cells.items():
            kind, policy, style = name.split("/")
            ranking[kind].append((c["expected"], f"{policy}/{style}"))
        out["board"] = {k: [[name, score] for score, name in sorted(v, reverse=True)] for k, v in ranking.items()}
    return rounded(out), data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", type=Path)
    ap.add_argument("--design", type=Path, default=None)
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--drift", action="store_true", help="with --deep: report differing refits instead of stopping")
    ap.add_argument("--workers", type=int, default=1, help="processes of the --deep refit")
    ap.add_argument("--board", action="store_true")
    args = ap.parse_args()
    if args.drift and not args.deep:
        ap.error("--drift needs --deep")
    out, _ = summarize(args.records, args.design, args.deep, args.board, args.workers, args.drift)
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
