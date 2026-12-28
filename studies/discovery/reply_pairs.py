"""Reachability of joint reply corrections in a fixed, archived two-ply menu.

Command (with clipr-net-discovery installed, no network or new training):
  python reply_pairs.py QUARTZ_CHECKOUT CLIPR_CHECKOUT/studies/access/az.json
Uses only the audited shallow position panel, never the timed games.
"""
import gzip
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
import struct
import sys

QCOMMIT = "362a7d2b6ce46e55cade003a487def94212961b7"
MANIFEST = "f0b089f28822de2af42a6154d04841a3b9ff9a8e6a95f854617faf67f9870002"
RING = "58c1d6c40cf81cb12d8e20ce8e3877d0896c8f924884fb9055d5fc48c803c308"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Input mismatch: {path.name}")
    return data


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def masks(eligible):
    for k in range(1 + len(eligible)):
        for s in itertools.combinations(eligible, k):
            yield sum(1 << j for j in s)


def panel(w, z, eligible):
    """Compute all selectors and separately test the minimal prefix for every choice."""
    b = w.index(max(w))
    order = sorted(range(len(w)), key=lambda j: (-w[j], j != b, j))
    prefix = {j: sum(1 << k for k in order[:r]) for r, j in enumerate(order)}
    picks, gaps = {}, {}
    for s in masks(eligible):
        u = [z[j] if s & (1 << j) else w[j] for j in range(len(w))]
        a = b if u[b] == max(u) else u.index(max(u))
        picks[s] = a
        gaps[s] = u[a] - max(x for j, x in enumerate(u) if a != j)
    for s, j in picks.items():
        # Before scoring outcomes, verify both necessity and sufficiency of the prefix.
        p = prefix[j]
        assert s & p == p and picks[p] == j
    # Alternative constructive check using only the order and previous reductions.
    winners = [order[0]]
    previous = []
    for j in order:
        if previous and max(previous) < (w[j], j == b, -j):
            winners.append(j)
        if j not in eligible:
            break
        previous.append((z[j], j == b, -j))
    assert set(winners) == set(picks.values())
    return picks, gaps, order



def grouped(w,z,classes,picks):
    """Minimum admissions when the same decision must apply to each class."""
    b = picks[0]
    full = {j:sum(1 << i for i in classes if classes[i] == classes[j])
            for j in classes}
    represented = {s:j for s,j in picks.items() if
                   all(not s & (1 << i) or s & f == f for i,f in full.items())}
    forced = {}
    for j in range(len(w)):
        s = 0
        for _ in range(2):
            candidate = (z[j] if s & (1 << j) else w[j], j == b, -j)
            for i in classes:
                if i != j and (w[i], i == b, -i) > candidate:
                    s |= full[i]
        # Any ineligible or insufficiently lowered blocker makes this target unreachable.
        if represented[s] == j:
            forced[j] = s
    assert set(forced) == set(represented.values())
    for s,j in represented.items():
        assert s & forced[j] == forced[j]
    return forced


def partitions(labels, n):
    if len(labels) == n:
        yield dict(enumerate(labels))
    else:
        for k in range(max(labels, default=-1)+2):
            yield from partitions(labels+[k], n)

from clipr_discovery import reachable as lazy

def finite():
    checked_menus = checked_subsets = groupings = 0
    for data in itertools.product(tuple((i, j) for i in range(3) for j in range(i+1)), repeat=4):
        w, z = zip(*data)
        picks, _, _ = panel(w, z, range(4))
        assert set(lazy(w, range(4), z.__getitem__)) == set(picks.values())
        for classes in partitions([],4):
            grouped(w,z,classes,picks)
            groupings += 1
        checked_menus += 1
        checked_subsets += len(picks)
    return dict(menus=checked_menus, subsets=checked_subsets, groupings=groupings)


def board(branches, counts, per_seed):
    assert 2 <= len(branches) <= 4
    assert len({a["key"] for a in branches}) == len(branches)
    inspected = []
    def probe(j):
        inspected.append(j)
        return f32(branches[j]["proposed"])
    reached = lazy([f32(x["w"]) for x in branches],
                   [j for j,x in enumerate(branches) if x["total"] > 4], probe)
    assert len(inspected) == len(set(inspected))
    counts["lazy_reads"] += len(inspected)
    counts["lazy_two_or_more"] += len(inspected) >= 2
    w, z, q, active, group = [], [], [], [], {}
    for j, a in enumerate(branches):
        values = [f32(v) for v in a["values"]]
        assert len(values) == a["total"] and all(-1 <= v <= 1 for v in values)
        direct = f32(a["w"])
        assert min(values[:4], default=direct) == direct
        w.append(direct)
        q.append(min(values, default=direct))
        z.append(direct)
        if a["total"] > 4:
            assert 4 <= a["j"] < min(a["total"], 12)
            assert values[a["j"]] == f32(a["proposed"])
            z[-1] = min(direct, f32(a["proposed"]))
            active.append(j)
            group[j] = (a["c"], a["j"] != 4)
        counts["replies"] += len(values)
    picks, gaps, order = panel(w, z, active)
    assert set(reached) == set(picks.values())
    forced = grouped(w,z,group,picks)
    base = picks[0]
    gain = {s: q[a] - q[base] for s, a in picks.items()}
    counts["positive_under_grouping"] += max(gain[s] for s in forced.values()) > 0
    counts["best_grouped_gain_sum"] += max(gain[s] for s in forced.values())
    counts["positions"] += 1
    counts["eligible"] += len(active)
    counts["subsets"] += len(picks)
    counts["direct_tied"] += gaps[0] == 0
    counts["ties"] += sum(g == 0 for g in gaps.values())
    counts["possible_full"] += max(q) > q[base]
    counts["direct_regret"] += max(q) - q[base]
    counts["all_nominees_regret"] += max(q) - q[picks[max(picks)]]
    counts["any_gain"] += max(gain.values()) > 0
    counts["best_gain_sum"] += max(gain.values())
    counts["best_single_sum"] += max(v for s, v in gain.items() if s & (s-1) == 0)
    counts["single_improvable"] += any(gain[1 << j] > 0 for j in active)
    counts["best_two_sum"] += max(v for s, v in gain.items() if s.bit_count() <= 2)
    counts["strict_min_pair"] += (
        max(v for s, v in gain.items() if s.bit_count() <= 2) > 0 and
        max(v for s, v in gain.items() if s.bit_count() <= 1) <= 0)
    positive, negative, strict = False, False, False
    for i, j in itertools.combinations(active, 2):
        u, v = 1 << i, 1 << j
        d = gain[u | v] - gain[u] - gain[v]
        for tol, suffix in [(0., ""), (1e-6, "_tol")]:
            counts["positive" + suffix] += d > tol
            counts["negative" + suffix] += d < -tol
            counts["neutral" + suffix] += abs(d) <= tol
        counts["pairs"] += 1
        positive |= d > 0
        negative |= d < 0
        if max(gain[u], gain[v]) <= 0 and gain[u | v] > 0:
            assert {i, j} == set(order[:2]) and picks[u | v] == order[2]
            strict = True
            per_seed["strict"] += 1
            counts["strict"] += 1
            counts["strict_total_gain"] += gain[u | v]
            counts["strict_over_tol"] += gain[u | v] > 1e-6
            counts["strict_clear_winner"] += (
                gain[u | v] > 1e-6 and min(gaps[a] for a in (0,u,v,u|v)) > 1e-6)
            counts["strict_equal_both_single"] += gain[u] == gain[v] == 0
            target = picks[u | v]
            if target in forced:
                counts["strict_min_class_admissions"] += forced[target].bit_count()
            counts["strict_reachable_with_extras_allowed"] += target in forced
            counts["strict_any_gain_in_class"] += max(gain[s] for s in forced.values()) > 0
            counts["strict_realizable_by_mask"] += (
                not ({group[i], group[j]} & {group[k] for k in active if k not in (i,j)}))
    counts["boards_strict"] += strict
    counts["boards_positive"] += positive
    counts["boards_negative"] += negative


def game(root, name, manifest):
    def get(f):
        return checked(root / "evidence" / f, manifest["./evidence/" + f])
    diag = json.loads(get("summary.json"))["cells"][name + "_7000"]["diagnostic"]
    c, fits = Counter(), []
    for seed in range(291201, 291209):
        lines = gzip.decompress(get(f"{name}-{seed}-reference.jsonl.gz")).splitlines()
        assert len(lines) == 128
        block = Counter()
        for line in lines:
            board(json.loads(line)["v"], c, block)
        fits.append(block["strict"])
    for key in ("positions", "eligible", "direct_regret", "all_nominees_regret"):
        assert math.isclose(c[key], diag[key], abs_tol=1e-10, rel_tol=0)
    assert c["replies"] == diag["all_replies"]
    assert c["strict"] == c["boards_strict"] == c["strict_min_pair"]
    assert c["pairs"] == c["positive"] + c["neutral"] + c["negative"]
    for key in ("strict", "strict_total_gain", "strict_over_tol", "strict_clear_winner",
                "strict_equal_both_single", "strict_reachable_with_extras_allowed",
                "strict_any_gain_in_class", "strict_realizable_by_mask"):
        c[key] += 0
    return dict(counts=dict(c), strict_by_evaluator=fits)


def ring(az):
    d = json.loads(checked(az, RING))
    n = len(d["trials"]) * d["ntest"]
    totals = d["totals"]
    assert n == 4096 and totals["fixed"]["wide"] == 0 and totals["wide"]["wide"] == n
    assert d["paired"]["helped"] - d["paired"]["harmed"] == (
        totals["roles"]["wins"] - totals["summary"]["wins"])
    return dict(tests=n, attainable=d["paired"]["attainable"], role_gain_wins=(
        totals["roles"]["wins"] - totals["summary"]["wins"]),
        intervention="one binary root choice",
        paired_reply_gain="not identifiable from this archive")


def main(quartz, az):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    root = quartz / "tools/access"
    manifest = {path: digest for digest, path in
                (s.split() for s in checked(root/"SHA256SUMS", MANIFEST).decode().splitlines())}
    return {"quartz_commit":QCOMMIT, "manifest":MANIFEST, "az_sha256":RING,
            "finite":finite(), "ring":ring(az),
            **{n:game(root,n,manifest) for n in ["g15","o8"]}}


if __name__ == "__main__":
    print(json.dumps(main(*map(Path,sys.argv[1:])), indent=2, sort_keys=True, allow_nan=False))
