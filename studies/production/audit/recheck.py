#!/usr/bin/env python3
"""Independent recomputation of the CLIPR-Net 1.0.0 release numbers (audit node P10).

    python recheck.py KIT_DIR > recheck.json

Inputs, all under KIT_DIR: records/ (the raw records) and design.json (registered
contrasts and release rule).  From the released package in package/ it imports, as
definitions only, clipr_net.world (world, schedule, constants) and clipr_net.decision
(constants) for the simulator and, last of all and only to cross-check the tic-tac-toe
rules written here, clipr_net.games (MNK).  Importing clipr_net.games also imports
clipr_net.contract, from which it takes ContractError; nothing of it is used here.
KIT_DIR/sealed is never opened.

Scoring, statistics, rule checking and the game solver are written here; SciPy supplies
the t, chi-square and normal distributions.  Nothing is rounded.  The output is one JSON
object; undefined numbers are null.  The registered constants (seed ranges, target, cap,
updates per fit, policies, and the numbers that PROTOCOL.md quotes) are copied below
from PROTOCOL.md, with the section they come from.
"""

import hashlib
import json
import lzma
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import scipy
from scipy import stats

KIT = sys.argv[1].rstrip("/")
sys.path.insert(0, KIT + "/package")
from clipr_net import decision as cube  # noqa: E402  constants of the six-bit cube
from clipr_net import world as sim  # noqa: E402  the simulator: world(), schedule(), constants

BLOCKS, TICKS, PROBES, ARMS, CONTEXTS = sim.B, sim.T, sim.n, cube.ARMS, cube.N
READS = BLOCKS * TICKS  # reads of one stream
UNIT = 20  # expected hits are summed in integer units of 1/20
CHARGE = 0.25  # exploration charge that the score subtracts, in points
assert (BLOCKS, TICKS, PROBES, ARMS, CONTEXTS, READS) == (16, 4096, 128, 4, 64, 65536)

# ---- registered constants, copied from PROTOCOL.md
STREAM_FILES = {  # file -> (design, first seed, last seed); "Data separation"
    "confirm_fixed": ("fixed", 9001, 9128),
    "confirm_capped": ("capped", 9001, 9128),
    "pilot_fixed": ("fixed", 8601, 8632),
    "pilot_capped": ("capped", 8601, 8632),
}
DEVELOPMENT_SEEDS = {1700, 8150, *range(8201, 8509), 8701, 8702, 8611}  # "Data separation"
TARGET, CAP = 0.8, 0.85  # "Fixed parameters": CPU seconds per stream, capped design
UPDATES_PER_FIT = 12  # "Fixed parameters": fixed design
POLICIES = {  # "Designs and controls"; direct3 belongs to the fixed design only
    "fixed": ("direct", "direct3", "cv", "proxy", "always", "random",
              "fresh", "ttl", "forever", "reuse", "licensed", "guard"),
    "capped": ("direct", "cv", "proxy", "always", "random",
               "fresh", "ttl", "forever", "reuse", "licensed", "guard"),
}
RELATIONAL = ("direct", "guard", "direct3")  # "--streams registered": these also with style full
KINDS = ("mixed", "mux")  # tasks of a contrast that names none (audit README)
DESIGNS = ("fixed", "capped")  # designs of a contrast that names none (audit README)
REUSE_POLICIES = ("fresh", "ttl", "forever", "reuse", "licensed", "guard", "random", "proxy", "always")

NOTES = [
    "Scores: 100 * credited hits / 65536 - 0.25; a capped block whose done exceeds the file's cap is credited 0 (realized and expected).",
    "Expected hits are summed as integers 20 * p (units of 1/20); realized hits use the simulator's float p and u < p.",
    "Gate means per stream count 0 for a stream without gate diagnostics; gate_rows tells whether anything was recorded.",
    "Holm: one family per file = every applicable secondary row with a defined p (both tasks); also given: per task (holm_within_task) and with undefined p entered as 1 (holm_undefined_as_1).",
    "Sample size: chi2_0.025(31) is read as the lower 2.5 % quantile (the reading that makes SD * sqrt(31 / chi2) an upper limit).",
    "Cost study: every infer configuration except direct-model is checked as a selection; dense is the all-rows selection.",
    "Quartz games: game i is read as opening i // 2, side i % 2 (opening-major, as in the search study); the side-major reading is also replayed.",
]


# --------------------------------------------------------------------------- helpers


def plain(obj):
    """JSON-ready copy: numpy scalars become Python numbers, non-finite floats null."""
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return plain(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def mean(values):
    values = [float(v) for v in values]
    return math.fsum(values) / len(values) if values else None


def describe(values):
    """n, mean, sample SD (divisor n - 1) and the 95 % t interval of the mean."""
    x = [float(v) for v in values]
    n = len(x)
    m = math.fsum(x) / n
    out = {"n": n, "mean": m, "sd": None, "ci_lo": None, "ci_hi": None}
    if n > 1:
        sd = math.sqrt(math.fsum((v - m) ** 2 for v in x) / (n - 1))
        half = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
        out.update(sd=sd, ci_lo=m - half, ci_hi=m + half)
    return out


def t_test(differences):
    """Paired t test of the mean difference: t, one-sided p for 'mean > 0', two-sided p."""
    out = describe(differences)
    n, m, sd = out["n"], out["mean"], out["sd"]
    out.update(t=None, p_greater=None, p_two_sided=None)
    if sd:  # undefined without variance
        t = m / (sd / math.sqrt(n))
        out.update(t=t, p_greater=float(stats.t.sf(t, n - 1)),
                   p_two_sided=float(2 * stats.t.sf(abs(t), n - 1)))
    return out


def holm(pvalues):
    """Holm step-down adjusted p-values, in the order given."""
    m = len(pvalues)
    adjusted, running = [None] * m, 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: pvalues[i])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def label(key):
    return "/".join(key)


# --------------------------------------------------------------------------- the stream study (P6)


def load_streams(path):
    """Metadata (line 1) and the streams (one per further line) of a record file."""
    with lzma.open(path, "rt") as f:
        meta = json.loads(f.readline())
        streams = [json.loads(line) for line in f if line.strip()]
    return meta, streams


def registered_cells(name, design):
    """The (kind, policy, style) cells that PROTOCOL.md says the file holds."""
    if name.startswith("confirm"):  # "--streams registered"
        pairs = [(p, "mlp") for p in POLICIES[design]]
        pairs += [(p, "full") for p in RELATIONAL if p in POLICIES[design]]
    else:  # pilot: "every policy, both styles, both designs"
        pairs = [(p, style) for p in POLICIES[design] for style in ("mlp", "full")]
    return {(kind, p, style) for kind in KINDS for p, style in pairs}


def tape(seed):
    """Context, uniform and probed action (0 = none) of every tick of the 16 blocks of a seed."""
    x = np.empty((BLOCKS, TICKS), dtype=np.int64)
    u = np.empty((BLOCKS, TICKS), dtype=float)
    probe = np.zeros((BLOCKS, TICKS), dtype=np.int64)
    for b in range(BLOCKS):
        x[b], u[b], slots = sim.schedule(seed, PROBES, b)
        assert slots.shape == (ARMS, PROBES) and np.unique(slots).size == slots.size
        for arm in range(ARMS):
            probe[b, slots[arm]] = arm + 1  # row a of the slots probes action a + 1
    return x, u, probe


def replay(tables, x, u, probe, p, p20, cuts):
    """Realized hits and 20 x expected hits of every block of the streams of one world.

    tables[stream, block, context] is the committed action, p[phase, action, context] the
    success probability and p20 the same in integer units of 1/20.
    """
    tick = np.arange(READS).reshape(BLOCKS, TICKS)  # global tick = b * 4096 + t
    phase = sum((tick >= cut).astype(np.int64) for cut in cuts)  # entries of cuts <= tick
    action = tables[:, np.arange(BLOCKS)[:, None], x]  # the block's table at the tick's context
    action = np.where(probe > 0, probe, action)  # a probe slot plays the probed action
    realized = (u < p[phase, action, x]).sum(axis=2)
    expected20 = p20[phase, action, x].sum(axis=2)
    return realized, expected20


def replay_tick_by_tick(stream):
    """The same rule written out tick by tick in plain Python: a cross-check of replay()."""
    p, cuts = sim.world(stream["seed"], stream["kind"])
    p = np.asarray(p, dtype=float).tolist()
    out = []
    for b, row in enumerate(stream["rows"]):
        table = bytes.fromhex(row["table"])
        x, u, slots = sim.schedule(stream["seed"], PROBES, b)
        x, u = x.tolist(), u.tolist()
        probed = {t: arm + 1 for arm in range(ARMS) for t in slots[arm].tolist()}
        hits = expected20 = 0
        for t in range(TICKS):
            phase = sum(1 for cut in cuts if cut <= b * TICKS + t)
            action = probed.get(t, table[x[t]])
            chance = p[phase][action][x[t]]
            hits += u[t] < chance
            expected20 += round(UNIT * chance)
        out.append([hits, expected20])
    return out


def gate_rows(stream):
    return [row["gate"] for row in stream["rows"] if row.get("gate") is not None]


def gate_sum(stream, field):
    """Sum of one gate diagnostic over the blocks of a stream (0 if none was recorded)."""
    return sum(g.get(field, 0) for g in gate_rows(stream))


def withdrawn(stream):
    return any(g.get("withdrawn") is True or g.get("state") == "withdrawn" for g in gate_rows(stream))


def paid_calls(group):
    """Paid calls per stream and the share of requests served from store, for some streams."""
    rows = [g for s in group for g in gate_rows(s)]
    out = {"streams": len(group), "gate_rows": len(rows)}
    if not rows:
        return out  # these streams carry no gate diagnostics: nothing to count
    calls = [gate_sum(s, "calls") for s in group]
    hits = [gate_sum(s, "hits") for s in group]
    requests = [gate_sum(s, "requests") for s in group]
    out.update(
        calls_mean=mean(calls),
        hits_mean=mean(hits),
        requests_mean=mean(requests),
        calls_total=sum(calls),
        hits_total=sum(hits),
        requests_total=sum(requests),
        share_from_store=sum(hits) / sum(requests) if sum(requests) else None,
        share_from_store_mean_over_streams=mean(h / r for h, r in zip(hits, requests) if r),
        streams_with_any_store_hit=sum(h > 0 for h in hits),
        rows_where_requests_differ_from_calls_plus_hits=sum(
            g["requests"] != g["calls"] + g["hits"] for g in rows),
    )
    return out


def request_volume(streams):
    """Per block: does `random` pay for as many contexts as each gate of the same seed, task, style?"""
    by = {(s["seed"], s["kind"], s["style"], s["policy"]): s for s in streams}
    out = {}
    for other in ("fresh", "ttl", "forever", "reuse", "licensed", "guard", "proxy"):
        blocks = same_calls = same_requests = 0
        for (seed, kind, style, policy), s in by.items():
            if policy != "random" or (seed, kind, style, other) not in by:
                continue
            for mine, theirs in zip(s["rows"], by[(seed, kind, style, other)]["rows"]):
                if mine.get("gate") is not None and theirs.get("gate") is not None:
                    blocks += 1
                    same_calls += mine["gate"]["calls"] == theirs["gate"]["calls"]
                    same_requests += mine["gate"]["requests"] == theirs["gate"]["requests"]
        out[other] = {"blocks": blocks, "random_calls_equal": same_calls,
                      "random_requests_equal": same_requests}
    return out


def stream_study(name, contrasts):
    """Everything the audit README asks of one stream record file."""
    design, first, last = STREAM_FILES[name]
    capped = design == "capped"
    wanted = set(range(first, last + 1))
    meta, streams = load_streams(f"{KIT}/records/{name}.xz")
    out = {"meta": meta, "registered": {"design": design, "seeds": [first, last]}}
    out["meta_check"] = {
        "design_as_registered": meta.get("design") == design,
        "seeds_as_registered": meta.get("seeds") == [first, last],
        "target_is_protocol_target": meta.get("target") == TARGET,
        "cap_is_protocol_cap": meta.get("cap") == CAP,
        "steps_is_12_if_fixed": (meta.get("steps") == UPDATES_PER_FIT) if not capped else None,
        "keys_missing": sorted(set("design steps target cap seeds kinds styles policies workers "
                                   "pinned protocol streams format".split()) - set(meta)),
    }

    # ---- 1. counts
    cells = defaultdict(list)  # (kind, policy, style) -> indices of its streams, by seed
    for i, s in enumerate(streams):
        cells[(s["kind"], s["policy"], s["style"])].append(i)
    for members in cells.values():
        members.sort(key=lambda i: streams[i]["seed"])
    cells = dict(sorted(cells.items()))
    expected_cells = registered_cells(name, design)
    seeds_of = {key: Counter(streams[i]["seed"] for i in members) for key, members in cells.items()}
    repeated = Counter((s["seed"], s["kind"], s["policy"], s["style"]) for s in streams)
    block0 = [i for i, s in enumerate(streams) if any(bytes.fromhex(s["rows"][0]["table"]))]
    out["counts"] = {
        "streams": len(streams),
        "cells": len(cells),
        "cells_registered": len(expected_cells),
        "cells_missing": sorted(label(k) for k in expected_cells - set(cells)),
        "cells_not_registered": sorted(label(k) for k in set(cells) - expected_cells),
        "distinct_seeds": len({s["seed"] for s in streams}),
        "seed_min": min(s["seed"] for s in streams),
        "seed_max": max(s["seed"] for s in streams),
        "duplicates": sum(c - 1 for c in repeated.values()),
        "duplicated_streams": sorted(list(k) for k, c in repeated.items() if c > 1),
        "streams_per_cell": {label(k): len(v) for k, v in cells.items()},
        "seeds_per_cell": {label(k): len(v) for k, v in seeds_of.items()},
        "missing_seeds": {label(k): sorted(wanted - set(v)) for k, v in seeds_of.items() if wanted - set(v)},
        "seeds_outside_registered_range": sorted({s["seed"] for s in streams} - wanted),
        "development_seeds_present": sorted({s["seed"] for s in streams} & DEVELOPMENT_SEEDS),
        "cells_with_exactly_the_registered_seeds": sum(set(v) == wanted and max(v.values()) == 1
                                                       for v in seeds_of.values()),
        "streams_without_16_rows": sum(len(s["rows"]) != BLOCKS for s in streams),
        "tables_malformed": sum(len(row["table"]) != 2 * CONTEXTS or max(bytes.fromhex(row["table"])) > ARMS
                                for s in streams for row in s["rows"]),
        "block0_tables_not_all_zero": len(block0),
        "block0_tables_not_all_zero_streams": [[streams[i][k] for k in ("seed", "kind", "policy", "style")]
                                               for i in block0],
    }
    assert out["counts"]["streams_without_16_rows"] == 0, "a stream without 16 blocks: replay not defined"

    # ---- replay of every block: realized hits, and expected hits in exact integers
    tables = np.array([[list(bytes.fromhex(row["table"])) for row in s["rows"]] for s in streams],
                      dtype=np.int64)
    recorded = np.array([[row["hits"] for row in s["rows"]] for s in streams], dtype=np.int64)
    realized = np.zeros_like(recorded)
    expected20 = np.zeros_like(recorded)
    worlds = defaultdict(list)  # (seed, kind) -> indices of the streams of that world
    for i, s in enumerate(streams):
        worlds[(s["seed"], s["kind"])].append(i)
    deviation, levels = 0.0, set()
    for seed in sorted({seed for seed, _ in worlds}):
        seed_tape = tape(seed)  # shared by every stream of the seed
        for kind in sorted(k for s, k in worlds if s == seed):
            members = worlds[(seed, kind)]
            p, cuts = sim.world(seed, kind)
            p = np.asarray(p, dtype=float)
            p20 = np.rint(UNIT * p).astype(np.int64)
            deviation = max(deviation, float(np.abs(UNIT * p - p20).max()))
            levels |= set(p20.ravel().tolist())
            realized[members], expected20[members] = replay(tables[members], *seed_tape, p, p20, cuts)
    wrong = np.argwhere(realized != recorded)
    # tick-by-tick cross-check: every stream of the first registered seed (one per cell)
    slow = [i for i, s in enumerate(streams) if s["seed"] == first]
    slow_disagree = [i for i in slow
                     if replay_tick_by_tick(streams[i]) != np.stack([realized[i], expected20[i]], 1).tolist()]

    # ---- credit: a block committed after the cap earns nothing (capped design only)
    if capped:
        done = np.array([[row["done"] for row in s["rows"]] for s in streams], dtype=float)
        late = done > meta["cap"]
    else:
        done = None
        late = np.zeros(recorded.shape, dtype=bool)
    credited20 = np.where(late, 0, expected20).sum(axis=1)  # exact integers: 20 x credited expected hits
    credited_hits = np.where(late, 0, realized).sum(axis=1)
    expected_score = 100.0 * credited20 / (UNIT * READS) - CHARGE
    realized_score = 100.0 * credited_hits / READS - CHARGE
    out["replay"] = {
        "blocks_checked": int(recorded.size),
        "blocks_with_other_hits_than_recorded": int(len(wrong)),
        "mismatches": [{"seed": streams[i]["seed"], "kind": streams[i]["kind"], "policy": streams[i]["policy"],
                        "style": streams[i]["style"], "block": int(b), "recorded": int(recorded[i, b]),
                        "replayed": int(realized[i, b])} for i, b in wrong],
        "every_20p_is_an_integer": deviation < 1e-9,
        "largest_distance_of_20p_from_an_integer": deviation,
        "values_of_20p": sorted(levels),
        "tick_by_tick_streams": len(slow),
        "tick_by_tick_disagreements": len(slow_disagree),
        "late_blocks": int(late.sum()),
        "late": [{"seed": streams[i]["seed"], "kind": streams[i]["kind"], "policy": streams[i]["policy"],
                  "style": streams[i]["style"], "block": int(b), "done": streams[i]["rows"][b]["done"],
                  "realized_hits_not_credited": int(realized[i, b]),
                  "expected20_not_credited": int(expected20[i, b])} for i, b in np.argwhere(late)],
    }

    # ---- 2. cells
    table = {}
    for key, members in cells.items():
        group = [streams[i] for i in members]
        e, r = describe(expected_score[members]), describe(realized_score[members])
        table[label(key)] = {
            "n": len(members),
            "seeds": len(seeds_of[key]),
            "expected_mean": e["mean"], "expected_sd": e["sd"],
            "expected_ci_lo": e["ci_lo"], "expected_ci_hi": e["ci_hi"],
            "realized_mean": r["mean"], "realized_sd": r["sd"],
            "realized_ci_lo": r["ci_lo"], "realized_ci_hi": r["ci_hi"],
            "expected20_sum": int(credited20[members].sum()),
            "realized_hits_sum": int(credited_hits[members].sum()),
            "seconds_mean": mean(s["seconds"] for s in group),
            "steps_mean": mean(sum(row["steps"] for row in s["rows"]) for s in group),
            "fits_mean": mean(sum(row["fits"] for row in s["rows"]) for s in group),
            "late_blocks": int(late[members].sum()),
            "expected_mean_without_credit_rule": mean(100.0 * expected20[i].sum() / (UNIT * READS) - CHARGE
                                                      for i in members) if late[members].any() else None,
            "gate_rows": sum(len(gate_rows(s)) for s in group),
            "gate_calls_mean": mean(gate_sum(s, "calls") for s in group),
            "gate_hits_mean": mean(gate_sum(s, "hits") for s in group),
            "gate_requests_mean": mean(gate_sum(s, "requests") for s in group),
            "gate_withdrawn_streams": sum(withdrawn(s) for s in group),
        }
    out["cells"] = table

    # both tasks together, one number per seed: the mean of its two expected scores
    both = {}
    for policy, style in sorted({key[1:] for key in cells}):
        per_seed = defaultdict(list)
        for kind in KINDS:
            for i in cells.get((kind, policy, style), []):
                per_seed[streams[i]["seed"]].append(float(expected_score[i]))
        if per_seed and all(len(v) == len(KINDS) for v in per_seed.values()):
            both[f"{policy}/{style}"] = describe([mean(v) for _, v in sorted(per_seed.items())])
    out["both_tasks"] = both
    out["ranking"] = {kind: sorted(([k.split("/", 1)[1], c["expected_mean"]] for k, c in table.items()
                                    if k.startswith(kind + "/")), key=lambda item: -item[1]) for kind in KINDS}
    out["ranking"]["both"] = sorted(([k, v["mean"]] for k, v in both.items()), key=lambda item: -item[1])

    # ---- 3. registered contrasts, paired by seed, a - b in expected points
    rows = []
    for c in contrasts:
        if design not in c.get("designs", DESIGNS):
            continue
        for kind in c.get("kinds", KINDS):
            a = {streams[i]["seed"]: int(credited20[i]) for i in cells.get((kind, *c["a"]), [])}
            b = {streams[i]["seed"]: int(credited20[i]) for i in cells.get((kind, *c["b"]), [])}
            paired = sorted(set(a) & set(b))
            row = {"name": c["name"], "family": c["family"], "kind": kind,
                   "a": label(c["a"]), "b": label(c["b"]), "seeds_not_paired": len(set(a) ^ set(b))}
            if len(paired) > 1:
                d20 = [a[seed] - b[seed] for seed in paired]  # exact integer differences, 1/20 hit
                row.update(t_test([100.0 * d / (UNIT * READS) for d in d20]))
                row.update(wins=sum(d > 0 for d in d20), ties=sum(d == 0 for d in d20),
                           losses=sum(d < 0 for d in d20))
                row["equivalent_within_0.25"] = bool(-CHARGE < row["ci_lo"] and row["ci_hi"] < CHARGE)
            rows.append(row)
    secondary = [r for r in rows if r["family"] == "secondary" and r.get("p_two_sided") is not None]
    for r, adjusted in zip(secondary, holm([r["p_two_sided"] for r in secondary])):
        r["holm"] = adjusted
    for kind in KINDS:
        family = [r for r in secondary if r["kind"] == kind]
        for r, adjusted in zip(family, holm([r["p_two_sided"] for r in family])):
            r["holm_within_task"] = adjusted
    # other reading: a row without variance (t undefined) enters the family with p = 1
    family = [r for r in rows if r["family"] == "secondary"]
    for r, adjusted in zip(family, holm([1.0 if r.get("p_two_sided") is None else r["p_two_sided"]
                                         for r in family])):
        r["holm_undefined_as_1"] = adjusted
    out["contrasts"] = rows
    out["holm_family_size"] = len(secondary)
    out["secondary_rows_without_p"] = sum(r["family"] == "secondary" and r.get("p_two_sided") is None
                                          for r in rows)

    # ---- 6. what the records show about the protocol
    seconds = np.array([s["seconds"] for s in streams], dtype=float)
    comply = {
        "protocol": meta.get("protocol"),
        "seeds_are_exactly_the_registered_range": all(set(v) == wanted for v in seeds_of.values())
        and out["counts"]["duplicates"] == 0,
        "seconds_min": float(seconds.min()), "seconds_mean": mean(seconds), "seconds_max": float(seconds.max()),
        "last_block_with_updates_or_fits": sum(s["rows"][-1]["steps"] != 0 or s["rows"][-1]["fits"] != 0
                                               for s in streams),
    }
    if capped:
        target, cap = meta["target"], meta["cap"]
        last_done = done[:, -1]
        comply.update(
            streams_seconds_over_target=int((seconds > target).sum()),
            streams_seconds_over_cap=int((seconds > cap).sum()),
            blocks_done_over_target=int((done > target).sum()),
            blocks_done_over_cap=int((done > cap).sum()),
            blocks_done_equal_to_cap=int((done == cap).sum()),
            streams_with_a_late_block=int(late.any(axis=1).sum()),
            done_max=float(done.max()),
            done_strictly_increasing_in_every_stream=bool((np.diff(done, axis=1) > 0).all()),
            streams_seconds_below_last_done=int((seconds < last_done).sum()),
            largest_excess_of_last_done_over_seconds=float((last_done - seconds).max()),
        )
    else:
        patterns = defaultdict(Counter)  # policy/style -> (updates, fits) of the blocks before the last
        for s in streams:
            for row in s["rows"][:-1]:
                patterns[f"{s['policy']}/{s['style']}"][(row["steps"], row["fits"])] += 1
        rule = {"cv": (3 * UPDATES_PER_FIT, 3), "direct3": (3 * UPDATES_PER_FIT, 1)}  # the two named exceptions
        comply["updates_and_fits_per_block"] = {
            key: [{"updates": u, "fits": f, "blocks": n} for (u, f), n in sorted(c.items())]
            for key, c in sorted(patterns.items())}
        comply["single_fit_blocks_not_12_updates_1_fit"] = sum(
            n for key, c in patterns.items() if key.split("/")[0] not in rule
            for pattern, n in c.items() if pattern != (UPDATES_PER_FIT, 1))
        comply["cv_blocks_not_3_fits_of_12_updates"] = sum(
            n for key, c in patterns.items() if key.startswith("cv/") for pattern, n in c.items()
            if pattern != rule["cv"])
        comply["direct3_blocks_not_36_updates_1_fit"] = sum(
            n for key, c in patterns.items() if key.startswith("direct3/") for pattern, n in c.items()
            if pattern != rule["direct3"])
    out["compliance"] = comply

    # ---- 7. paid calls and reuse
    reuse = {}
    for policy in REUSE_POLICIES:
        group = [s for s in streams if s["policy"] == policy]
        entry = paid_calls(group)
        entry["by_style"] = {style: paid_calls([s for s in group if s["style"] == style])
                             for style in sorted({s["style"] for s in group})}
        entry["by_style_and_kind"] = {f"{style}/{kind}": paid_calls([s for s in group if s["style"] == style
                                                                    and s["kind"] == kind])
                                      for style in sorted({s["style"] for s in group}) for kind in KINDS}
        reuse[policy] = entry
    out["reuse"] = reuse
    out["request_volume_of_random"] = request_volume(streams)
    return out, {s["seed"] for s in streams}, expected_score, streams


def release_rule(study, rule):
    """PROTOCOL.md "Release rule" and design.json "decision", applied to the confirmatory capped file."""
    find = lambda name, kind: next(r for r in study["contrasts"] if (r["name"], r["kind"]) == (name, kind))
    primary, safety = find(*rule["primary"]), find(*rule["safety"])
    rejects = primary["p_greater"] < rule["alpha"]
    safe = safety["ci_lo"] > -rule["margin"]
    gate = bool(rejects and safe)
    fallback = {}  # style -> mean expected score of its direct table over both tasks (all streams)
    for key, cell in study["cells"].items():
        kind, policy, style = key.split("/")
        if policy == rule["fallback"] and kind in KINDS:
            fallback.setdefault(style, []).append(cell)
    fallback = {style: 100.0 * sum(c["expected20_sum"] for c in group) / sum(c["n"] for c in group)
                / (UNIT * READS) - CHARGE for style, group in fallback.items()}
    return {
        "applied_to": {"design": study["registered"]["design"], "seeds": study["registered"]["seeds"]},
        "rule_says": {"design": rule["design"], "seeds": rule["seeds"]},
        "primary": {k: primary.get(k) for k in ("name", "kind", "a", "b", "n", "mean", "sd", "ci_lo", "ci_hi",
                                                "t", "p_greater", "p_two_sided", "wins", "ties")},
        "primary_rejects_at_one_sided_alpha": bool(rejects),
        "safety": {k: safety.get(k) for k in ("name", "kind", "a", "b", "n", "mean", "sd", "ci_lo", "ci_hi",
                                              "t", "p_two_sided", "holm", "wins", "ties")},
        "safety_lower_limit_above_minus_margin": bool(safe),
        "gate_is_default": gate,
        "direct_table_mean_over_both_tasks": fallback,
        "default_policy": rule["candidate"][0] if gate else rule["fallback"],
        "default_style": rule["candidate"][1] if gate else max(fallback, key=fallback.get),
    }


def planning(study, rule, scores, streams):
    """PROTOCOL.md "Sample size", recomputed from the pilot capped file."""
    find = lambda name, kind: next(r for r in study["contrasts"] if (r["name"], r["kind"]) == (name, kind))
    primary, safety = find(*rule["primary"]), find(*rule["safety"])
    lower = lambda n: float(stats.chi2.ppf(0.025, n - 1))
    upper = lambda r: r["sd"] * math.sqrt((r["n"] - 1) / lower(r["n"]))
    z = float(stats.norm.ppf(0.95) + stats.norm.ppf(0.99))
    needed = (z * upper(primary) / abs(primary["mean"])) ** 2
    needed_quoted_inputs = (z * 0.138307 / 0.04998) ** 2  # the protocol's rounded inputs
    # sensitivity: the same without seed 8611, which PROTOCOL.md also lists as a development seed
    index = {(s["seed"], s["kind"], s["policy"], s["style"]): i for i, s in enumerate(streams)}
    seeds = sorted({s["seed"] for s in streams if s["seed"] != 8611})
    d = [scores[index[(seed, "mixed", "guard", "mlp")]] - scores[index[(seed, "mixed", "proxy", "mlp")]]
         for seed in seeds]
    without = describe(d)
    without_upper = without["sd"] * math.sqrt((without["n"] - 1) / lower(without["n"]))
    return {
        "pilot_n": primary["n"],
        "pilot_mean": primary["mean"],
        "pilot_sd": primary["sd"],
        "chi2_lower_0.025": lower(primary["n"]),
        "chi2_upper_0.025": float(stats.chi2.ppf(0.975, primary["n"] - 1)),
        "sd_upper_95": upper(primary),
        "sd_with_other_chi2_reading": primary["sd"] * math.sqrt((primary["n"] - 1)
                                                                / float(stats.chi2.ppf(0.975, primary["n"] - 1))),
        "z_0.95_plus_z_0.99": z,
        "n_needed": needed,
        "n_needed_from_quoted_inputs": needed_quoted_inputs,
        "smallest_multiple_of_32": 32 * math.ceil(needed / 32),
        "n_128_follows": 32 * math.ceil(needed / 32) == 128,
        "safety_pilot_mean": safety["mean"],
        "safety_pilot_sd": safety["sd"],
        "safety_sd_upper_95": upper(safety),
        "safety_half_width_n128_upper_sd": float(stats.t.ppf(0.975, 127)) * upper(safety) / math.sqrt(128),
        "safety_half_width_n128_pilot_sd": float(stats.t.ppf(0.975, 127)) * safety["sd"] / math.sqrt(128),
        "without_seed_8611": {"n": without["n"], "mean": without["mean"], "sd": without["sd"],
                              "sd_upper_95": without_upper,
                              "n_needed": (z * without_upper / abs(without["mean"])) ** 2},
    }


def protocol_statements(pilot, plan):
    """Numbers that PROTOCOL.md quotes about the pilot (capped design, mixed), next to the recomputation."""
    cell = lambda key: pilot["cells"][key]["expected_mean"]
    find = lambda name, kind: next(r for r in pilot["contrasts"] if (r["name"], r["kind"]) == (name, kind))
    quoted = [  # (statement, quoted value, decimals quoted, recomputed)
        ("Candidate: pilot mean guard/mlp 70.416", 70.416, 3, cell("mixed/guard/mlp")),
        ("Candidate: pilot mean licensed/mlp 70.401", 70.401, 3, cell("mixed/licensed/mlp")),
        ("Control: pilot mean proxy/mlp 70.466", 70.466, 3, cell("mixed/proxy/mlp")),
        ("Control: pilot mean direct/mlp 69.064", 69.064, 3, cell("mixed/direct/mlp")),
        ("Control: pilot mean always/mlp 68.797", 68.797, 3, cell("mixed/always/mlp")),
        ("Pilot value of the primary contrast -0.050", -0.050, 3, plan["pilot_mean"]),
        ("SD of the paired difference 0.104", 0.104, 3, plan["pilot_sd"]),
        ("n = 32", 32, 0, plan["pilot_n"]),
        ("Pilot SD of the primary difference 0.104031", 0.104031, 6, plan["pilot_sd"]),
        ("Its upper 95 % confidence limit 0.138307", 0.138307, 6, plan["sd_upper_95"]),
        ("true difference as large as the pilot's, 0.04998", 0.04998, 5, abs(plan["pilot_mean"])),
        ("n >= ... = 120.8", 120.8, 1, plan["n_needed"]),
        ("smallest multiple of 32 is n = 128", 128, 0, plan["smallest_multiple_of_32"]),
        ("pilot SD of the safety contrast 0.458", 0.458, 3, plan["safety_pilot_sd"]),
        ("upper limit 0.609", 0.609, 3, plan["safety_sd_upper_95"]),
        ("half-width of about 0.11 points", 0.11, 2, plan["safety_half_width_n128_upper_sd"]),
    ]
    numbers = [{"statement": text, "quoted": value, "recomputed": mine, "difference": mine - value,
                "agrees_to_the_quoted_decimals": abs(mine - value) <= 0.5 * 10.0 ** -decimals * (1 + 1e-9)}
               for text, value, decimals, mine in quoted]
    mixed = {k.split("/", 1)[1]: c["expected_mean"] for k, c in pilot["cells"].items() if k.startswith("mixed/")}
    orderings = {
        "guard_mlp_above_licensed_mlp_on_mixed": mixed["guard/mlp"] > mixed["licensed/mlp"],
        "relational_lower_than_mlp_on_mixed": {p: mixed[p + "/full"] < mixed[p + "/mlp"]
                                               for p in ("proxy", "direct", "always")},
        "proxy_mlp_is_highest_of_direct_always_proxy_mlp_on_mixed":
            mixed["proxy/mlp"] > max(mixed["direct/mlp"], mixed["always/mlp"]),
        "proxy_minus_direct_mlp": {kind: find("cheap-score-vs-direct", kind)["mean"] for kind in KINDS},
        "guard_minus_proxy_mlp": {"mixed": find("gate-vs-strongest-simple", "mixed")["mean"],
                                  "mux": find("gate-vs-cheap-score", "mux")["mean"]},
    }
    return {"numbers": numbers, "orderings": orderings}


# --------------------------------------------------------------------------- the cost study (P5)


def cost_study(name):
    """Was the relational branch skipped for the rows that were not selected?"""
    with lzma.open(f"{KIT}/records/{name}.json.xz", "rt") as f:
        data = json.load(f)
    configs, repeated = {}, 0  # (shape, batch, mode, select) -> {phase: row}
    for row in data["rows"]:
        phases = configs.setdefault((row["shape"], row["batch"], row["mode"], row["select"]), {})
        repeated += row["phase"] in phases
        phases[row["phase"]] = row
    infer = {key: phases for key, phases in configs.items() if key[2] == "infer"}

    violations, kinds, checked = [], Counter(), Counter()
    select0_with_relate = certified_all = certified_n = 0
    direct_model_phases = Counter()
    for (shape, batch, mode, select), phases in sorted(infer.items(), key=lambda kv: str(kv[0])):
        if select == "direct-model":  # the direct network alone: no branch at all
            direct_model_phases[tuple(sorted(phases))] += 1
            continue
        where = {"shape": shape, "batch": batch, "select": select}
        flag = lambda problem, **more: violations.append({**where, "problem": problem, **more})
        values = {row.get("selected") for row in phases.values() if "selected" in row}
        if len(values) != 1 or "total" not in phases or "selected" not in phases["total"]:
            flag("selected missing or not the same in every phase", values=sorted(map(str, values)))
            continue
        k = phases["total"]["selected"]
        partial = 0 < k < batch
        kinds["none selected" if k == 0 else "partial" if partial else "all selected"] += 1
        checked[select] += 1
        relate = phases.get("relate")
        if select == "0":
            select0_with_relate += relate is not None
        if select == "certified":
            certified_n += 1
            certified_all += k == batch
        if k == 0 and relate is not None:
            flag("relate phase although nothing is selected", rows=relate["rows"])
        if k > 0 and relate is None:
            flag("no relate phase although rows are selected", selected=k)
        if relate is not None and relate["rows"] != relate["calls"] * k:
            flag("relate rows differ from calls * selected", rows=relate["rows"], calls=relate["calls"], selected=k)
        for phase in ("gather", "scatter"):
            if (phase in phases) != partial:
                flag(f"{phase} {'present' if phase in phases else 'absent'} with partial = {partial}", selected=k)
            elif partial and phases[phase]["rows"] != phases[phase]["calls"] * k:
                flag(f"{phase} rows differ from calls * selected", rows=phases[phase]["rows"], selected=k)
        if phases["total"]["rows"] != phases["total"]["calls"] * batch:
            flag("total rows differ from calls * batch", rows=phases["total"]["rows"])
        if select == "dense" and k != batch:
            flag("dense does not select the whole batch", selected=k)
        try:
            fraction = float(select)
        except ValueError:
            fraction = None
        if fraction is not None and k != fraction * batch:
            flag("selected differs from fraction * batch", selected=k)

    timing, slower, slower_any = [], [], []
    for shape, batch in sorted({key[:2] for key in infer}, key=lambda k: (str(k[0]), k[1])):
        total = {key[3]: phases["total"] for key, phases in infer.items()
                 if key[:2] == (shape, batch) and "total" in phases}
        dense = total.get("dense")
        entry = {"shape": shape, "batch": batch, "dense_p50_ms": dense["p50_ms"] if dense else None, "select": {}}
        for select in sorted(total, key=lambda s: (s not in ("dense",), s)):
            row = total[select]
            k = row.get("selected")
            item = {"selected": k, "partial": k is not None and 0 < k < batch, "p50_ms": row["p50_ms"],
                    "ratio_to_dense": row["p50_ms"] / dense["p50_ms"] if dense else None}
            entry["select"][select] = item
            if dense and select != "dense" and row["p50_ms"] > dense["p50_ms"]:
                record = {"shape": shape, "batch": batch, "select": select, "selected": k,
                          "p50_ms": row["p50_ms"], "dense_p50_ms": dense["p50_ms"],
                          "ratio_to_dense": item["ratio_to_dense"]}
                slower_any.append(record)
                if item["partial"]:
                    slower.append(record)
        timing.append(entry)
    return {
        "meta": data["meta"],
        "rows": len(data["rows"]),
        "configurations": len(configs),
        "configurations_by_mode": dict(Counter(key[2] for key in configs)),
        "phase_rows_repeated": repeated,
        "inference_configurations": len(infer),
        "checked_as_selection": dict(checked),
        "of_which": dict(kinds),
        "violations": violations,
        "select_0_configurations": checked["0"],
        "select_0_configurations_with_relate_phase": select0_with_relate,
        "certified_configurations": certified_n,
        "certified_selecting_the_whole_batch": certified_all,
        "direct_model_phase_sets": {"/".join(k): v for k, v in direct_model_phases.items()},
        "timing": timing,
        "partial_configurations": sum(item["partial"] for e in timing for item in e["select"].values()),
        "partial_slower_than_dense": slower,
        "any_selection_slower_than_dense": slower_any,
    }


# --------------------------------------------------------------------------- tic-tac-toe: rules and solver

LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
EMPTY = (0,) * 9
VALUE = {}  # state -> game-theoretic value for the player to move; ends up with every reachable state


def to_move(state):
    return 1 if state.count(1) == state.count(2) else 2


def winner(state):
    for a, b, c in LINES:
        if state[a] != 0 and state[a] == state[b] == state[c]:
            return state[a]
    return 0


def over(state):
    return winner(state) != 0 or 0 not in state


def put(state, cell):
    cells = list(state)
    cells[cell] = to_move(state)
    return tuple(cells)


def value(state):
    """Exhaustive negamax, memoised: +1 win, 0 draw, -1 loss for the player to move."""
    if state not in VALUE:
        if winner(state):
            VALUE[state] = -1  # the player who moved last completed a line
        elif 0 not in state:
            VALUE[state] = 0
        else:
            VALUE[state] = max(-value(put(state, cell)) for cell in range(9) if state[cell] == 0)
    return VALUE[state]


def sound(state, cell):
    """A move is sound when it keeps the value of the position for the player who moves."""
    return -value(put(state, cell)) == value(state)


def replay_game(start, digits, side):
    """Replay a digit string from `start`; the tested player makes the plies of parity `side`."""
    state = start
    out = {"illegal": 0, "unjudged": 0, "moves": 0, "sound": 0, "other_moves": 0, "other_sound": 0}
    for ply, ch in enumerate(digits):
        if over(state):  # this move and every later one come after the end
            out["illegal"] += len(digits) - ply
            break
        cell = int(ch) if ch.isdigit() else -1
        if not 0 <= cell < 9 or state[cell] != 0:  # occupied or no cell: the rest cannot be judged
            out["illegal"] += 1
            out["unjudged"] += len(digits) - ply - 1
            break
        keeps = sound(state, cell)
        if ply % 2 == side:
            out["moves"] += 1
            out["sound"] += keeps
        else:
            out["other_moves"] += 1
            out["other_sound"] += keeps
        state = put(state, cell)
    tested = to_move(start) if side == 0 else 3 - to_move(start)
    out["ended"] = out["illegal"] == 0 and over(state)
    result = 0 if winner(state) == 0 else (1 if winner(state) == tested else -1)
    start_value = value(start) if side == 0 else -value(start)
    out["result"] = result if out["ended"] else None
    out["start_value"] = start_value
    out["kept"] = bool(out["ended"] and result >= start_value)
    return out


def openings():
    return [put(put(EMPTY, a), b) for a in range(9) for b in range(9) if a != b]


def search_check():
    """Node P7: legality and soundness of the recorded games of the search study."""
    with open(f"{KIT}/records/search_check.raw.json") as f:
        data = json.load(f)
    starts, repeats = openings(), 1 + data["meta"]["random_streams"]  # games per opening and side
    names, rates = {}, {}
    for name, games in data["moves"].items():
        keys = ("games", "illegal_moves", "games_with_illegal_moves", "games_not_ended", "moves", "sound_moves",
                "kept_games", "opponent_moves", "opponent_sound_moves", "won", "drawn", "lost")
        tally = {opponent: Counter(dict.fromkeys(keys, 0)) for opponent in ("optimal", "random", "all")}
        per_opening = {opponent: [[0, 0] for _ in starts] for opponent in tally}  # [sound, moves]
        for i, game in enumerate(games):
            o, rest = divmod(i, 2 * repeats)  # opening, then side, then opponent and repetition
            side, k = divmod(rest, repeats)
            g = replay_game(starts[o], game, side)
            for opponent in ("optimal" if k == 0 else "random", "all"):
                t = tally[opponent]
                t["games"] += 1
                t["illegal_moves"] += g["illegal"]
                t["games_with_illegal_moves"] += g["illegal"] > 0
                t["games_not_ended"] += not g["ended"]
                t["moves"] += g["moves"]
                t["sound_moves"] += g["sound"]
                t["kept_games"] += g["kept"]
                t["opponent_moves"] += g["other_moves"]
                t["opponent_sound_moves"] += g["other_sound"]
                if g["result"] is not None:
                    t[("lost", "drawn", "won")[g["result"] + 1]] += 1
                per_opening[opponent][o][0] += g["sound"]
                per_opening[opponent][o][1] += g["moves"]
        entry = {"games": len(games), "games_expected": len(starts) * 2 * repeats,
                 "tested_moves_stored_in_effort": data["effort"].get(name, {}).get("tested_moves")}
        for opponent, t in tally.items():
            rate = [s / m if m else None for s, m in per_opening[opponent]]
            rates[(name, opponent)] = rate
            d = describe([r for r in rate if r is not None])
            entry[opponent] = {**dict(t), "sound_rate_pooled": t["sound_moves"] / t["moves"] if t["moves"] else None,
                               "openings": d["n"], "openings_without_moves": rate.count(None),
                               "sound_rate_mean_over_openings": d["mean"], "sound_rate_sd": d["sd"],
                               "sound_rate_ci_lo": d["ci_lo"], "sound_rate_ci_hi": d["ci_hi"]}
        entry["tested_moves_equal_effort"] = entry["all"]["moves"] == entry["tested_moves_stored_in_effort"]
        names[name] = entry
    contrasts = []
    for a, b in data["meta"]["contrasts"]:
        for opponent in ("optimal", "random", "all"):
            pairs = [(x, y) for x, y in zip(rates[(a, opponent)], rates[(b, opponent)])
                     if x is not None and y is not None]
            contrasts.append({"a": a, "b": b, "opponent": opponent, **t_test([x - y for x, y in pairs])})
    same = {}
    for net in sorted({name.split("/", 1)[1] for name in data["moves"]}):
        trio = [data["moves"].get(f"{variant}/{net}") for variant in
                ("search32", "search32+memo-game", "search32+memo-match")]
        if None in trio:
            continue
        same[net] = {"games_differing_memo_game": sum(x != y for x, y in zip(trio[0], trio[1])),
                     "games_differing_memo_match": sum(x != y for x, y in zip(trio[0], trio[2])),
                     "identical": trio[0] == trio[1] == trio[2]}
    return {
        "meta": data["meta"],
        "openings": len(starts),
        "games_per_opening_and_side": repeats,
        "names": names,
        "contrasts": contrasts,
        "search32_variants_identical": same,
        "stored_not_recomputed": {key: data[key] for key in data if key not in ("meta", "moves")},
    }


def quartz_check():
    """Node P8: legality and soundness of the engine's answers and games."""
    with open(f"{KIT}/records/quartz_check.raw.json") as f:
        data = json.load(f)
    positions = sorted(state for state in VALUE if not over(state))
    starts = openings()

    def answer(i, digit):
        """(position, cell) or None when the answer is no legal cell of position i."""
        cell = int(digit) if digit.isdigit() else -1
        return (positions[i], cell) if 0 <= i < len(positions) and 0 <= cell < 9 and positions[i][cell] == 0 \
            else None

    ways = {}
    for way, w in data["ways"].items():
        moves, again = w["moves"], w["repeat"]
        answers = [answer(i, m) for i, m in enumerate(moves)]
        legal = [a for a in answers if a is not None]
        orders = w["orders"]
        in_range = [e for e in orders if 0 <= e[0] < len(positions)]
        games = [replay_game(starts[i // 2], game, i % 2) for i, game in enumerate(w["games"])]
        other_reading = [replay_game(starts[i % 72], game, i // 72) for i, game in enumerate(w["games"])]
        ways[way] = {
            "positions_answered": len(moves),
            "illegal_moves": len(answers) - len(legal),
            "sound_moves": sum(sound(s, c) for s, c in legal),
            "repeat_length": len(again),
            "repeat_differs": sum(x != y for x, y in zip(moves, again)) + abs(len(moves) - len(again)),
            "repeat_illegal_moves": sum(answer(i, m) is None for i, m in enumerate(again)),
            "orders_entries": len(orders),
            "orders_positions_distinct": len({e[0] for e in orders}),
            "orders_index_out_of_range": len(orders) - len(in_range),
            "orders_positions_with_fewer_than_3_stones": sum(sum(c != 0 for c in positions[e[0]]) < 3
                                                             for e in in_range),
            "orders_first_differs_from_moves": sum(str(e[1]) != moves[e[0]] for e in in_range)
            + len(orders) - len(in_range),
            "orders_two_moves_differ": sum(e[1] != e[2] for e in orders),
            "orders_illegal_moves": sum(answer(e[0], str(m)) is None for e in orders for m in e[1:]),
            "orders_unsound_moves": sum(not sound(positions[e[0]], m) for e in in_range for m in e[1:]
                                        if answer(e[0], str(m)) is not None),
            "games": len(games),
            "games_illegal_moves": sum(g["illegal"] for g in games),
            "games_not_ended": sum(not g["ended"] for g in games),
            "games_kept": sum(g["kept"] for g in games),
            "games_engine_moves": sum(g["moves"] for g in games),
            "games_engine_sound_moves": sum(g["sound"] for g in games),
            "games_opponent_moves": sum(g["other_moves"] for g in games),
            "games_opponent_sound_moves": sum(g["other_sound"] for g in games),
            "games_won_drawn_lost": [sum(g["result"] == r for g in games) for r in (1, 0, -1)],
            "games_side_major_reading_illegal_moves": sum(g["illegal"] for g in other_reading),
            "stored": {k: w[k] for k in w if k not in ("moves", "repeat", "orders", "games")},
        }
    fields = ("moves", "repeat", "orders", "games")
    identical = {}
    for a, b in (("direct after attaching", "direct"), ("gpu", "both")):
        x, y = data["ways"][a], data["ways"][b]
        identical[f"{a} = {b}"] = {
            **{f: x[f] == y[f] for f in fields},
            "positions_with_other_move": sum(p != q for p, q in zip(x["moves"], y["moves"])),
            "games_differing": sum(p != q for p, q in zip(x["games"], y["games"])),
            "all_four_fields_identical": all(x[f] == y[f] for f in fields),
        }
    names = list(data["ways"])
    return {
        "meta": data["meta"],
        "positions": len(positions),
        "ways": ways,
        "identical": identical,
        "positions_with_other_move_between_ways": {
            f"{a} vs {b}": sum(x != y for x, y in zip(data["ways"][a]["moves"], data["ways"][b]["moves"]))
            for i, a in enumerate(names) for b in names[i + 1:]},
        "refused_as_stored": data["refused"],
    }


def rules_against_package():
    """Compare the rules above with clipr_net.games.MNK(3, 3, 3) on every reachable state.

    Imported here, after every other computation, so that importing clipr_net.games (and
    with it clipr_net.contract) cannot affect anything computed above.
    """
    from clipr_net.games import MNK  # noqa: E402

    game, differences = MNK(3, 3, 3), Counter()
    for state in VALUE:
        mine = None if not over(state) else (-1.0 if winner(state) else 0.0)
        differences["outcome"] += game.outcome(state) != mine
        differences["mover"] += game.mover(state) != to_move(state)
        differences["legal"] += [bool(v) for v in game.legal(state)] != [c == 0 for c in state]
        if not over(state):
            differences["play"] += sum(game.play(state, c) != put(state, c) for c in range(9) if state[c] == 0)
    return {"states_compared": len(VALUE), **{k: differences[k] for k in ("outcome", "mover", "legal", "play")}}


# --------------------------------------------------------------------------- main


def main():
    with open(f"{KIT}/design.json") as f:
        design = json.load(f)
    out = {"audit": {"what": "independent recomputation of the CLIPR-Net 1.0.0 release numbers from the raw records",
                     "python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
                     "simulator_constants": {"B": sim.B, "T": sim.T, "n": sim.n, "D": sim.D, "ARMS": cube.ARMS,
                                             "N": cube.N, "BASE": cube.BASE},
                     "notes": NOTES}}
    studies, seeds, scores, streams = {}, {}, {}, {}
    for name in STREAM_FILES:
        studies[name], seeds[name], scores[name], streams[name] = stream_study(name, design["contrasts"])
    out["streams"] = studies
    out["decision"] = release_rule(studies["confirm_capped"], design["decision"])
    out["planning"] = planning(studies["pilot_capped"], design["decision"], scores["pilot_capped"],
                               streams["pilot_capped"])
    out["protocol_statements"] = protocol_statements(studies["pilot_capped"], out["planning"])
    confirm = seeds["confirm_fixed"] | seeds["confirm_capped"]
    pilot = seeds["pilot_fixed"] | seeds["pilot_capped"]
    hashes = {name: studies[name]["meta"].get("protocol") for name in STREAM_FILES}
    out["separation"] = {
        "confirmatory_seeds_min_max_count": [min(confirm), max(confirm), len(confirm)],
        "pilot_seeds_min_max_count": [min(pilot), max(pilot), len(pilot)],
        "seeds_in_both": sorted(confirm & pilot),
        "disjoint": not (confirm & pilot),
        "development_seeds_in_pilot_files": sorted(pilot & DEVELOPMENT_SEEDS),
        "development_seeds_in_confirmatory_files": sorted(confirm & DEVELOPMENT_SEEDS),
        "protocol_field_per_file": hashes,
        "confirmatory_files_carry_one_protocol_hash": bool(hashes["confirm_fixed"])
        and hashes["confirm_fixed"] == hashes["confirm_capped"],
        "block0_tables_not_all_zero": {n: studies[n]["counts"]["block0_tables_not_all_zero"] for n in STREAM_FILES},
    }
    del streams, scores
    out["cost"] = {name: cost_study(name) for name in ("cost_cpu", "cost_cuda")}
    value(EMPTY)  # solves the game and fills VALUE with every reachable state
    out["tictactoe"] = {
        "reachable_states": len(VALUE),
        "finished_states": sum(over(s) for s in VALUE),
        "unfinished_states": sum(not over(s) for s in VALUE),
        "finished_won_by_first_second_drawn": [sum(over(s) and winner(s) == w for s in VALUE) for w in (1, 2, 0)],
        "value_of_the_empty_board": VALUE[EMPTY],
    }
    out["search"] = search_check()
    out["quartz"] = quartz_check()
    out["tictactoe"]["rule_differences_from_package_MNK"] = rules_against_package()
    files = ["design.json"] + [f"records/{n}.xz" for n in STREAM_FILES]
    files += ["records/cost_cpu.json.xz", "records/cost_cuda.json.xz",
              "records/search_check.raw.json", "records/quartz_check.raw.json"]
    modules = sorted(os.path.relpath(os.path.abspath(m.__file__), os.path.abspath(KIT))
                     for name, m in list(sys.modules.items())
                     if name.split(".")[0] == "clipr_net" and getattr(m, "__file__", None))
    out["audit"]["package_modules_imported"] = modules
    out["inputs_sha256"] = {path: sha256(f"{KIT}/{path}") for path in files + modules}
    json.dump(plain(out), sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
