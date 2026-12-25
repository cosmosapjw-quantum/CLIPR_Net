"""Runner of the production comparison: fixed training amount or a common CPU-time cap.

    python studies/production/run.py fixed  OUT.xz --seeds 9001 9128 --workers 8
    python studies/production/run.py capped OUT.xz --seeds 9001 9128 --cores 2 4 6 8

fixed   Every fit uses ``--steps`` full-batch updates. Probes do not depend on
        the deployed table, so the single-fit policies share one sequence of
        fits per stream and differ only in the table they commit. The
        cross-fitted policy (45 fits) and a direct control with three times
        the updates (same total updates as cross-fitting) are trained apart.
capped  Each policy runs alone against a common CPU-time target. Training
        stops on the clock, so cheaper policies train longer. Blocks finished
        after the cap earn nothing in the audit.

``--streams registered`` keeps what the registered contrasts need: every
policy with the multilayer perceptron, and the direct tables and the guarded
gate with the relational network.

The output is one XZ stream of JSON lines, created exclusively: a metadata
line, then one line per stream with the committed tables, ordered by task,
style, seed and policy. Timings are rounded on writing (stream seconds to
0.1 ms, block completion to 10 microseconds, table-head time to 1 microsecond,
gate diagnostics to six decimals); tables, hits and counters are exact.
"""

import argparse
import json
import lzma
import os
import platform
import random
import sys
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policies import SINGLE_FIT, Policy  # noqa: E402

from clipr_net import locked, reuse  # noqa: E402
from clipr_net.world import B, X, block, world  # noqa: E402

KINDS = ("mixed", "mux")
STYLES = ("mlp", "full")
TARGET, CAP = 0.8, 0.85
RELATIONAL = ("direct", "guard", "direct3")  # recorded with the relational style under --streams registered


def kept(streams, style, policy):
    return streams == "all" or style == "mlp" or policy in RELATIONAL


def _compact(record):
    """Round timings and diagnostics for storage. Tables, hits and counters stay exact."""
    record["seconds"] = round(record["seconds"], 4)
    for row in record["rows"]:
        if "head_us" in row:
            row["head_us"] = int(round(row["head_us"]))
        if "done" in row:
            row["done"] = round(row["done"], 5)
        for key, value in row.get("gate", {}).items():
            if isinstance(value, float):
                row["gate"][key] = round(value, 6)
    return record


def _hex(table):
    return np.asarray(table).astype("uint8").tobytes().hex()


def _convert(trial, policy):
    return dict(seed=trial["seed"], kind=trial["kind"], style=trial["style"], policy=policy,
                rows=trial["rows"], seconds=trial["seconds"])


def fixed_streams(seed, kind, style, steps):
    """One record per policy for one stream under a fixed number of updates per fit."""
    p, cuts = world(seed, kind)
    grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
    zero = np.zeros(64, dtype=int)
    policies = {name: Policy(name, seed) for name in SINGLE_FIT}
    tables = {name: zero for name in SINGLE_FIT}
    rows = {name: [] for name in SINGLE_FIT}
    start = process_time()
    for b in range(B):
        x, y, _ = block(seed, b, zero, p, cuts)  # released probes: the same under any table
        for name in SINGLE_FIT:
            rows[name].append(dict(hits=block(seed, b, tables[name], p, cuts)[2],
                                   table=_hex(tables[name]), steps=0, fits=0))
        if b == B - 1:
            break
        scores, _, k = locked.fit(x, y, grid, style, seed * 1000 + 10 * b + 2, steps, 0)
        for name in SINGLE_FIT:
            mark = process_time()
            tables[name], meta = policies[name].table(scores, x, y, b + 1)
            rows[name][-1].update(steps=k, fits=1, head_us=round((process_time() - mark) * 1e6, 2))
            if meta:
                rows[name][-1]["gate"] = meta
    seconds = process_time() - start
    out = [dict(seed=seed, kind=kind, style=style, policy=name, rows=rows[name], seconds=seconds)
           for name in SINGLE_FIT]
    out.append(_convert(reuse.trial(seed, kind, style, "cv", steps=steps), "cv"))
    out.append(_convert(reuse.trial(seed, kind, style, "direct", steps=3 * steps), "direct3"))
    return out


def capped_stream(seed, kind, style, policy, target=TARGET):
    """One policy alone on the CPU clock. Returns its record with block completion times."""
    with patch.object(locked, "clock", process_time), patch.object(reuse, "clock", process_time):
        if policy == "cv":
            times = []

            def timed(*args):
                out = block(*args)
                times.append(round(process_time() - start, 7))
                return out

            with patch.object(locked, "block", timed):
                start = process_time()
                trial = reuse.trial(seed, kind, style, "cv", budget=target)
            for row, done in zip(trial["rows"], times, strict=True):
                row["done"] = done
            return _convert(trial, "cv")
        start = process_time()
        p, cuts = world(seed, kind)
        grid = torch.from_numpy(X.reshape(64, 1, 2, 3))
        table = np.zeros(64, dtype=int)
        chooser = Policy(policy, seed)
        rows = []
        for b in range(B):
            x, y, hits = block(seed, b, table, p, cuts)
            rows.append(dict(hits=hits, table=_hex(table), steps=0, fits=0,
                             done=round(process_time() - start, 7)))
            if b == B - 1:
                break
            scores, _, k = locked.fit(x, y, grid, style, seed * 1000 + 10 * b + 2, 0,
                                      start + target * (b + 1) / (B - 1))
            mark = process_time()
            table, meta = chooser.table(scores, x, y, b + 1)
            rows[-1].update(steps=k, fits=1, head_us=round((process_time() - mark) * 1e6, 2))
            if meta:
                rows[-1]["gate"] = meta
        return dict(seed=seed, kind=kind, style=style, policy=policy, rows=rows,
                    seconds=process_time() - start)


def _start(cores, counter):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if cores:
        with counter.get_lock():
            mine = cores[counter.value % len(cores)]
            counter.value += 1
        os.sched_setaffinity(0, {mine})
    for style in STYLES:  # warm-up outside every measurement
        reuse.trial(8150, "mixed", style, "reuse", steps=2)


def _fixed(job):
    return [_compact(r) for r in fixed_streams(*job)]


def _capped(job):
    return [_compact(capped_stream(*job))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", choices=("fixed", "capped"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--cores", type=int, nargs="*", default=None, help="pin one worker per listed core")
    ap.add_argument("--protocol", default="", help="commit of PROTOCOL.md that governs this run")
    ap.add_argument("--streams", choices=("all", "registered"), default="all")
    args = ap.parse_args()
    if args.seeds[0] < 0 or args.seeds[0] > args.seeds[1]:
        ap.error("--seeds requires 0 <= FIRST <= LAST")
    if args.design == "fixed" and args.steps < 1:
        ap.error("fixed design requires --steps >= 1")
    if args.output.exists():
        sys.exit("choose a new output path")
    seeds = range(args.seeds[0], args.seeds[1] + 1)
    cells = [(s, k, st) for s in seeds for k in KINDS for st in STYLES]
    if args.design == "fixed":
        jobs, work = [(*c, args.steps) for c in cells], _fixed
    else:
        jobs = [(*c, pol) for c in cells for pol in (*SINGLE_FIT, "cv") if kept(args.streams, c[2], pol)]
        work = _capped
    random.Random(args.seeds[0]).shuffle(jobs)
    workers = len(args.cores) if args.cores else args.workers
    meta = dict(
        torch=str(torch.__version__), python=platform.python_version(), numpy=np.__version__,
        design=args.design, steps=args.steps if args.design == "fixed" else 0,
        target=TARGET, cap=CAP, seeds=list(args.seeds), kinds=KINDS, styles=STYLES,
        policies=[*SINGLE_FIT, "cv"] + (["direct3"] if args.design == "fixed" else []),
        workers=workers, pinned=bool(args.cores), protocol=args.protocol, streams=args.streams, format=2,
    )
    ctx = get_context("spawn")
    counter = ctx.Value("i", 0)
    tmp = args.output.with_name(args.output.name + ".part")
    records = []
    with ctx.Pool(workers, _start, (args.cores, counter)) as pool:
        for done, batch in enumerate(pool.imap_unordered(work, jobs), 1):
            records += [r for r in batch if kept(args.streams, r["style"], r["policy"])]
            if done % 50 == 0 or done == len(jobs):
                print(done, len(jobs), flush=True)
    records.sort(key=lambda r: (r["kind"], r["style"], r["seed"], r["policy"]))
    with lzma.open(tmp, "xt", preset=9 | lzma.PRESET_EXTREME) as f:
        f.write(json.dumps(meta) + "\n")
        for r in records:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, args.output)


if __name__ == "__main__":
    main()
