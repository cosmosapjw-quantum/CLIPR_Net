"""Replay all policies and compute paired seed summaries."""

import argparse
import csv
import json
import lzma
import sys
from hashlib import sha256

import numpy as np
from clipr_net.world import T
from scipy.stats import t

from ablate import KINDS, SEEDS, STEPS, STYLES, B, observe, torch, trial, world


def read(path, deep=False):
    cells = {}
    probes = {}
    with lzma.open(path, "rt") as f:
        meta = json.loads(next(f))
        assert (meta["steps"], meta["blocks"]) == (STEPS, B)
        for line in f:
            row = json.loads(line)
            seed, kind, _style = key = row["seed"], row["kind"], row["style"]
            assert key not in cells and 0 < row["elapsed"] < float("inf")
            tables = np.frombuffer(bytes.fromhex(row["tables"]), dtype="uint8").reshape(
                B, 64
            )
            assert not tables[0].any() and tables.max() <= 4
            env = world(seed, kind)
            digest = sha256()
            hits = [
                observe(seed, b, table, env, digest)[-1]
                for b, table in enumerate(tables)
            ]
            assert hits == row["hits"]
            assert (
                digest.hexdigest()
                == row["probes"]
                == probes.setdefault((seed, kind), row["probes"])
            )
            if deep:
                fresh = trial(*key)
                for attr in ("probes", "tables", "hits"):
                    assert fresh[attr] == row[attr], (key, attr)
            cells[key] = (100 * sum(hits) / (B * T) - 0.25, row["elapsed"], tables[1:])
    assert set(cells) == {(s, k, t) for s in SEEDS for k in KINDS for t in STYLES}
    return cells


def summarize(cells):
    for kind in KINDS:
        for style in STYLES:
            chosen = [cells[s, kind, style] for s in SEEDS]
            scores, times, tables = map(np.array, zip(*chosen))
            ref = [cells[s, kind, "full"] for s in SEEDS]
            full, _, ref_tables = map(np.array, zip(*ref))
            d = full - scores
            half = t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            vals = [
                scores.mean(),
                times.mean(),
                d.mean(),
                d.mean() - half,
                d.mean() + half,
                100 * np.mean(tables != ref_tables),
            ]
            yield [kind, style] + [f"{x:.6f}" for x in vals]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--deep", action="store_true")
    cfg = ap.parse_args()
    torch.set_num_threads(1)
    cells = read(cfg.path, cfg.deep)
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "kind",
            "style",
            "net_points",
            "mean_seconds",
            "full_minus_style",
            "lower95",
            "upper95",
            "disagreement_pct",
        ]
    )
    w.writerows(summarize(cells))
