"""Re-fit each Value decision offline with recorded Adam counts. Never imported online."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from clipr_net.experiment import fit
from clipr_net.decision import action, advantage, recover, proposal
from clipr_net.world import block, world, schedule, T


def deploy_value(action_ids, probabilities, cuts, b, slots):
    # E over the next uniformly sampled contexts at non-probe times.
    free = np.ones(T, dtype=bool)
    free[slots] = False
    phase = np.searchsorted(cuts, b * T + np.flatnonzero(free), side="right")
    q = probabilities[:, action_ids, np.arange(64)].mean(axis=1)
    return q[phase].mean()


def replay(path, name):
    with (path / (name + ".csv")).open() as f:
        tasks = list(csv.DictReader(f))
    with (path / (name + "_trace.csv")).open() as f:
        trace = list(csv.DictReader(f))
    for i, row in enumerate(tasks):
        if row["mode"] != "Value":
            continue
        seed = int(row["seed"])
        p, cuts = world(seed, row["kind"])
        deployed = np.zeros(64, dtype=int)
        for b in range(16):
            rec = trace[16 * i + b]
            x, y, hits = block(seed, b, deployed, p, cuts)
            assert hits == int(rec["correct"]), (row, b, hits, rec["correct"])
            if b == 15:
                break
            f, _ = fit(seed * 100 + b, x[:, :96], y[:, :96], 0, int(rec["updates"]))
            sketch, mask = proposal(x[:, :96], y[:, :96])
            base, proxy, full = map(action, (f, sketch, recover(f, mask)))
            g, mass = advantage(base, proxy, x[:, 96:], y[:, 96:])
            assert abs(g - float(rec["score"])) < 1e-12
            assert (g > 0) == bool(int(rec["full"]))
            deployed = full if g > 0 else base
            # Integrate over the population at the actual arm-specific validation times.
            times = b * T + schedule(seed, 128, b)[2][:, 96:]
            phases = np.searchsorted(cuts, times, side="right")
            log_gain = sum(
                np.mean(
                    (p[phases[a - 1], a, :] - 0.6)
                    * ((proxy == a).astype(float) - (base == a))
                )
                for a in range(1, 5)
            )
            slots = schedule(seed, 128, b + 1)[2]
            vd, vp, vr = [
                deploy_value(a, p, cuts, b + 1, slots) for a in (base, proxy, full)
            ]
            disagreement = np.mean(proxy != full)
            assert abs(vp - vr) <= disagreement + 1e-12
            yield dict(
                seed=seed,
                kind=row["kind"],
                ms=row["ms"],
                b=b,
                score=g,
                mass=mass,
                validation_target=log_gain,
                validation_positive=int(g > 0),
                proxy=vp - vd,
                full=vr - vd,
                transferred=(vr - vd) if g > 0 else 0.0,
                hamming=disagreement,
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = Path(sys.argv[1])
    rows = [r for k in ("clock", "fixed") for r in replay(path, k)]
    assert len(rows) == 1080
    with (path / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        "replayed",
        len(rows),
        "pre-deployment choices and",
        len(rows) // 15 * 16,
        "blocks",
    )
