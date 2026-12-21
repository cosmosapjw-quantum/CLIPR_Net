"""Check logged budgets, actions and discrepancy. Compute paired intervals from raw data."""

import csv
import sys
from pathlib import Path
from statistics import mean, stdev
from math import sqrt, log

from scipy.stats import t


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def check(root):
    for prefix in ("clock", "fixed"):
        rows = read(root / (prefix + ".csv"))
        trace = read(root / (prefix + "_trace.csv"))
        assert len(trace) == len(rows) * 16
        assert len(rows) == (480 if prefix == "clock" else 96)
        assert len({(r["seed"], r["kind"], r["ms"], r["mode"]) for r in rows}) == len(
            rows
        )
        for j, r in enumerate(rows):
            group = trace[j * 16 : (j + 1) * 16]
            assert all(
                int(s["job"]) == j and int(s["block"]) == i for i, s in enumerate(group)
            )
            for key, field in [
                ("correct", "correct"),
                ("updates", "updates"),
                ("used", "used"),
                ("full", "recovered"),
            ]:
                assert sum(int(s[key]) for s in group) == int(r[field])
            assert abs(int(r["correct"]) / 65536 - 0.0025 - float(r["net"])) < 1e-12
            for s in group[:-1]:
                if r["mode"] == "Sketch":
                    assert int(s["updates"]) == 0
                elif prefix == "fixed":
                    assert int(s["updates"]) == 48
                else:
                    assert int(s["updates"]) > 0
                z = float(s["score"])
                v = float(s["mass"])
                margin = 0
                if r["mode"] == "Bound" and v:
                    c = log(20) / 96
                    margin = c + sqrt(c * c + log(20) * v / 64)
                gate = (
                    r["mode"] in ("Value", "Structure", "Bound", "Cheap") and z > margin
                )
                assert int(s["used"]) == (gate or r["mode"] == "Always")
                assert int(s["full"]) == (bool(int(s["used"])) and r["mode"] != "Cheap")
                if not int(s["full"]):
                    assert int(s["full_ns"]) == 0
        if prefix == "clock":
            print("overruns", sum(float(r["elapsed"]) > int(r["ms"]) for r in rows))
        for case in sorted(set((r["kind"], int(r["ms"])) for r in rows)):
            data = {
                k: {}
                for k in (
                    "Direct",
                    "Split",
                    "Always",
                    "Structure",
                    "Value",
                    "Bound",
                    "Cheap",
                    "Sketch",
                )
            }
            for r in rows:
                if (r["kind"], int(r["ms"])) == case:
                    data[r["mode"]][int(r["seed"])] = r
            print(
                case,
                "score, ms, full calls, updates, decision ms, full ms, Value minus method (95%)",
            )
            for name, d in data.items():
                assert len(d) == 12
                x = [
                    100 * (float(data["Value"][i]["net"]) - float(d[i]["net"]))
                    for i in d
                ]
                mu = mean(x)
                r = t.ppf(0.975, len(x) - 1) * stdev(x) / sqrt(len(x))
                values = [
                    mean(float(y[k]) for y in d.values())
                    for k in (
                        "net",
                        "elapsed",
                        "recovered",
                        "updates",
                        "gate_ms",
                        "recovery_ms",
                    )
                ]
                values[0] *= 100
                print(name, " ".join(f"{z:.4f}" for z in [*values, mu, mu - r, mu + r]))
    d = read(root / "diagnostics.csv")
    assert len(d) == 1080
    for kind, ms in sorted({(r["kind"], int(r["ms"])) for r in d}):
        a = [r for r in d if (r["kind"], int(r["ms"])) == (kind, ms)]
        assert len(a) == 180
        pos = [r for r in a if float(r["score"]) > 0]

        def fmt(z):
            return [
                round(100 * mean(float(r[k]) for r in z), 4)
                for k in ("score", "validation_target", "proxy", "full", "transferred", "hamming")
            ]

        print(
            kind,
            ms,
            "n, positive, beneficial, harmful, neutral",
            len(a),
            len(pos),
            sum(float(x["full"]) > 1e-10 for x in pos),
            sum(float(x["full"]) < -1e-10 for x in pos),
            sum(abs(float(x["full"])) <= 1e-10 for x in pos),
        )
        print("estimate, validation target, next proxy, next full, deployed, mismatch", fmt(a), fmt(pos))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
