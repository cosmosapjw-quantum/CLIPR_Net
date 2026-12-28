"""Independent stdlib recount of frozen scientific records; never edits them.

Run from the repository root. Inputs R3 through R5 and J2 provide row-level
metrics. D1 E2/E3 contain seed accuracies and aggregate timing fields only.
The latter cannot establish joint timing eligibility of individual rows.
"""
import hashlib
import json
from pathlib import Path
from statistics import mean, median, quantiles, stdev


def require(condition, note):
    if not condition:
        raise ValueError(note)


def audit(root=Path("production/rc2/validation")):
    expected = {
        "D1/pub_quality.json": "a60c726dba5825f69f0c0a2dd1ccf3ab8d6baeadeccfbf3aedcb1667753bda50",
        "J2/joint.jsonl": "54f946e0f4143274636e56c527a9cf7b1e88e9785358790f549497004ebbc413",
        "R3/roles_train.jsonl": "e8c2a64b4a38bc25a924a791b9de9685d3a737f1989998fb31d1ca8d947cddde",
        "R4/identification.json": "9f1f04f9d4f33420c43b26e92306478f3457cbcef890d29a3df4359494573e20",
        "R5/contrasts.jsonl": "8c4d3474e03bc57adec27105a2f124b0a55756db40478b79478cd07d5c8f38c9",
    }
    pins = {}

    def read(rel):
        data = (root/rel).read_bytes()
        pins[rel] = hashlib.sha256(data).hexdigest()
        require(pins[rel] == expected[rel], "altered input "+rel)
        if rel.endswith(".jsonl"):
            return [json.loads(row) for row in data.splitlines()]
        return json.loads(data)

    out = {"frozen_head": "d4a14c1b1947af5613708a7f0bcf86627a2fd847",
           "source_sha256": pins, "scope": "descriptive recount, no new sampling"}
    r3 = read("R3/roles_train.jsonl")
    require(len(r3) == 192, "R3 rows")
    err = [r["eval_held_out_mse"] - r["eval_held_out_zero_baseline_mse"] for r in r3]
    out["R3"] = dict(rows=len(r3), no_gate_over_half=sum(r["active_slots_gt_05"] == 0 for r in r3),
                     mse_below_zero_predictor=sum(e < 0 for e in err),
                     mean_mse_excess_over_zero=mean(err))

    r4 = read("R4/identification.json")
    witness = r4["conditions"]["e_same_S_fourth_moment_counterexample"]["per_seed"]
    require(len(set(s["seed"] for s in witness)) == len(witness) == 24, "R4 witness seeds")
    out["R4"] = dict(all_thresholds_passed=r4["all_thresholds_passed"],
                     same_S_witness_mean={k: mean(r[k] for r in witness)
                                          for k in witness[0] if k != "seed"})

    rows = [r for r in read("R5/contrasts.jsonl") if "arm" in r]
    require(len(set((r["budget_label"], r["seed"], r["arm"]) for r in rows)) ==
            len(rows) == 960, "R5 cells")
    out["R5"] = {}
    for budget in ("short", "long"):
        arms = {}
        for name in ("direct_quadratic", "learned_role_proj", "clipr_selective_reentry"):
            part = [r for r in rows if r["arm"] == name and r["budget_label"] == budget]
            require(len(part) == 24, "R5 arm size")
            reg = [r["per_regime"]["overlap_0.7_quadratic"] for r in part]
            info = dict(mean_sampled_reward=mean(t["hits"]/t["n_eval"] for t in reg),
                        mean_first_pass_batches=mean(r["updates"]-r["replay_steps"] for r in part),
                        mean_updates=mean(r["updates"] for r in part))
            if name == "clipr_selective_reentry":
                fields = [stage["lineage"] for r in part for stage in r["per_regime"].values()]
                info.update(regime_cells=len(fields),
                            gate_off_at_end=sum(not f["reentry_active_final"] for f in fields),
                            zero_executed_throughout=sum(f["reconstruct_activations"] == 0 for f in fields))
            arms[name] = info
        out["R5"][budget] = arms

    j = [r for r in read("J2/joint.jsonl") if "arm" in r]
    require(len(set((r["world"], r["seed"], r["arm"]) for r in j)) == len(j) == 896, "J2 cells")
    times = {a: [r["meter"]["wall_union_ms"] for r in j if r["arm"] == a] for a in {r["arm"] for r in j}}
    ratio = lambda v: max(v)/min(v)
    out["J2"] = dict(median_ratio=ratio([median(v) for v in times.values()]),
                     p90_ratio=ratio([quantiles(v, n=10, method="inclusive")[8] for v in times.values()]))
    for world in sorted({r["world"] for r in j}):
        x = {a: [r for r in j if r["world"] == world and r["arm"] == a]
             for a in ("direct_reinvest", "random_bundle_joint", "cheap_proxy")}
        require(all(len(v) == 32 for v in x.values()), "J2 arm size")
        out["J2"][world] = {a: dict(accuracy=mean(r["hits_all_blocks"]/r["reads"] for r in v),
                                    paid=sum(r["paid"] for r in v)) for a, v in x.items()}

    experiments = read("D1/pub_quality.json")["experiments"]
    e = experiments["E2"]["per_seed_acc"]["overlap_0.7_quadratic"]
    diffs = [a-b for a, b in zip(e["learned_role_proj"], e["direct_quadratic"], strict=True)]
    require(len(diffs) == 64, "E2 paired seeds")
    out["E2"] = dict(metric="latent optimal action accuracy, not sampled reward",
                     n=len(diffs), role_minus_direct=mean(diffs), sd=stdev(diffs))
    out["E3"] = {}
    for d, data in experiments["E3"]["by_dim"].items():
        g = data["timing_gate"]
        out["E3"][d] = dict(valid=g["valid_meters"], total=g["total_runs"], ratio_ok=g["passed"],
                            all_arms_eligible=(g["valid_meters"] == g["total_runs"]
                                               and g["passed"] and not g["hard_misses"]))
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True, allow_nan=False))
