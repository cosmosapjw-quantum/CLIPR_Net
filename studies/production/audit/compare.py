#!/usr/bin/env python3
"""Phase 2 of audit node P10: compare the blind recomputation with the release.

    python compare.py KIT_DIR recheck.json > compare.json

Reads the release's own summaries, node records and the full search/quartz files in
KIT_DIR/sealed and compares every number that recheck.json also has.  Stored summaries
are rounded to 6 decimals, so a value counts as different when it is more than 1e-6
away; integers, booleans and strings must agree exactly.  Numbers quoted in the three
documents are typed in below with the line they come from and checked to the decimals
they quote.  A few stored fields that phase 1 did not produce (asked, audits, head_ms,
openings_all_sound, distinct_games, differ, raw cost lookups) are computed here, after
the seal was opened, and are reported separately as post hoc.  For those, recheck.py's
own replay functions are reused.
"""

import hashlib
import importlib.util
import json
import lzma
import math
import os
import sys
from collections import Counter, defaultdict

KIT = sys.argv[1].rstrip("/")
R = json.load(open(sys.argv[2]))
SEALED = f"{KIT}/sealed"
HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-6
FILES = ("confirm_fixed", "confirm_capped", "pilot_fixed", "pilot_capped")


def load(name):
    with open(f"{SEALED}/{name}") as f:
        return json.load(f)


def load_xz(path):
    with lzma.open(path, "rt") as f:
        return json.load(f)


def sha256_file(path, decompress=False):
    opener = lzma.open if decompress else open
    with opener(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def mean(values):
    values = [float(v) for v in values]
    return math.fsum(values) / len(values) if values else None


# --------------------------------------------------------------------------- the ledger

LEDGER = defaultdict(lambda: {"compared": 0, "largest_abs_difference": 0.0, "at": None, "differing": 0})
DIFFERENCES = []  # every value more than TOL away, or any exact mismatch


def check(kind, where, stored, mine, exact=False, tol=TOL):
    entry = LEDGER[kind]
    entry["compared"] += 1
    numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (stored, mine))
    if numbers:
        diff = abs(float(mine) - float(stored))
        if diff > entry["largest_abs_difference"] or entry["at"] is None:
            entry["largest_abs_difference"], entry["at"] = diff, where
        same = float(mine) == float(stored) if exact else diff <= tol
    else:
        diff, same = None, stored == mine
    if not same:
        entry["differing"] += 1
        DIFFERENCES.append({"kind": kind, "where": where, "stored": stored, "mine": mine, "abs_difference": diff})
    return same


# --------------------------------------------------------------------------- 1. stream summaries

CELL_FIELDS = {  # stored -> (recheck field, exact)
    "n": ("n", True), "expected": ("expected_mean", False), "sd": ("expected_sd", False),
    "low": ("expected_ci_lo", False), "high": ("expected_ci_hi", False), "realized": ("realized_mean", False),
    "seconds": ("seconds_mean", False), "steps": ("steps_mean", False), "fits": ("fits_mean", False),
    "late_blocks": ("late_blocks", True), "calls": ("gate_calls_mean", False),
    "requests": ("gate_requests_mean", False), "reused": ("gate_hits_mean", False),
    "withdrawn": ("gate_withdrawn_streams", True),
}
CONTRAST_FIELDS = {
    "n": ("n", True), "mean": ("mean", False), "sd": ("sd", False), "low": ("ci_lo", False),
    "high": ("ci_hi", False), "t": ("t", False), "p_greater": ("p_greater", False),
    "p_two_sided": ("p_two_sided", False), "wins": ("wins", True), "ties": ("ties", True),
}


def mine_contrast(study, name, kind):
    return next(r for r in study["contrasts"] if (r["name"], r["kind"]) == (name, kind))


def compare_summary(name):
    stored, mine = load(f"{name}.json"), R["streams"][name]
    out = {"stored_keys": sorted(stored)}
    # counts, meta
    replayed = mine["counts"]["streams"] - len({(m["seed"], m["kind"], m["policy"], m["style"])
                                               for m in mine["replay"]["mismatches"]})
    check("count.streams", f"{name}", stored["streams"], mine["counts"]["streams"], exact=True)
    check("count.hits_replayed", f"{name}", stored["hits_replayed"], replayed, exact=True)
    for key, value in stored["meta"].items():
        check("meta", f"{name}:meta.{key}", value, mine["meta"].get(key))
    out["meta_keys_in_records_not_in_summary"] = sorted(set(mine["meta"]) - set(stored["meta"]))
    # cells
    out["cells_only_stored"] = sorted(set(stored["cells"]) - set(mine["cells"]))
    out["cells_only_mine"] = sorted(set(mine["cells"]) - set(stored["cells"]))
    for key, cell in stored["cells"].items():
        if key not in mine["cells"]:
            continue
        for field, value in cell.items():
            if field in CELL_FIELDS:
                ours, exact = CELL_FIELDS[field]
                check(f"cell.{field}", f"{name}:{key}", value, mine["cells"][key][ours], exact=exact)
    # contrasts
    keys = [(c["name"], c["kind"]) for c in stored["contrasts"]]
    out["contrasts_stored"] = len(keys)
    out["contrasts_mine"] = len(mine["contrasts"])
    out["contrast_keys_only_stored"] = sorted(map(list, set(keys) - {(r["name"], r["kind"]) for r in mine["contrasts"]}))
    out["contrast_keys_only_mine"] = sorted(map(list, {(r["name"], r["kind"]) for r in mine["contrasts"]} - set(keys)))
    zero_variance = []
    for c in stored["contrasts"]:
        r = mine_contrast(mine, c["name"], c["kind"])
        where = f"{name}:{c['name']}/{c['kind']}"
        check("contrast.family", where, c["family"], r["family"])
        check("contrast.a_b", where, [c["a"], c["b"]], [r["a"], r["b"]])
        undefined = r.get("t") is None
        if undefined:
            zero_variance.append({"contrast": where, "stored_t": c.get("t"), "stored_p_greater": c.get("p_greater"),
                                  "stored_p_two_sided": c.get("p_two_sided"), "stored_sd": c.get("sd"),
                                  "mine_sd": r.get("sd"), "ties": r.get("ties"), "n": r.get("n")})
        for field, (ours, exact) in CONTRAST_FIELDS.items():
            if field not in c:
                continue
            kind = f"contrast.{field}" + (" [sd = 0: undefined in recheck]" if undefined and field in
                                          ("t", "p_greater", "p_two_sided") else "")
            check(kind, where, c[field], r.get(ours), exact=exact)
        if "holm_two_sided" in c:
            check("contrast.holm, reading A (rows with sd = 0 left out of the family)", where,
                  c["holm_two_sided"], r.get("holm"))
            check("contrast.holm, reading B (rows with sd = 0 enter with p = 1)", where,
                  c["holm_two_sided"], r.get("holm_undefined_as_1"))
    out["zero_variance_rows"] = zero_variance
    # board
    order = {}
    for kind, ranking in stored["board"].items():
        values = []
        for label, value in ranking:
            key = f"{kind}/{label}"
            check("board.value", f"{name}:board.{key}", value, mine["cells"][key]["expected_mean"])
            values.append(mine["cells"][key]["expected_mean"])
        order[kind] = {"entries": len(ranking), "cells": sum(k.startswith(kind + "/") for k in mine["cells"]),
                       "stored_order_non_increasing_in_my_values": all(a >= b for a, b in zip(values, values[1:]))}
        check("board.order", f"{name}:board.{kind}", True, order[kind]["stored_order_non_increasing_in_my_values"])
    out["board"] = order
    # decision
    if "decision" in stored:
        d, m = stored["decision"], R["decision"]
        check("decision", "default_policy", d["default_policy"], m["default_policy"])
        check("decision", "default_style", d["default_style"], m["default_style"])
        check("decision", "gate_default", d["gate_default"], m["gate_is_default"])
        for style, value in d["direct_mean_by_style"].items():
            check("decision.number", f"direct_mean_by_style.{style}", value, m["direct_table_mean_over_both_tasks"][style])
        p, s = d["primary"], d["safety"]
        for field, ours in (("high", "ci_hi"), ("low", "ci_lo"), ("mean", "mean"), ("p_greater", "p_greater")):
            check("decision.number", f"primary.{field}", p[field], m["primary"][ours])
        check("decision", "primary.n", p["n"], m["primary"]["n"])
        check("decision", "primary.name/kind", [p["name"], p["kind"]], [m["primary"]["name"], m["primary"]["kind"]])
        check("decision", "primary.superior", p["superior"], m["primary_rejects_at_one_sided_alpha"])
        for field, ours in (("high", "ci_hi"), ("low", "ci_lo"), ("mean", "mean")):
            check("decision.number", f"safety.{field}", s[field], m["safety"][ours])
        check("decision", "safety.name/kind", [s["name"], s["kind"]], [m["safety"]["name"], m["safety"]["kind"]])
        check("decision", "safety.margin", s["margin"], 0.25)
        check("decision", "safety.not_inferior", s["not_inferior"], m["safety_lower_limit_above_minus_margin"])
    out["deep"] = stored.get("deep")
    return out


# --------------------------------------------------------------------------- 2. post hoc counts (after unsealing)


def import_recheck():
    argv = sys.argv
    sys.argv = [f"{HERE}/recheck.py", KIT]
    try:
        spec = importlib.util.spec_from_file_location("recheck_functions", f"{HERE}/recheck.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.argv = argv
    return module


def post_hoc(rc):
    out = {"note": "computed after the seal was opened; not part of the blind recomputation"}
    # cells: asked, audits, head_ms
    readings = {"asked = mean per stream of the sum of gate.active": "asked",
                "audits = mean per stream of the sum of gate.audits": "audits",
                "head_ms = mean per stream of the sum of head_us / 1000": "head_ms"}
    for name in FILES:
        stored = load(f"{name}.json")["cells"]
        _, streams = rc.load_streams(f"{KIT}/records/{name}.xz")
        cells = defaultdict(list)
        for s in streams:
            cells[f"{s['kind']}/{s['policy']}/{s['style']}"].append(s)
        for key, group in cells.items():
            values = {
                "asked": mean(sum(g.get("active", 0) for g in rc.gate_rows(s)) for s in group),
                "audits": mean(sum(g.get("audits", 0) for g in rc.gate_rows(s)) for s in group),
                "head_ms": mean(sum(row.get("head_us", 0) for row in s["rows"]) / 1000 for s in group),
            }
            for field, value in values.items():
                check(f"post hoc cell.{field}", f"{name}:{key}", stored[key][field], value)
    out["cell_readings"] = list(readings)
    # search: openings_all_sound, distinct_games, differ
    rc.value(rc.EMPTY)
    data = json.load(open(f"{KIT}/records/search_check.raw.json"))
    starts, repeats = rc.openings(), 1 + data["meta"]["random_streams"]
    per, games_of = {}, defaultdict(list)
    for name, games in data["moves"].items():
        for opponent in ("optimal", "random"):
            per[(name, opponent)] = [[0, 0] for _ in starts]
        for i, game in enumerate(games):
            o, rest = divmod(i, 2 * repeats)
            side, k = divmod(rest, repeats)
            opponent = "optimal" if k == 0 else "random"
            g = rc.replay_game(starts[o], game, side)
            per[(name, opponent)][o][0] += g["sound"]
            per[(name, opponent)][o][1] += g["moves"]
            games_of[(name, opponent)].append((o, side, game))
    summary = load_xz(f"{SEALED}/search_check.json.xz")["summary"]
    distinct = {}
    for key, cell in summary["cells"].items():
        name, opponent = key.rsplit("/", 1)
        rates = per[(name, opponent)]
        check("post hoc search.openings_all_sound", key, cell["openings_all_sound"],
              sum(1 for s, m in rates if m and s == m), exact=True)
        by_opening_side = len(set(games_of[(name, opponent)]))
        by_string = len({g for _, _, g in games_of[(name, opponent)]})
        distinct[key] = {"stored": cell["distinct_games"], "distinct_opening_side_string": by_opening_side,
                         "distinct_strings": by_string}
        check("post hoc search.distinct_games (opening, side, string)", key, cell["distinct_games"], by_opening_side,
              exact=True)
    out["distinct_games_readings"] = distinct
    for c in summary["contrasts"]:
        a = per[(c["a"], c["opponent"])]
        b = per[(c["b"], c["opponent"])]
        differ_openings = sum(1 for x, y in zip(a, b) if x[0] * y[1] != y[0] * x[1])
        check("post hoc search.differ (openings whose rates differ)", f"{c['a']} - {c['b']} / {c['opponent']}",
              c["differ"], differ_openings, exact=True)
    # quartz: "every seventh position"
    raw = json.load(open(f"{KIT}/records/quartz_check.raw.json"))
    positions = sorted(s for s in rc.VALUE if not rc.over(s))
    sevenths = [i for i in range(len(positions)) if i % 7 == 0]
    with_two_orders = [i for i in sevenths if sum(c != 0 for c in positions[i]) >= 3]
    indices = {way: sorted(e[0] for e in w["orders"]) for way, w in raw["ways"].items()}
    out["quartz_orders"] = {
        "positions_with_index_divisible_by_7": len(sevenths),
        "of_which_with_at_least_3_stones": len(with_two_orders),
        "orders_indices_equal_to_those": {way: idx == with_two_orders for way, idx in indices.items()},
        "orders_indices_same_in_every_way": len({tuple(v) for v in indices.values()}) == 1,
    }
    return out


# --------------------------------------------------------------------------- 3. node records


def raw_cost_rows(name):
    data = load_xz(f"{KIT}/records/{name}.json.xz")
    rows = defaultdict(dict)
    for row in data["rows"]:
        rows[(row["shape"], row["batch"], row["mode"], row["select"])][row["phase"]] = row
    return data, rows


def compare_p5():
    p5 = load("P5.json")
    res = p5["results"]
    out = {}
    cpu, cpu_rows = raw_cost_rows("cost_cpu")
    cuda, cuda_rows = raw_cost_rows("cost_cuda")
    names = {"direct model": "direct-model", "no row": "0", "1/16": "0.0625", "1/4": "0.25", "1/2": "0.5",
             "dense": "dense"}
    shapes = {"six-bit 2x3": "six-bit 2x3", "3x3 board": "3x3 board", "9x9 board": "9x9 board"}
    for group, rows, label in (("cpu_inference", cpu_rows, "cpu"), ("gpu_inference", cuda_rows, "cuda")):
        for config, values in res[group].items():
            shape, batch = config.split(", batch ")
            if " to " in batch:  # a range of batches: report the recorded range
                lo, hi = (int(v) for v in batch.split(" to "))
                rng = {}
                for quoted, select in (("direct model", "direct-model"), ("no row", "0"), ("dense", "dense")):
                    vals = [r["total"]["p50_ms"] for k, r in rows.items() if k[0] == shape and k[2] == "infer"
                            and k[3] == select and lo <= k[1] <= hi]
                    rng[quoted] = {"quoted": values[quoted], "recorded_min": min(vals), "recorded_max": max(vals)}
                partial = [r["total"]["p50_ms"] for k, r in rows.items() if k[0] == shape and k[2] == "infer"
                           and k[3] in ("0.0625", "0.25", "0.5") and lo <= k[1] <= hi]
                rng["any partial selection"] = {"quoted": values["any partial selection"],
                                                "recorded_min": min(partial), "recorded_max": max(partial)}
                out[f"{label}: {config}"] = rng
                continue
            batch = int(batch)
            for quoted, value in values.items():
                if quoted == "dense p99":
                    mine = rows[(shapes[shape], batch, "infer", "dense")]["total"]["p99_ms"]
                else:
                    mine = rows[(shapes[shape], batch, "infer", names[quoted])]["total"]["p50_ms"]
                check("P5 p50 (3 decimals)", f"{label}: {config}: {quoted}", value, mine, tol=0.0005 + 1e-12)
    # copies, memo, training step: raw lookups (post hoc, not part of the recomputation)
    look = {}
    c9 = cuda_rows[("9x9 board", 1024, "copy", "dense")]
    look["copies host_to_device"] = (res["copies_9x9_batch_1024_ms"]["host_to_device"], c9["host_to_device"]["p50_ms"])
    look["copies device_to_host"] = (res["copies_9x9_batch_1024_ms"]["device_to_host"], c9["device_to_host"]["p50_ms"])
    look["memo cpu 9x9 b64 key"] = (res["memo"]["cpu_9x9_batch_64"]["key"], cpu_rows[("9x9 board", 64, "memo", "hit 0.9")]["key"].get("p50_ms", cpu_rows[("9x9 board", 64, "memo", "hit 0.9")]["key"].get("mean_ms")))
    look["memo gpu 2x3 b1024 key"] = (res["memo"]["gpu_2x3_batch_1024"]["key"], cuda_rows[("six-bit 2x3", 1024, "memo", "hit 0.9")]["key"].get("p50_ms", cuda_rows[("six-bit 2x3", 1024, "memo", "hit 0.9")]["key"].get("mean_ms")))
    look["memo gpu 2x3 b1024 dense evaluation"] = (res["memo"]["gpu_2x3_batch_1024"]["dense evaluation"], cuda_rows[("six-bit 2x3", 1024, "infer", "dense")]["total"]["p50_ms"])
    look["memo cpu 9x9 b64 dense evaluation"] = (res["memo"]["cpu_9x9_batch_64"]["dense evaluation"], cpu_rows[("9x9 board", 64, "infer", "dense")]["total"]["p50_ms"])
    tr = cpu_rows[("9x9 board", 256, "train", "dense")]
    tq = cpu_rows[("9x9 board", 256, "train", "0.25")]
    for phase in ("forward", "backward", "update"):
        look[f"train dense {phase}"] = (res["training_step_9x9_batch_256_cpu_ms"]["dense"][phase], tr[phase]["p50_ms"])
        look[f"train quarter {phase}"] = (res["training_step_9x9_batch_256_cpu_ms"]["quarter of the rows"][phase], tq[phase]["p50_ms"])
    out["raw_lookups_post_hoc"] = {k: {"quoted": q, "recorded": m, "agrees_to_quoted_decimals":
                                       abs(q - m) <= 0.5 * 10 ** -(len(str(q).split(".")[1]) if "." in str(q) else 0) + 1e-12}
                                   for k, (q, m) in look.items()}
    for ev in p5["evidence"]:
        name = os.path.basename(ev["path"])
        check("P5 evidence sha256", name, ev["sha256"], sha256_file(f"{KIT}/records/{name}"))
        check("P5 evidence sha256 of the JSON", name, ev["sha256_json"], sha256_file(f"{KIT}/records/{name}", True))
        check("P5 evidence records", name, ev["records"], R["cost"][name.split(".")[0]]["rows"], exact=True)
    out["findings_numbers"] = {
        "1/16 of 64 six-bit rows on CPU, share of dense": R["cost"]["cost_cpu"]["timing"][
            [i for i, e in enumerate(R["cost"]["cost_cpu"]["timing"]) if e["shape"] == "six-bit 2x3" and e["batch"] == 64][0]
        ]["select"]["0.0625"]["ratio_to_dense"],
    }
    return out


def compare_p6():
    p6 = load("P6.json")
    res, cc, cf, pc = p6["results"], R["streams"]["confirm_capped"], R["streams"]["confirm_fixed"], R["streams"]["pilot_capped"]
    fields = {"n": ("n", True), "mean": ("mean", False), "sd": ("sd", False), "low": ("ci_lo", False),
              "high": ("ci_hi", False), "wins": ("wins", True), "ties": ("ties", True),
              "p_greater": ("p_greater", False)}
    for design, study in (("capped", cc), ("fixed", cf)):
        for key, c in res[design].items():
            name, kind = key.split(" / ")
            r = mine_contrast(study, name, kind)
            check("P6 contrast.a_b", f"{design}:{key}", [c["a"], c["b"]], [r["a"], r["b"]])
            for field, (ours, exact) in fields.items():
                if field in c:
                    check(f"P6 contrast.{field}", f"{design}:{key}", c[field], r[ours], exact=exact)
            if "holm_two_sided" in c:
                check("P6 contrast.holm, reading A", f"{design}:{key}", c["holm_two_sided"], r.get("holm"))
                check("P6 contrast.holm, reading B", f"{design}:{key}", c["holm_two_sided"], r.get("holm_undefined_as_1"))
    for key, cell in res["capped_cells"].items():
        for field, value in cell.items():
            ours, exact = CELL_FIELDS[field]
            check(f"P6 capped_cell.{field}", key, value, cc["cells"][key][ours], exact=exact)
    d = res["decision"]
    check("P6 decision", "default", [d["default_policy"], d["default_style"], d["gate_default"]],
          [R["decision"]["default_policy"], R["decision"]["default_style"], R["decision"]["gate_is_default"]])
    for style, v in d["direct_mean_by_style"].items():
        check("P6 decision.number", f"direct_mean_by_style.{style}", v, R["decision"]["direct_table_mean_over_both_tasks"][style])
    for part, mine in (("primary", R["decision"]["primary"]), ("safety", R["decision"]["safety"])):
        for field, ours in (("high", "ci_hi"), ("low", "ci_lo"), ("mean", "mean")):
            check("P6 decision.number", f"{part}.{field}", d[part][field], mine[ours])
    check("P6 decision.number", "primary.p_greater", d["primary"]["p_greater"], R["decision"]["primary"]["p_greater"])
    pilot = p6["pilot"]
    pr = mine_contrast(pc, "gate-vs-strongest-simple", "mixed")
    for field, (ours, exact) in fields.items():
        if field in pilot["primary_contrast"]:
            check(f"P6 pilot primary.{field}", "pilot_capped", pilot["primary_contrast"][field], pr[ours], exact=exact)
    ss, plan = pilot["sample_size"], R["planning"]
    check("P6 sample_size", "sd", ss["sd"], plan["pilot_sd"])
    check("P6 sample_size", "sd_upper_95", ss["sd_upper_95"], plan["sd_upper_95"])
    check("P6 sample_size", "target_difference", ss["target_difference"], abs(plan["pilot_mean"]))
    check("P6 sample_size (1 decimal)", "n_required", ss["n_required"], plan["n_needed"], tol=0.05)
    check("P6 sample_size", "n", ss["n"], plan["smallest_multiple_of_32"], exact=True)
    check("P6 pilot streams", "fixed", pilot["streams"]["fixed"], R["streams"]["pilot_fixed"]["counts"]["streams"], exact=True)
    check("P6 pilot streams", "capped", pilot["streams"]["capped"], R["streams"]["pilot_capped"]["counts"]["streams"], exact=True)
    for f, v in pilot["raw_records_not_in_git"].items():
        check("P6 sha256", f, v["sha256"], R["inputs_sha256"][f"records/{f}"])
    for f, v in pilot["summaries"].items():
        check("P6 sha256", f, v, sha256_file(f"{SEALED}/{os.path.basename(f)}"))
    for ev in p6["evidence"]:
        base = os.path.basename(ev["path"])
        mine = R["inputs_sha256"].get(f"records/{base}")
        if mine is None and os.path.exists(f"{SEALED}/{base}"):
            mine = sha256_file(f"{SEALED}/{base}")
        if mine is not None:
            check("P6 sha256", base, ev["sha256"], mine)
        if "streams" in ev:
            check("P6 evidence streams", base, ev["streams"], R["streams"][base.split(".")[0]]["counts"]["streams"], exact=True)
    check("P6 sha256", "design.json", p6["protocol"]["design_sha256"], R["inputs_sha256"]["design.json"])
    check("P6 sha256", "PROTOCOL.md", p6["protocol"]["protocol_sha256"], sha256_file(f"{KIT}/PROTOCOL.md"))
    check("P6 lock", "protocol field of the confirmatory records", p6["input"]["lock"],
          R["separation"]["protocol_field_per_file"]["confirm_capped"])
    checks = p6["checks"]
    check("P6 checks", "hits_and_tables_replayed.fixed", checks["hits_and_tables_replayed"]["fixed"],
          cf["replay"]["blocks_checked"] // 16 if cf["replay"]["blocks_with_other_hits_than_recorded"] == 0 else None, exact=True)
    check("P6 checks", "hits_and_tables_replayed.capped", checks["hits_and_tables_replayed"]["capped"],
          cc["replay"]["blocks_checked"] // 16 if cc["replay"]["blocks_with_other_hits_than_recorded"] == 0 else None, exact=True)
    check("P6 checks", "late_blocks_capped", checks["late_blocks_capped"], cc["replay"]["late_blocks"], exact=True)
    return {"not_checkable_here": ["fixed_design_refit_exactly / deep refit (needs PyTorch and the training code)",
                                   "capped_summary_recomputed_on_a_second_host", "fixed_design_refit_on_a_second_host",
                                   "lock_commit_time, pushed_utc, confirmatory_run_started/ended_utc (no git history in the kit)"]}


def compare_p7_and_search():
    p7, full = load("P7.json"), load_xz(f"{SEALED}/search_check.json.xz")
    S = R["search"]
    play = dict(p7["results"]["play"])
    summary = full["summary"]
    for source, cells in (("P7", play), ("search summary", summary["cells"])):
        for key, cell in cells.items():
            name, opponent = key.rsplit("/", 1)
            m = S["names"][name][opponent]
            for field, ours in (("sound_moves", "sound_moves"), ("moves", "moves"), ("kept_games", "kept_games"),
                                ("games", "games")):
                check(f"{source} play.{field}", key, cell[field], m[ours], exact=True)
            rate = cell["sound_rate"] if isinstance(cell["sound_rate"], dict) else {
                "mean": cell["sound_rate"], "low": cell["low"], "high": cell["high"]}
            for field, ours in (("mean", "sound_rate_mean_over_openings"), ("low", "sound_rate_ci_lo"),
                                ("high", "sound_rate_ci_hi"), ("sd", "sound_rate_sd")):
                if field in rate:
                    check(f"{source} play.sound_rate.{field}", key, rate[field], m[ours])
            if "n" in rate:
                check(f"{source} play.sound_rate.n", key, rate["n"], m["openings"], exact=True)
    for source, rows in (("P7", p7["results"]["paired_differences_of_sound_rate"]), ("search summary", summary["contrasts"])):
        for c in rows:
            r = next(x for x in S["contrasts"] if (x["a"], x["b"], x["opponent"]) == (c["a"], c["b"], c["opponent"]))
            where = f"{c['a']} - {c['b']} / {c['opponent']}"
            for field, ours in (("mean", "mean"), ("sd", "sd"), ("low", "ci_lo"), ("high", "ci_hi")):
                check(f"{source} contrast.{field}", where, c[field], r[ours])
            check(f"{source} contrast.n", where, c["n"], r["n"], exact=True)
    raw = json.load(open(f"{KIT}/records/search_check.raw.json"))
    for group in ("equal_simulations", "equal_time"):
        for name, values in p7["results"][group].items():
            for field, value in values.items():
                check("P7 effort (stored in the raw record)", f"{name}.{field}", value, raw["effort"][name][field])
    for net, values in p7["results"]["training"].items():
        for field, value in values.items():
            check("P7 training (stored in the raw record)", f"{net}.{field}", value, raw["training"][net][field])
    for field, value in p7["results"]["certified_selection_on_all_positions"].items():
        check("P7 certified (stored in the raw record)", field, value, raw["certified"][field])
    check("P7 design", "openings", p7["design"]["openings"], S["openings"], exact=True)
    check("P7 design", "simulations", p7["design"]["simulations"], raw["meta"]["simulations"], exact=True)
    check("P7 sha256", "search_check.json.xz", p7["evidence"][0]["sha256"], sha256_file(f"{SEALED}/search_check.json.xz"))
    same = all(v["identical"] for v in S["search32_variants_identical"].values())
    effort = raw["effort"]
    fewer = {net: {"memo-game": 1 - effort[f"search32+memo-game/{net}"]["forwards"] / effort[f"search32/{net}"]["forwards"],
                   "memo-match": 1 - effort[f"search32+memo-match/{net}"]["forwards"] / effort[f"search32/{net}"]["forwards"]}
             for net in ("full", "cnn")}
    more = {net: effort[f"time+memo-match/{net}"]["simulations"] / effort[f"time/{net}"]["simulations"] - 1
            for net in ("full", "cnn")}
    return {"search32_variants_identical": same, "fewer_evaluations_from_stored_effort": fewer,
            "more_simulations_at_equal_time_from_stored_effort": more}


def compare_p8_and_quartz():
    p8, full = load("P8.json"), load_xz(f"{SEALED}/quartz_check.json.xz")
    Q = R["quartz"]
    raw = json.load(open(f"{KIT}/records/quartz_check.raw.json"))
    mapping = {"positions": "positions_answered", "sound": "sound_moves", "repeat_differs": "repeat_differs",
               "orders_asked": "orders_entries", "board_vs_history_differs": "orders_first_differs_from_moves",
               "order_differs": "orders_two_moves_differ", "games": "games", "games_kept": "games_kept"}
    for source, ways in (("P8", p8["results"]["ways"]), ("quartz summary", full["summary"]["ways"])):
        for way, w in ways.items():
            m = Q["ways"][way]
            for field, ours in mapping.items():
                check(f"{source} way.{field}", way, w[field], m[ours], exact=True)
            check(f"{source} way.legal", way, w["legal"], m["positions_answered"] - m["illegal_moves"], exact=True)
            if "round_trip_ms" in w:
                for k, v in w["round_trip_ms"].items():
                    check(f"{source} way.round_trip_ms (stored in the raw record)", f"{way}.{k}", v, raw["ways"][way]["round_trip_ms"][k])
                check(f"{source} way.requests_that_needed_a_retry (stored)", way, w["requests_that_needed_a_retry"],
                      raw["ways"][way]["retried_of_first_two_passes"], exact=True)
                for k, v in w["memo"].items():
                    check(f"{source} way.memo (stored in the raw record)", f"{way}.{k}", v, raw["ways"][way]["memo"][k])
        unchanged = p8["results"]["direct_unchanged_by_attaching"] if source == "P8" else full["summary"]["direct_unchanged_by_attaching"]
        check(f"{source} direct_unchanged_by_attaching", "", unchanged,
              Q["identical"]["direct after attaching = direct"]["all_four_fields_identical"])
    check("P8 refused (stored)", "without_an_evaluator", p8["results"]["without_an_evaluator"], raw["refused"]["nothing attached"])
    check("P8 refused (stored)", "with_the_evaluator_only", p8["results"]["with_the_evaluator_only"], raw["refused"]["evaluator attached"])
    for k in ("server", "binary_sha256", "attached"):
        check("P8 engine (stored)", k, p8["engine"][k], raw["meta"][k])
    check("P8 sha256", "quartz_check.json.xz", p8["evidence"][0]["sha256"], sha256_file(f"{SEALED}/quartz_check.json.xz"))
    return {"gpu_equals_both_in_all_four_fields": Q["identical"]["gpu = both"]["all_four_fields_identical"]}


# --------------------------------------------------------------------------- 4. numbers quoted in the documents

DOCS = []


def quote(document, where, what, quoted, mine, decimals=None, rule="round", note=None):
    """rule: round (agree when |mine - quoted| <= half a unit of the last quoted decimal), lt (quoted is an
    upper bound such as < 0.0001), exact, approx (a loose verbal value: reported, judged by hand),
    cannot (the records do not hold it)."""
    if rule == "round":
        ok = mine is not None and abs(mine - quoted) <= 0.5 * 10.0 ** -decimals * (1 + 1e-9)
        verdict = "agrees" if ok else "differs"
    elif rule == "lt":
        verdict = "agrees" if mine is not None and mine < quoted else "differs"
    elif rule == "exact":
        verdict = "agrees" if mine == quoted else "differs"
    elif rule == "approx":
        verdict = "approximate"
    else:
        verdict = "cannot check"
    DOCS.append({"document": document, "where": where, "what": what, "quoted": quoted, "mine": mine,
                 "decimals": decimals, "verdict": verdict, "note": note})


def document_checks():
    cc, cf = R["streams"]["confirm_capped"], R["streams"]["confirm_fixed"]
    cell = lambda key: cc["cells"][key]
    con = lambda study, name, kind: mine_contrast(study, name, kind)
    holm_b = lambda r: r.get("holm_undefined_as_1")
    SR = "study_README.md"
    # header and outcome
    quote(SR, "L22", "lock commit prefix", "14395842", R["separation"]["protocol_field_per_file"]["confirm_capped"][:8], rule="exact")
    quote(SR, "L23", "pilot seeds first", 8601, R["streams"]["pilot_capped"]["counts"]["seed_min"], rule="exact")
    quote(SR, "L23", "pilot seeds last", 8632, R["streams"]["pilot_capped"]["counts"]["seed_max"], rule="exact")
    quote(SR, "L23-24", "confirmatory seeds first", 9001, cc["counts"]["seed_min"], rule="exact")
    quote(SR, "L23-24", "confirmatory seeds last", 9128, cc["counts"]["seed_max"], rule="exact")
    quote(SR, "L28", "contrasts paired by seed, n", 128, con(cc, "gate-vs-strongest-simple", "mixed")["n"], rule="exact")
    p = con(cc, "gate-vs-strongest-simple", "mixed")
    s = con(cc, "gate-vs-direct", "mux")
    for doc, where in ((SR, "L35-36"), ("release_1.0.0.md", "L12-14"), ("README.md", "L7")):
        quote(doc, where, "primary mean (guard/mlp - proxy/mlp, mixed, capped)", -0.035, p["mean"], 3)
        quote(doc, where, "primary interval low", -0.054, p["ci_lo"], 3)
        quote(doc, where, "primary interval high", -0.015, p["ci_hi"], 3)
    for doc, where in ((SR, "L36"), ("release_1.0.0.md", "L14")):
        quote(doc, where, "primary one-sided p", 0.9997, p["p_greater"], 4)
    for doc, where in ((SR, "L38-39"), ("release_1.0.0.md", "L14-15"), ("README.md", "L7")):
        quote(doc, where, "safety mean (guard/mlp - direct/mlp, mux, capped)", -1.083, s["mean"], 3)
    for doc, where in ((SR, "L39"), ("release_1.0.0.md", "L15")):
        quote(doc, where, "safety interval low", -1.165, s["ci_lo"], 3)
        quote(doc, where, "safety interval high", -1.000, s["ci_hi"], 3)
    quote("release_1.0.0.md", "L11", "unseen seeds", 128, cc["counts"]["distinct_seeds"], rule="exact")
    quote("README.md", "L7", "unseen seeds", 128, cc["counts"]["distinct_seeds"], rule="exact")
    # capped table
    table = [("direct/mlp", 69.05, 69.29, 1574, 0.0, 0.0), ("proxy/mlp", 70.42, 67.30, 1566, 0.0, 0.0),
             ("always/mlp", 68.70, 63.79, 1571, 0.0, 0.0), ("cv/mlp", 70.12, 69.17, 1517, 0.0, 0.0),
             ("random/mlp", 69.68, 68.61, 1569, 46.9, 0.0), ("fresh/mlp", 70.37, 68.15, 1562, 42.7, 0.0),
             ("ttl/mlp", 70.36, 68.16, 1565, 17.8, 24.9), ("forever/mlp", 70.39, 68.18, 1563, 9.2, 33.6),
             ("reuse/mlp", 70.39, 68.15, 1574, 15.2, 27.5), ("licensed/mlp", 70.36, 68.16, 1563, 42.7, 0.0),
             ("guard/mlp", 70.39, 68.21, 1569, 15.2, 27.5), ("direct/full", 63.74, 65.66, 177, 0.0, 0.0),
             ("guard/full", 64.72, 64.97, 176, 15.2, 29.4)]
    for i, (ps, mixed, mux, updates, calls, reused) in enumerate(table):
        where = f"L{50 + i}"
        quote(SR, where, f"capped mean expected, mixed, {ps}", mixed, cell(f"mixed/{ps}")["expected_mean"], 2)
        quote(SR, where, f"capped mean expected, mux, {ps}", mux, cell(f"mux/{ps}")["expected_mean"], 2)
        quote(SR, where, f"updates per stream (mixed), {ps}", updates, cell(f"mixed/{ps}")["steps_mean"], 0)
        recorded = cell(f"mixed/{ps}")["gate_rows"] > 0
        rule, note = "round", None
        if not recorded and ps.split("/")[0] in ("direct", "cv"):
            note = "no gate diagnostics recorded; the policy has no paid restoration by its definition"
        elif not recorded:
            rule = "cannot"
            note = "no gate diagnostics are recorded for this policy (restoration everywhere); 0.0 is an absent value, not a count"
        quote(SR, where, f"paid calls per stream (mixed), {ps}", calls, cell(f"mixed/{ps}")["gate_calls_mean"], 1, rule, note)
        quote(SR, where, f"reused per stream (mixed), {ps}", reused, cell(f"mixed/{ps}")["gate_hits_mean"], 1, rule, note)
    # capped contrast table
    rows = [("gate-vs-direct", "mixed", 1.334, 1.268, 1.400, 128, 0, "<"), ("gate-vs-direct", "mux", -1.083, -1.165, -1.000, 2, 0, "<"),
            ("gate-vs-cheap-score", "mux", 0.911, 0.832, 0.989, 126, 0, "<"), ("cheap-score-vs-direct", "mixed", 1.369, 1.301, 1.437, 128, 0, "<"),
            ("cheap-score-vs-direct", "mux", -1.993, -2.105, -1.881, 0, 0, "<"), ("two-extra-fits-vs-direct", "mixed", 1.070, 0.942, 1.197, 116, 0, "<"),
            ("two-extra-fits-vs-direct", "mux", -0.118, -0.226, -0.010, 56, 0, 0.3118), ("full-restoration-vs-direct", "mixed", -0.354, -0.470, -0.238, 35, 0, "<"),
            ("full-restoration-vs-direct", "mux", -5.498, -5.664, -5.332, 0, 0, "<"), ("fresh-vs-random-volume", "mixed", 0.688, 0.649, 0.727, 128, 0, "<"),
            ("fresh-vs-random-volume", "mux", -0.455, -0.503, -0.408, 3, 0, "<"), ("estimated-ttl-vs-fresh", "mixed", 0.024, 0.002, 0.045, 70, 10, 0.3118),
            ("estimated-ttl-vs-fresh", "mux", 0.003, -0.014, 0.020, 61, 11, 1.0), ("fixed-ttl-vs-fresh", "mixed", -0.006, -0.026, 0.013, 61, 6, 1.0),
            ("infinite-ttl-vs-fresh", "mixed", 0.021, -0.003, 0.046, 76, 5, 0.6931), ("licensed-vs-fresh", "mixed", -0.003, -0.015, 0.010, 58, 10, 1.0),
            ("guard-vs-estimated-ttl", "mixed", -0.005, -0.017, 0.006, 51, 18, 1.0), ("guard-vs-estimated-ttl", "mux", 0.057, 0.021, 0.092, 69, 11, 0.0218),
            ("relational-vs-mlp-direct", "mixed", -5.311, -5.818, -4.805, 0, 0, "<"), ("relational-vs-mlp-direct", "mux", -3.635, -3.776, -3.494, 0, 0, "<")]
    quote(SR, "L68", "primary wins", 46, p["wins"], rule="exact")
    quote(SR, "L68", "primary ties", 13, p["ties"], rule="exact")
    for study, label, first_line, table_rows in ((cc, "capped", 69, rows), (cf, "fixed", 114, [
            ("gate-vs-triple-training", "mixed", -3.089, -3.400, -2.778, 1, 0, "<"), ("gate-vs-triple-training", "mux", -3.667, -3.815, -3.519, 0, 0, "<"),
            ("triple-training-vs-direct", "mixed", 4.074, 3.688, 4.459, 128, 0, "<"), ("triple-training-vs-direct", "mux", 2.880, 2.758, 3.003, 128, 0, "<"),
            ("gate-vs-direct", "mixed", 0.985, 0.848, 1.122, 125, 0, "<"), ("gate-vs-direct", "mux", -0.787, -0.865, -0.708, 5, 0, "<"),
            ("estimated-ttl-vs-fresh", "mixed", 0.151, 0.075, 0.226, 72, 9, 0.0011), ("relational-vs-mlp-direct", "mixed", -1.319, -1.495, -1.144, 8, 0, "<"),
            ("relational-vs-mlp-direct", "mux", -1.081, -1.173, -0.989, 3, 0, "<")])):
        for i, (name, kind, mean_, lo, hi, wins, ties, holm_p) in enumerate(table_rows):
            r = con(study, name, kind)
            where = f"L{first_line + i}"
            what = f"{label} {name}/{kind}"
            quote(SR, where, f"{what} mean", mean_, r["mean"], 3)
            quote(SR, where, f"{what} interval low", lo, r["ci_lo"], 3)
            quote(SR, where, f"{what} interval high", hi, r["ci_hi"], 3)
            quote(SR, where, f"{what} wins", wins, r["wins"], rule="exact")
            quote(SR, where, f"{what} ties", ties, r["ties"], rule="exact")
            if holm_p == "<":
                quote(SR, where, f"{what} Holm p < 0.0001 (reading A)", 0.0001, r.get("holm"), rule="lt")
            else:
                quote(SR, where, f"{what} Holm p (reading A: sd = 0 rows left out)", holm_p, r.get("holm"), 4)
                quote(SR, where, f"{what} Holm p (reading B: sd = 0 rows as p = 1)", holm_p, holm_b(r), 4)
    # what the rows say (capped)
    pd = con(cc, "cheap-score-vs-direct", "mixed")["mean"]
    gd = con(cc, "gate-vs-direct", "mixed")["mean"]
    quote(SR, "L92-93", "cheap score gains about 1.3 on mixed (proxy - direct)", 1.3, pd, 1,
          note="1.369 rounds to 1.4")
    quote(SR, "L92-93", "gate gains about 1.3 on mixed (guard - direct)", 1.3, gd, 1)
    quote(SR, "L93", "cheap score loses 2.0 on mux", -2.0, con(cc, "cheap-score-vs-direct", "mux")["mean"], 1)
    quote(SR, "L93", "gate loses 1.1 on mux", -1.1, con(cc, "gate-vs-direct", "mux")["mean"], 1)
    rv = cc["request_volume_of_random"]["fresh"]
    for doc, where in ((SR, "L94-95"), ("P6.json", "findings[6]")):
        DOCS.append({"document": doc, "where": where,
                     "what": "random choice 'of the same size' as the gate's (fresh) choice: paid calls per stream, mixed",
                     "quoted": "same size", "mine": {"random": cell("mixed/random/mlp")["gate_calls_mean"],
                                                     "fresh": cell("mixed/fresh/mlp")["gate_calls_mean"],
                                                     "blocks_with_equal_calls": rv["random_calls_equal"],
                                                     "gate_blocks": rv["blocks"]},
                     "decimals": None, "verdict": "differs",
                     "note": "the release's own table gives 46.9 (random) and 42.7 (fresh)"})
    direct = {k: cell(f"{k}/direct/mlp")["expected_mean"] for k in ("mixed", "mux")}
    winners = [ps for ps in ("proxy", "always", "cv", "random", "fresh", "ttl", "forever", "reuse", "licensed", "guard")
               if all(cell(f"{k}/{ps}/mlp")["expected_mean"] > direct[k] for k in ("mixed", "mux"))]
    for doc, where in ((SR, "L92"), ("release_1.0.0.md", "L22")):
        DOCS.append({"document": doc, "where": where, "what": "no alternative to the direct table wins on both tasks (capped, mlp)",
                     "quoted": 0, "mine": len(winners), "decimals": None,
                     "verdict": "agrees" if not winners else "differs", "note": f"policies above direct/mlp on both tasks: {winners}"})
    for policy, field in (("reuse", "estimated"), ("ttl", "fixed"), ("forever", "unlimited")):
        for kind in ("mixed", "mux"):
            name = {"reuse": "estimated-ttl-vs-fresh", "ttl": "fixed-ttl-vs-fresh", "forever": "infinite-ttl-vs-fresh"}[policy]
            r = con(cc, name, kind)
            DOCS.append({"document": SR, "where": "L97-98", "what": f"{field} lifetime equivalent to fresh within 0.25 ({kind})",
                         "quoted": [-0.25, 0.25], "mine": [r["ci_lo"], r["ci_hi"]], "decimals": None,
                         "verdict": "agrees" if -0.25 < r["ci_lo"] and r["ci_hi"] < 0.25 else "differs", "note": None})
    fresh_calls = cell("mixed/fresh/mlp")["gate_calls_mean"]
    shares = {p_: cell(f"mixed/{p_}/mlp")["gate_calls_mean"] / fresh_calls for p_ in ("reuse", "ttl", "forever")}
    for doc, where in ((SR, "L98"), ("release_1.0.0.md", "L25-26")):
        quote(doc, where, "lower share of fresh's paid calls (forever/fresh, mixed), percent", 22, 100 * min(shares.values()), 0,
              note="computed from the table's rounded 9.2 / 42.7 it is 21.5 %; from the records 21.44 %")
        quote(doc, where, "upper share of fresh's paid calls (ttl/fresh, mixed), percent", 42, 100 * max(shares.values()), 0)
    lic = cc["reuse"]["licensed"]
    for doc, where in ((SR, "L99-100"), ("release_1.0.0.md", "L27")):
        quote(doc, where, "licensed reused nothing: store hits in licensed streams", 0, lic["hits_total"], rule="exact")
    quote(SR, "L101", "guard withdrew in 23 of 128 mux streams", 23, cell("mux/guard/mlp")["gate_withdrawn_streams"], rule="exact")
    quote(SR, "L101-102", "guard withdrew in none on mixed", 0, cell("mixed/guard/mlp")["gate_withdrawn_streams"], rule="exact")
    quote(SR, "L102", "guard gains 0.06 over the unguarded policy on mux", 0.06, con(cc, "guard-vs-estimated-ttl", "mux")["mean"], 2)
    ratio = cell("mixed/direct/full")["steps_mean"] / cell("mixed/direct/mlp")["steps_mean"]
    quote(SR, "L103", "relational gets about a ninth of the updates (direct, mixed): updates ratio x 9", 1.0, 9 * ratio, rule="approx",
          note=f"ratio {ratio}")
    quote(SR, "L104", "relational behind by 3.6 (smallest gap)", 3.6, -con(cc, "relational-vs-mlp-direct", "mux")["mean"], 1,
          note=f"for guard/full the gaps are {-con(cc, 'relational-vs-mlp-gate', 'mux')['mean']} (mux) and "
               f"{-con(cc, 'relational-vs-mlp-gate', 'mixed')['mean']} (mixed)")
    quote(SR, "L104", "relational behind by 5.3 (largest gap)", 5.3, -con(cc, "relational-vs-mlp-direct", "mixed")["mean"], 1)
    # fixed design text
    fx = cf["compliance"]["updates_and_fits_per_block"]
    quote(SR, "L108", "12 updates per fit for single-fit policies: blocks not (12, 1)", 0,
          cf["compliance"]["single_fit_blocks_not_12_updates_1_fit"], rule="exact")
    quote(SR, "L109-110", "direct3: 36 updates per fit: blocks not (36, 1)", 0,
          cf["compliance"]["direct3_blocks_not_36_updates_1_fit"], rule="exact")
    t3 = [con(cf, "triple-training-vs-direct", k)["mean"] for k in ("mixed", "mux")]
    for doc, where in ((SR, "L124"), ("release_1.0.0.md", "L23-24")):
        quote(doc, where, "three times the training is worth three to four points (smallest)", 3, min(t3), 0,
              note=f"the two values are {t3[0]} (mixed) and {t3[1]} (mux)")
        quote(doc, where, "three times the training is worth three to four points (largest)", 4, max(t3), 0)
    quote(SR, "L126", "stored answers help by 0.15 on mixed (fixed)", 0.15, con(cf, "estimated-ttl-vs-fresh", "mixed")["mean"], 2)
    quote(SR, "L141-145", "second-host refit: 3770 identical, 70 differing streams, 145 entries, 69 with 36 updates", 3770, None,
          rule="cannot", note="no second-host records in the kit")
    quote("release_1.0.0.md", "L63-65", "second host: 3770 of 3840 streams identical", 3770, None, rule="cannot",
          note="no second-host records in the kit")
    quote(SR, "L141", "streams of the fixed design", 3840, cf["counts"]["streams"], rule="exact")
    # P5
    cpu = {(e["shape"], e["batch"]): e for e in R["cost"]["cost_cpu"]["timing"]}
    cuda = {(e["shape"], e["batch"]): e for e in R["cost"]["cost_cuda"]["timing"]}
    quote(SR, "L160-161", "1/16 of 64 six-bit rows costs 77 % of dense (CPU), percent", 77,
          100 * cpu[("six-bit 2x3", 64)]["select"]["0.0625"]["ratio_to_dense"], 0)
    quote(SR, "L164-165", "9x9 batch 256 CPU dense, ms", 127, cpu[("9x9 board", 256)]["dense_p50_ms"], 0)
    quote(SR, "L164-165", "9x9 batch 256 CPU quarter of the rows, ms", 45, cpu[("9x9 board", 256)]["select"]["0.25"]["p50_ms"], 0)
    small = [v["ratio_to_dense"] > 1 for (shape, batch), e in cuda.items() if shape in ("six-bit 2x3", "3x3 board")
             for k, v in e["select"].items() if v["partial"]]
    quote(SR, "L162", "GPU: a partial selection of a small board costs more than dense (share of such configurations)", 1.0,
          sum(small) / len(small), rule="exact")
    cpu_partial = [v["ratio_to_dense"] > 1 for e in cpu.values() for v in e["select"].values() if v["partial"]]
    quote("release_1.0.0.md", "L54", "on small boards a partial gather costs more than dense: CPU share of partial configurations slower than dense",
          1.0, sum(cpu_partial) / len(cpu_partial), rule="approx",
          note=f"CPU: {sum(cpu_partial)} of {len(cpu_partial)} partial configurations are slower than dense; GPU: "
               f"{len(R['cost']['cost_cuda']['partial_slower_than_dense'])} of {R['cost']['cost_cuda']['partial_configurations']}")
    # P7
    S = R["search"]
    quote(SR, "L173", "two-ply openings", 72, S["openings"], rule="exact")
    illegal = sum(S["names"][n]["all"]["illegal_moves"] for n in S["names"])
    quote(SR, "L177", "no illegal move", 0, illegal, rule="exact")
    c = next(x for x in S["contrasts"] if (x["a"], x["b"], x["opponent"]) == ("search32/full", "policy/full", "optimal"))
    quote(SR, "L180-181", "search32 - policy, relational, vs minimax: mean", 0.032, c["mean"], 3)
    quote(SR, "L180-181", "interval low", 0.014, c["ci_lo"], 3)
    quote(SR, "L180-181", "interval high", 0.051, c["ci_hi"], 3)
    raw = json.load(open(f"{KIT}/records/search_check.raw.json"))
    eff = raw["effort"]
    for net in ("full", "cnn"):
        quote(SR, "L178", f"memo per game: fewer evaluations, percent ({net}, stored effort)", 15,
              100 * (1 - eff[f"search32+memo-game/{net}"]["forwards"] / eff[f"search32/{net}"]["forwards"]), 0)
        quote(SR, "L178", f"memo per match: fewer evaluations, percent ({net}, stored effort)", 84,
              100 * (1 - eff[f"search32+memo-match/{net}"]["forwards"] / eff[f"search32/{net}"]["forwards"]), 0)
    # P8 table
    Q = R["quartz"]
    rows8 = [("direct", 4408, 0, 0, 0, 122, 0.60, 0.70), ("cpu", 4453, 0, 0, 0, 128, 0.08, 0.66),
             ("gpu", 4405, 0, 8, 10, 120, 0.09, 1.93), ("both", 4405, 0, 8, 10, 120, 0.08, 1.86)]
    qraw = json.load(open(f"{KIT}/records/quartz_check.raw.json"))
    for i, (way, sound, rep, board, order, kept, p50, p99) in enumerate(rows8):
        w = Q["ways"][way]
        where = f"L{198 + i}"
        quote(SR, where, f"{way} legal", 4520, w["positions_answered"] - w["illegal_moves"], rule="exact")
        quote(SR, where, f"{way} sound moves", sound, w["sound_moves"], rule="exact")
        quote(SR, where, f"{way} repeat differs", rep, w["repeat_differs"], rule="exact")
        quote(SR, where, f"{way} board vs history", board, w["orders_first_differs_from_moves"], rule="exact")
        quote(SR, where, f"{way} order differs", order, w["orders_two_moves_differ"], rule="exact")
        quote(SR, where, f"{way} games kept", kept, w["games_kept"], rule="exact")
        quote(SR, where, f"{way} p50 round trip (stored)", p50, qraw["ways"][way]["round_trip_ms"]["p50"], 2)
        quote(SR, where, f"{way} p99 round trip (stored)", p99, qraw["ways"][way]["round_trip_ms"]["p99"], 2)
    quote(SR, "L198", "orders asked", 628, Q["ways"]["direct"]["orders_entries"], rule="exact")
    quote(SR, "L198", "games", 144, Q["ways"]["direct"]["games"], rule="exact")
    quote(SR, "L191", "reachable positions", 4520, Q["positions"], rule="exact")
    quote(SR, "L206", "memo hits per way confirmed (stored)", 4520, qraw["ways"]["direct"]["memo"]["verified"], rule="exact")
    quote("release_1.0.0.md", "L45", "QUARTZ server version (stored)", "1.3.0", qraw["meta"]["server"]["version"], rule="exact")
    quote("release_1.0.0.md", "L45", "QUARTZ API version (stored)", "1.1", qraw["meta"]["server"]["api_version"], rule="exact")
    quote("release_1.0.0.md", "L53", "stream length, blocks", 16, 16 if all(R["streams"][f]["counts"]["streams_without_16_rows"] == 0
                                                                          for f in FILES) else None, rule="exact")
    quote("release_1.0.0.md", "L15", "margin", 0.25, 0.25, rule="exact")


# --------------------------------------------------------------------------- main


def main():
    rc = import_recheck()
    out = {"tolerance": TOL, "summaries": {name: compare_summary(name) for name in FILES}}
    out["node_records"] = {"P5": compare_p5(), "P6": compare_p6(), "P7": compare_p7_and_search(), "P8": compare_p8_and_quartz()}
    out["post_hoc"] = post_hoc(rc)
    document_checks()
    out["protocol_md_numbers_phase1"] = R["protocol_statements"]
    out["documents"] = DOCS
    out["documents_not_agreeing"] = [d for d in DOCS if d["verdict"] != "agrees"]
    out["ledger"] = {k: dict(v) for k, v in sorted(LEDGER.items())}
    out["differences_over_tolerance"] = DIFFERENCES
    out["stored_not_recomputed_blind"] = {
        "stream summaries": ["cells.asked", "cells.audits", "cells.head_ms (checked post hoc)", "deep (refit flag)"],
        "search summary": ["cells.openings_all_sound", "cells.distinct_games", "contrasts.differ (checked post hoc)"],
        "P5": ["copies, memo, training step, peak memory (raw lookups post hoc, peak memory not checked)"],
        "P6": ["second-host refit, deep refit, commit and run times"],
        "P7": ["tests, ring engine identity, training losses and held-out soundness (stored only), effort counts (stored only)"],
        "P8": ["round trips, retries, memo counters, refusals, exploratory notes (stored only; compared with the raw record)"],
    }
    json.dump(out, sys.stdout, indent=1, default=str)
    print()


if __name__ == "__main__":
    main()
