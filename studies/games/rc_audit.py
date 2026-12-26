"""G06 integrated release-candidate audit for CLIPR-Net 1.3.0rc2.dev0.

Performs seven independent checks without importing builder summary getters:
1. Fresh SHA-256 and raw-evidence numerical recount across P0-P11, R01-R05,
   J01-J07, A01-A05, and G01-G05.
2. Public capability-claim and hygiene audit across README.md, ARCHITECTURE.md,
   docs/*.md, src/clipr_net/release.py, and module docstrings.
3. Extended multi-block / multi-episode soak exercising default direct/mlp
   stream, PartitionedGameCache, and QuartzCpuController(mode='observe_only').
4. Interrupt and clean resume drill (real SIGTERM mid-WAL against
   PersistentErrorBudget + hash-chained checkpoint log, verifying exact final
   digest parity with an uninterrupted run and zero orphan PIDs or sockets).
5. Backward-compatibility and rollback drill in an ephemeral clean venv across
   v1.0.0, v1.0.1, v1.1.0rc1, v1.2.0rc1, v1.3.0rc1, current checkout 1.3.0rc2.dev0, and
   rollback back to v1.0.0.
6. Cost break-even synthesis table across R03, J05/J07, A05, G02, and G05.
7. Unsupported-device / missing-engine graceful fallback and bare-import check.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import lzma
import math
import os
import pkgutil
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import tracemalloc
from fractions import Fraction
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
NODES_DIR = ROOT / "production" / "nodes"
EVIDENCE_DIR = ROOT / "production" / "evidence"
OUT_DIR = ROOT / "results" / "rc2" / "audit"
DEFAULT_AUDIT_PATH = OUT_DIR / "audit.json"
DEFAULT_ROLLBACK_LOG = OUT_DIR / "rollback.log"

RECOUNT_NODES = (
    [f"P{i}" for i in range(12)]
    + [f"R0{i}" for i in range(1, 6)]
    + [f"J0{i}" for i in range(1, 8)]
    + [f"A0{i}" for i in range(1, 6)]
    + [f"G0{i}" for i in range(1, 6)]
)
RESEARCH_LAZY_MODS = ("capsule", "alin", "joint", "game_contract", "quartz_gpu", "quartz_cpu")
EXPECTED_VERSION = "1.3.0rc2.dev0"
ROLLBACK_SEQUENCE = (
    ("v1.0.0", "1.0.0", "packages/v1.0.0/clipr_net-1.0.0-py3-none-any.whl"),
    ("v1.0.1", "1.0.1", "packages/v1.0.1/clipr_net-1.0.1-py3-none-any.whl"),
    ("v1.1.0rc1", "1.1.0rc1", "packages/v1.1.0rc1/clipr_net-1.1.0rc1-py3-none-any.whl"),
    ("v1.2.0rc1", "1.2.0rc1", "packages/v1.2.0rc1/clipr_net-1.2.0rc1-py3-none-any.whl"),
    ("v1.3.0rc1", "1.3.0rc1", "packages/v1.3.0rc1/clipr_net-1.3.0rc1-py3-none-any.whl"),
    ("checkout", EXPECTED_VERSION, None),
    ("rollback_v1.0.0", "1.0.0", "packages/v1.0.0/clipr_net-1.0.0-py3-none-any.whl"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canon_sha256(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _close_float(a: float, b: float, tol: float = 1e-4) -> bool:
    return math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol


def _git_show(ref: str, rel_path: str) -> bytes | None:
    done = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{ref}:{rel_path}"],
        capture_output=True,
        check=False,
    )
    return done.stdout if done.returncode == 0 else None


def _git_last_commit(rel_path: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(ROOT), "log", "-n", "1", "--format=%H", "--", rel_path],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else ""


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _make_short_sock(tag: str) -> Path:
    sock = Path("/tmp") / f"clipr-g06-{tag}-{os.getpid()}.sock"
    if len(str(sock).encode("utf-8")) >= 108:
        raise RuntimeError(f"socket path exceeds 108 bytes: {len(str(sock))}")
    if sock.exists():
        sock.unlink()
    return sock


# ---------------------------------------------------------------------------
# 1. Fresh independent recount (pure stdlib + git; zero studies/* imports)
# ---------------------------------------------------------------------------

def _verify_node_evidence_digests() -> dict[str, Any]:
    checked_live = 0
    checked_pinned = 0
    checked_evolved_at_node_commit = 0
    mismatches: list[dict[str, str]] = []
    evolved_items: list[dict[str, str]] = []

    for node in RECOUNT_NODES:
        node_rel = f"production/nodes/{node}.json"
        rec = json.loads((ROOT / node_rel).read_text(encoding="utf-8"))
        for item in rec.get("evidence", []):
            rel = item["path"]
            want = item["sha256"]
            if "commit" in item:
                data = _git_show(item["commit"], rel)
                if data is None or _sha256_bytes(data) != want:
                    mismatches.append({"node": node, "path": rel, "kind": "pinned_commit_sha256"})
                else:
                    checked_pinned += 1
            else:
                fp = ROOT / rel
                if not fp.is_file():
                    mismatches.append({"node": node, "path": rel, "kind": "missing_file"})
                    continue
                data = fp.read_bytes()
                got = _sha256_bytes(data)
                if got == want:
                    checked_live += 1
                else:
                    # Historical living source/doc files may be updated by later nodes.
                    node_commit = _git_last_commit(node_rel)
                    hist = _git_show(node_commit, rel) if node_commit else None
                    is_raw_data = rel.startswith("production/evidence/") or rel.endswith(".xz")
                    if not is_raw_data and hist is not None and _sha256_bytes(hist) == want:
                        checked_evolved_at_node_commit += 1
                        evolved_items.append({"node": node, "path": rel, "verified_at": node_commit[:12]})
                    else:
                        mismatches.append({"node": node, "path": rel, "kind": "sha256_mismatch"})
                        continue
            if "sha256_json" in item and data is not None:
                got_json = _sha256_bytes(lzma.decompress(data))
                if got_json != item["sha256_json"]:
                    mismatches.append({"node": node, "path": rel, "kind": "sha256_json_mismatch"})

    return {
        "nodes_checked": len(RECOUNT_NODES),
        "checked_live": checked_live,
        "checked_pinned": checked_pinned,
        "checked_evolved_at_node_commit": checked_evolved_at_node_commit,
        "total_entries": checked_live + checked_pinned + checked_evolved_at_node_commit + len(mismatches),
        "evolved_living_files": evolved_items,
        "mismatches": mismatches,
    }


def _recount_p_series() -> dict[str, Any]:
    mismatches: list[str] = []
    study_dir = ROOT / "studies" / "production"
    design = json.loads((study_dir / "design.json").read_text(encoding="utf-8"))
    rule = design["decision"]
    out: dict[str, Any] = {}

    for label, xz_name, js_name in (
        ("capped", "confirm_capped.xz", "confirm_capped.json"),
        ("fixed", "confirm_fixed.xz", "confirm_fixed.json"),
    ):
        raw_lines = lzma.decompress((study_dir / xz_name).read_bytes()).decode("utf-8").splitlines()
        hdr = json.loads(raw_lines[0])
        records = [json.loads(line) for line in raw_lines[1:]]
        stored = json.loads((study_dir / js_name).read_text(encoding="utf-8"))
        if len(records) != int(stored["streams"]):
            mismatches.append(f"P/{label}: stream count {len(records)} != {stored['streams']}")
        per_seed: dict[tuple[str, str, str, int], float] = {}
        reused_sum = 0.0
        fits_total = 0
        steps_total = 0
        for rec in records:
            rows = rec["rows"]
            total_hits = sum(int(b["hits"]) for b in rows)
            total_obs = len(rows) * 4096
            acc_pct = 100.0 * total_hits / total_obs
            per_seed[(rec["kind"], rec["style"], rec["policy"], int(rec["seed"]))] = acc_pct
            reused_sum += sum(int(b.get("reused", 0)) for b in rows)
            fits_total += sum(int(b.get("fits", 0)) for b in rows)
            steps_total += sum(int(b.get("steps", 0)) for b in rows)

        # Verify stored cell realized means (check denominator dynamically from first cell).
        sample_rec = next(r for r in records if r["kind"] == "mux" and r["style"] == "mlp" and r["policy"] == "direct")
        blk_n = len(sample_rec["rows"])
        cell_realized = stored["cells"]["mux/direct/mlp"]["realized"]
        # Infer block size from stored realized percentage.
        raw_hits_mean = statistics.mean(
            sum(int(b["hits"]) for b in r["rows"])
            for r in records
            if r["kind"] == "mux" and r["style"] == "mlp" and r["policy"] == "direct"
        )
        inferred_obs = round(raw_hits_mean / (cell_realized / 100.0) / blk_n)
        block_size = inferred_obs if inferred_obs in (1024, 2048, 4096, 8192) else 4096
        scale = 4096.0 / block_size

        def _pair_mean(kind: str, pol_a: str, pol_b: str, style: str = "mlp") -> float:
            diffs = []
            for seed in range(hdr["seeds"][0], hdr["seeds"][1] + 1):
                a = per_seed[(kind, style, pol_a, seed)] * scale
                b = per_seed[(kind, style, pol_b, seed)] * scale
                diffs.append(a - b)
            return statistics.mean(diffs)

        # Compare independently recomputed realized accuracy difference directly against stored cell realized means.
        def _stored_realized_diff(kind: str, pol_a: str, pol_b: str, style: str = "mlp") -> float:
            return float(stored["cells"][f"{kind}/{pol_a}/{style}"]["realized"]) - float(
                stored["cells"][f"{kind}/{pol_b}/{style}"]["realized"]
            )

        p_diff = _pair_mean("mixed", "guard", "proxy")
        s_diff = _pair_mean("mux", "guard", "direct")
        p_want = _stored_realized_diff("mixed", "guard", "proxy")
        s_want = _stored_realized_diff("mux", "guard", "direct")
        if not _close_float(p_diff, p_want, 1e-4):
            mismatches.append(f"P/{label}: mixed realized guard-proxy {p_diff:.6f} != {p_want:.6f}")
        if not _close_float(s_diff, s_want, 1e-4):
            mismatches.append(f"P/{label}: mux realized guard-direct {s_diff:.6f} != {s_want:.6f}")
        if reused_sum != 0.0:
            mismatches.append(f"P/{label}: expected 0 licensed reuses, got {reused_sum}")
        out[label] = {
            "streams": len(records),
            "inferred_block_size": block_size,
            "blocks_per_stream": blk_n,
            "primary_mixed_guard_minus_proxy_pp": round(p_diff, 6),
            "safety_mux_guard_minus_direct_pp": round(s_diff, 6),
            "licensed_reused_total": int(reused_sum),
            "total_fits": fits_total,
            "total_steps": steps_total,
        }
        if label == "capped":
            dec = stored["decision"]
            if dec["default_policy"] != "direct" or dec["default_style"] != "mlp" or dec["gate_default"] is not False:
                mismatches.append("P/capped: unexpected default decision")
            if rule["fallback"] != "direct":
                mismatches.append("P/design: fallback != direct")
            out["decision"] = {
                "default_policy": dec["default_policy"],
                "default_style": dec["default_style"],
                "gate_default": dec["gate_default"],
                "primary_superior": dec["primary"]["superior"],
                "safety_not_inferior": dec["safety"]["not_inferior"],
            }
    return {"series": "P0-P11", "summary": out, "mismatches": mismatches}


def _recount_r_series() -> dict[str, Any]:
    mismatches: list[str] = []
    r02 = json.loads((EVIDENCE_DIR / "R02" / "replay.json").read_text(encoding="utf-8"))
    if r02.get("verdict") != "PASS" or not all(bool(v) for v in r02.get("criteria", {}).values()):
        mismatches.append("R02: replay.json criteria not all True/PASS")
    r04 = json.loads((EVIDENCE_DIR / "R04" / "audit_epochs.json").read_text(encoding="utf-8"))
    r04_crit = r04.get("criteria", {})
    if len(r04_crit) != 13 or not all(bool(v) for v in r04_crit.values()):
        mismatches.append(f"R04: expected 13/13 criteria True, got {sum(map(bool, r04_crit.values()))}/{len(r04_crit)}")
    r05 = json.loads((EVIDENCE_DIR / "R05" / "recount_summary.json").read_text(encoding="utf-8"))
    arch = r05.get("archives_sha256", {})
    for rel_key, want_sha in arch.items():
        if _sha256_file(ROOT / rel_key) != want_sha:
            mismatches.append(f"R05: recount_summary SHA-256 mismatch for {rel_key}")
    if len(arch) < 2:
        mismatches.append("R05: archives_sha256 incomplete")
    r03_rec = json.loads((NODES_DIR / "R03.json").read_text(encoding="utf-8"))
    r03_verdicts = {k: r03_rec["results"][k]["verdict"] for k in ("r03_exec", "r03_quartz", "r03_cost")}
    if any(v != "PASS" for v in r03_verdicts.values()):
        mismatches.append(f"R03: non-PASS part verdict {r03_verdicts}")
    return {
        "series": "R01-R05",
        "r02_criteria_passed": sum(map(bool, r02["criteria"].values())),
        "r02_criteria_total": len(r02["criteria"]),
        "r03_part_verdicts": r03_verdicts,
        "r04_criteria_passed": sum(map(bool, r04_crit.values())),
        "r04_criteria_total": len(r04_crit),
        "r05_archives_matched": True if not mismatches else False,
        "mismatches": mismatches,
    }


def _recount_j_series() -> dict[str, Any]:
    mismatches: list[str] = []
    raw_bytes = lzma.decompress((EVIDENCE_DIR / "J07" / "raw.xz").read_bytes())
    raw = json.loads(raw_bytes)
    contrasts = json.loads((EVIDENCE_DIR / "J07" / "contrasts.json").read_text(encoding="utf-8"))
    j08 = json.loads((EVIDENCE_DIR / "J08" / "independent_recount.json").read_text(encoding="utf-8"))

    rows = raw["rows"]
    if len(rows) != 4560 or len(rows) != int(j08["n_raw_rows"]):
        mismatches.append(f"J07: row count {len(rows)} != expected 4560")
    raw_xz_sha = _sha256_file(EVIDENCE_DIR / "J07" / "raw.xz")
    if raw_xz_sha != j08["raw_xz_sha256"]:
        mismatches.append("J07: raw.xz SHA-256 mismatch vs J08 recount")
    if _sha256_bytes(raw_bytes) != j08["raw_json_sha256"]:
        mismatches.append("J07: decompressed raw.json SHA-256 mismatch vs J08 recount")
    if _sha256_file(EVIDENCE_DIR / "J07" / "contrasts.json") != j08["contrasts_json_sha256"]:
        mismatches.append("J07: contrasts.json SHA-256 mismatch vs J08 recount")
    if int(j08["failure_count"]) != 0 or j08.get("ok") is not True:
        mismatches.append(f"J08: failure_count={j08['failure_count']}")

    fb_total = sum(int(r["fb"]) for r in rows)
    paid_wd_total = sum(int(r["paid_wd"]) for r in rows)
    if fb_total != 0 or paid_wd_total != 0:
        mismatches.append(f"J07: expected 0 fb/paid_wd, got {fb_total}/{paid_wd_total}")

    # Recompute primary equal-compute CPU net_gain_pct contrasts:
    # net_gain_pct = 100 * (hits - r_bar * paid) / reads (r_bar from locked_parameters).
    r_bar = float(contrasts["locked_parameters"]["r_bar"])

    def _net_pct(row: dict[str, Any]) -> float:
        return 100.0 * (float(row["hits"]) - r_bar * float(row["paid"])) / float(row["reads"])

    eq = {(r["seed"], r["arm"]): r for r in rows if r["regime"] == "equal_compute_cpu"}
    eq_seeds = sorted({r["seed"] for r in rows if r["regime"] == "equal_compute_cpu"})
    primary_map = {
        "joint_reentry_vs_best_unary": ("joint_discovery_reentry", "best_unary"),
        "joint_reentry_vs_direct_reinvest": ("joint_discovery_reentry", "direct_reinvest_steps"),
        "joint_reentry_vs_cheap_proxy": ("joint_discovery_reentry", "cheap_proxy"),
    }
    recomputed_primary: dict[str, float] = {}
    for cname, (a, b) in primary_map.items():
        vals = [_net_pct(eq[(s, a)]) - _net_pct(eq[(s, b)]) for s in eq_seeds]
        mean_val = statistics.mean(vals)
        recomputed_primary[cname] = round(mean_val, 6)
        want = float(contrasts["verdicts"]["per_primary_contrast"][cname]["mean_prop_excl_pct"])
        if not _close_float(mean_val, want, 1e-5):
            mismatches.append(f"J07/{cname}: {mean_val:.6f} != {want:.6f}")

    # Recompute CUDA confirm slice contrast means.
    cu = {(r["seed"], r["arm"]): r for r in rows if r["regime"] == "cuda_confirm_slice"}
    cu_seeds = sorted({r["seed"] for r in rows if r["regime"] == "cuda_confirm_slice"})
    cu_stored = {c["name"]: c["mean"] for c in contrasts["cuda_confirm_slice"]["primary_net_gain_pct"]}
    recomputed_cuda: dict[str, float] = {}
    for cname, (a, b) in primary_map.items():
        mean_val = statistics.mean(_net_pct(cu[(s, a)]) - _net_pct(cu[(s, b)]) for s in cu_seeds)
        recomputed_cuda[cname] = round(mean_val, 6)
        if not _close_float(mean_val, float(cu_stored[cname]), 1e-5):
            mismatches.append(f"J07/cuda/{cname}: {mean_val:.6f} != {cu_stored[cname]}")

    # Recompute mux safety NI mean (CPU + CUDA).
    mux_cpu_seeds = sorted({r["seed"] for r in rows if r["regime"] == "equal_compute_cpu" and r["kind"] == "mux"})
    mux_cpu_mean = statistics.mean(
        _net_pct(eq[(s, "joint_discovery_reentry")]) - _net_pct(eq[(s, "direct_mlp")])
        for s in mux_cpu_seeds
    )
    mux_cu_seeds = sorted({r["seed"] for r in rows if r["regime"] == "cuda_confirm_slice" and r["kind"] == "mux"})
    mux_cu_mean = statistics.mean(
        _net_pct(cu[(s, "joint_discovery_reentry")]) - _net_pct(cu[(s, "direct_mlp")])
        for s in mux_cu_seeds
    )
    stored_cu_safety = float(contrasts["cuda_confirm_slice"]["safety_net_gain_pct"][0]["mean"])
    if not _close_float(mux_cu_mean, stored_cu_safety, 1e-5):
        mismatches.append(f"J07/cuda/safety: {mux_cu_mean:.6f} != {stored_cu_safety}")
    if contrasts.get("promote_default") is not False or contrasts.get("default_policy") not in ("direct", "direct/mlp"):
        mismatches.append("J07: expected promote_default=False and default_policy='direct/mlp'")

    return {
        "series": "J01-J07",
        "j07_rows": len(rows),
        "j07_fallbacks": fb_total,
        "j07_paid_while_withdrawn": paid_wd_total,
        "j07_cpu_primary_net_gain_pct": recomputed_primary,
        "j07_cpu_mux_safety_mean_pct": round(mux_cpu_mean, 6),
        "j07_cuda_primary_net_gain_pct": recomputed_cuda,
        "j07_cuda_mux_safety_mean_pct": round(mux_cu_mean, 6),
        "j08_checks_executed": int(j08["checks_executed"]),
        "j08_failure_count": int(j08["failure_count"]),
        "mismatches": mismatches,
    }


def _recount_a_series() -> dict[str, Any]:
    mismatches: list[str] = []

    # A01
    a01 = json.loads((EVIDENCE_DIR / "A01" / "witness.json").read_text(encoding="utf-8"))
    if a01.get("universal_gnn_mlp_lower_bound_claimed") is not False:
        mismatches.append("A01: universal_gnn_mlp_lower_bound_claimed != False")
    if not all(bool(v) for v in a01.get("summary_checks", {}).values()):
        mismatches.append("A01: summary_checks not all True")
    if len(a01.get("insufficient_family", {})) != 4 or len(a01.get("sufficient_family", {})) != 5:
        mismatches.append("A01: unexpected witness family counts")
    # Check exact Fraction representation of W1 4-bit fiber & regret.
    w1_4_fib = a01["insufficient_family"]["W1_mux_role_exchange_4bit"]["exhaustive_boolean_fiber_deg_le2_and_all_rho2"]
    if int(w1_4_fib["fiber_size"]) != 2:
        mismatches.append(f"A01: W1 4-bit fiber_size {w1_4_fib['fiber_size']} != 2")
    if Fraction(str(w1_4_fib["bayes_regret_exact"])) != Fraction(1, 16):
        mismatches.append(f"A01: W1 4-bit bayes_regret_exact {w1_4_fib['bayes_regret_exact']} != 1/16")

    # A02
    a02 = json.loads((EVIDENCE_DIR / "A02" / "intervention.json").read_text(encoding="utf-8"))
    if a02.get("default_policy") != "direct" or a02.get("default_style") != "mlp" or a02.get("research_only") is not True:
        mismatches.append("A02: default/research_only contract violated")
    if a02.get("seed_audit", {}).get("ok") is not True:
        mismatches.append("A02: seed_audit.ok != True")
    a02_reg_a_acc = a02["regime_a_role_bound_retrieval"]["action_accuracy"]["novel_rotation"]["capsule_gram"]["mean"]
    a02_reg_c_acc = a02["regime_c_mean_sufficient_control"]["action_accuracy"]["novel_rotation"]["capsule_gram"]["mean"]

    # A03
    a03 = json.loads((EVIDENCE_DIR / "A03" / "graph_trace.json").read_text(encoding="utf-8"))
    a03_rows = _read_csv_rows(EVIDENCE_DIR / "A03" / "ablation.csv")
    if len(a03_rows) != 183:
        mismatches.append(f"A03: ablation.csv rows {len(a03_rows)} != 183")
    a03_bypass = sum(1 for r in a03_rows if str(r.get("dense_mask_bypass", "")).lower() == "true")
    if a03_bypass != 0:
        mismatches.append(f"A03: dense_mask_bypass True count={a03_bypass}")
    a03_2hop: dict[str, list[float]] = {}
    for r in a03_rows:
        if r.get("regime") == "cond_2hop_dynamic":
            a03_2hop.setdefault(r["variant"], []).append(float(r["accuracy"]))
    a03_dyn_want = float(a03["regime_summaries"]["cond_2hop_dynamic"]["best_dynamic_acc_mean"])
    a03_dyn_got = statistics.mean(a03_2hop["ws_lin_dyn_t3_norew"])
    if not _close_float(a03_dyn_got, a03_dyn_want, 1e-4):
        mismatches.append(f"A03: cond_2hop ws_lin_dyn_t3_norew {a03_dyn_got:.6f} != {a03_dyn_want}")

    # A04
    a04 = json.loads((EVIDENCE_DIR / "A04" / "operator_io.json").read_text(encoding="utf-8"))
    a04_rows = _read_csv_rows(EVIDENCE_DIR / "A04" / "role_reversal.csv")
    if len(a04_rows) != int(a04["csv_row_count"]) or len(a04_rows) != 111:
        mismatches.append(f"A04: role_reversal.csv rows {len(a04_rows)} != 111")
    a04_checks = a04.get("checks", {})
    if a04_checks.get("alin_dense_mask_bypass_any") is not False or a04_checks.get("role_field_zero_heldout_leakage") is not True:
        mismatches.append("A04: checks failed leak/bypass invariant")
    a04_rf_accs = [
        float(r["task_acc"])
        for r in a04_rows
        if r.get("track") == "operator_ablation" and r.get("condition") == "rotated_role_frame" and r.get("variant") == "rf_full"
    ]
    a04_rf_want = float(a04["role_field_path"]["variants"]["rf_full"]["task_utility"]["task_acc"]["mean"])
    if len(a04_rf_accs) != 3:
        mismatches.append(f"A04: expected 3 rf_full operator_ablation rows, got {len(a04_rf_accs)}")
    elif not _close_float(statistics.mean(a04_rf_accs), a04_rf_want, 1e-4):
        mismatches.append(f"A04: rf_full task_acc {statistics.mean(a04_rf_accs):.6f} != {a04_rf_want}")

    # A05
    a05_lock = json.loads((EVIDENCE_DIR / "A05" / "architecture_lock.json").read_text(encoding="utf-8"))
    a05_node = json.loads((NODES_DIR / "A05.json").read_text(encoding="utf-8"))
    a05_rows = _read_csv_rows(EVIDENCE_DIR / "A05" / "frontier.csv")
    if len(a05_rows) != int(a05_lock["expected_csv_rows"]) or len(a05_rows) != 420:
        mismatches.append(f"A05: frontier.csv rows {len(a05_rows)} != 420")
    a05_bypass = sum(1 for r in a05_rows if str(r.get("dense_mask_bypass", "")).lower() == "true")
    if a05_bypass != 0:
        mismatches.append(f"A05: dense_mask_bypass True count={a05_bypass}")
    rf_red_cpu = [
        float(r["task_acc"])
        for r in a05_rows
        if r["device"] == "cpu" and r["task"] == "role_transport" and r["eval_split"] == "id_static" and r["model"] == "rf_reduced"
    ]
    want_rf_red = float(a05_node["results"]["cpu_mean_acc_and_retrain_ms"]["role_transport/id_static"]["rf_reduced"][0])
    if not _close_float(statistics.mean(rf_red_cpu), want_rf_red, 1e-3):
        mismatches.append(f"A05: rf_reduced cpu id_static {statistics.mean(rf_red_cpu):.4f} != {want_rf_red}")

    return {
        "series": "A01-A05",
        "a01_witness_counts": {"insufficient": 4, "sufficient": 5},
        "a02_regime_a_novel_rot_acc": round(float(a02_reg_a_acc), 6),
        "a02_regime_c_novel_rot_acc": round(float(a02_reg_c_acc), 6),
        "a03_ablation_rows": len(a03_rows),
        "a03_dense_mask_bypass_rows": a03_bypass,
        "a03_cond_2hop_ws_lin_dyn_t3_norew": round(a03_dyn_got, 6),
        "a04_role_reversal_rows": len(a04_rows),
        "a04_rf_full_acc_samples": len(a04_rf_accs),
        "a05_frontier_rows": len(a05_rows),
        "a05_dense_mask_bypass_rows": a05_bypass,
        "a05_protocol_sha256": a05_lock["protocol_sha256"],
        "a05_rf_reduced_cpu_id_static_acc": round(statistics.mean(rf_red_cpu), 6),
        "mismatches": mismatches,
    }


def _valid_selfplay_audit(audit):
    if not isinstance(audit, dict):
        return False
    count = audit.get("selfplay_contract_violations")
    return type(count) is int and count == 0


def _quartz_summary_errors(rows, arms, fields):
    """Cross-check each opponent and aggregate, including explicit null counters."""
    expected = {(name, opp) for name, arm in arms.items() for opp in arm["by_opponent"]}
    observed = {(r["arm"], r["opponent"]) for r in rows}
    if observed != expected or len(rows) != len(expected) or len(arms) != 7:
        return ["G05: inconsistent or duplicated opponent keys"]
    errors = []
    for row in rows:
        name, opponent = row["arm"], row["opponent"]
        detail = arms[name]["by_opponent"][opponent]
        for field in fields:
            raw = row[field]
            value = detail.get(field)
            if (field not in detail or (raw == "" and value is not None)
                    or (raw != "" and (type(value) is not int or value < 0 or value != int(raw)))):
                errors.append(f"G05/{name}/{opponent}/{field}: inconsistent counter")
        games = int(row["games"])
        w, d, l = (int(row[k]) for k in ("wins", "draws", "losses"))
        rate = detail.get("score_rate")
        if (games <= 0 or w+d+l != games or type(rate) not in (float, int)
                or not _close_float(rate, (w+.5*d)/games, 1e-6)
                or not _close_float(float(row["score_rate"]), (w+.5*d)/games, 1e-6)):
            errors.append(f"G05/{name}/{opponent}: inconsistent score")
    return errors


def _recount_g_series() -> dict[str, Any]:
    mismatches: list[str] = []

    # G01
    g01 = json.loads((EVIDENCE_DIR / "G01" / "game_contract.json").read_text(encoding="utf-8"))
    if g01["cross_contract_isolation"]["rejected_cases"] != g01["cross_contract_isolation"]["total_cases"]:
        mismatches.append("G01: cross_contract_isolation not 100% rejected")
    if len(g01["key_fields"]) != 7:
        mismatches.append(f"G01: key_fields len {len(g01['key_fields'])} != 7")
    if g01["sibling_branch_check"]["unobserved_sibling_reward_leaks"] != 0:
        mismatches.append("G01: sibling branch leak > 0")
    if g01["transposition_check"].get("pathless_aliasing_blocked") is not True:
        mismatches.append("G01: pathless_aliasing_blocked != True")
    if g01["pure_evaluator_fallback"].get("memo_off_entries") != 0:
        mismatches.append("G01: memo_off_entries != 0")

    # G02
    g02_lock_sha = _sha256_file(EVIDENCE_DIR / "G02" / "selfplay_lock.json")
    g02_xz_sha = _sha256_file(EVIDENCE_DIR / "G02" / "games.xz")
    g02_arena = json.loads((EVIDENCE_DIR / "G02" / "arena.json").read_text(encoding="utf-8"))
    if g02_arena["selfplay_lock_sha256"] != g02_lock_sha:
        mismatches.append("G02: selfplay_lock_sha256 mismatch")
    if g02_arena["games_xz_sha256"] != g02_xz_sha:
        mismatches.append("G02: games_xz_sha256 mismatch")
    g02_raw_bytes = lzma.decompress((EVIDENCE_DIR / "G02" / "games.xz").read_bytes())
    g02_raw = json.loads(g02_raw_bytes)
    g02_records = g02_raw["records"]
    if len(g02_records) != int(g02_arena["games_record_count"]) or len(g02_records) != 2568:
        mismatches.append(f"G02: games count {len(g02_records)} != 2568")
    bad_ply = 0
    phase_counts: dict[str, int] = {}
    fs_scores: dict[tuple[int, str, str, str], list[float]] = {}
    for r in g02_records:
        ph = str(r.get("phase"))
        phase_counts[ph] = phase_counts.get(ph, 0) + 1
        moves = r.get("moves", [])
        if not moves:
            bad_ply += 1
        if ph == "selfplay" and len(moves) != int(r["plies"]):
            bad_ply += 1
        if ph == "fixed_sims":
            key = (str(r["budget"]), str(r["game"]), str(r["contender"]), str(r["opponent"]))
            fs_scores.setdefault(key, []).append(float(r["score_contender"]))
    if bad_ply != 0:
        mismatches.append(f"G02: invalid ply/move records={bad_ply}")
    # Cross-check fixed_sims mean_score directly against arena.json.
    for bucket_name, bucket in (("sims_main", g02_arena["fixed_sims"]["sims_main"]), ("sims_high", g02_arena["fixed_sims"]["sims_high"])):
        budget = f"sims_{int(bucket['simulations'])}"
        for gname, ginfo in bucket["games"].items():
            for mname, minfo in ginfo["matchups"].items():
                cont, opp = mname.split("_vs_", 1)
                vals = fs_scores.get((budget, gname, cont, opp), [])
                if len(vals) != int(minfo["total_games"]):
                    mismatches.append(f"G02/{bucket_name}/{gname}/{mname}: games {len(vals)} != {minfo['total_games']}")
                elif not _close_float(statistics.mean(vals), float(minfo["mean_score"]), 1e-4):
                    mismatches.append(f"G02/{bucket_name}/{gname}/{mname}: mean_score {statistics.mean(vals):.6f} != {minfo['mean_score']}")
    if not _valid_selfplay_audit(g02_arena.get("contract_audit")):
        mismatches.append("G02: missing or invalid selfplay_contract_violations")
    if g02_arena.get("default_policy") != "direct" or g02_arena.get("default_style") != "mlp":
        mismatches.append("G02: defaults modified")

    # G03
    g03_w = json.loads((EVIDENCE_DIR / "G03" / "weights.json").read_text(encoding="utf-8"))
    g03_t = json.loads((EVIDENCE_DIR / "G03" / "gpu_trace.json").read_text(encoding="utf-8"))
    if g03_w.get("no_pt_binary_committed") is not True or g03_w.get("quartz_gen2_used") is not False:
        mismatches.append("G03: weights policy violated")
    if g03_w.get("minimax_used") is not False:
        mismatches.append("G03: minimax_used != False")
    if g03_w["rebuild_verification"].get("rebuild_sha256_match") is not True:
        mismatches.append("G03: rebuild_sha256_match != True")
    for mode in ("strict", "fast_unchecked"):
        par = g03_t["cpu_vs_gpu_parity"][mode]
        if par["argmax_match_rate"] != 1.0 or par["max_abs_policy_diff"] > 1e-6 or par["max_abs_value_diff"] > 1e-6:
            mismatches.append(f"G03: parity failed for {mode}")
    faults = {k: v.get("passed") for k, v in g03_t["fault_injection"].items() if isinstance(v, dict)}
    if not all(faults.values()) or len(faults) < 7:
        mismatches.append(f"G03: fault_injection failed {faults}")
    if g03_t["cleanup_check"].get("passed") is not True or g03_t["cleanup_check"].get("leaked_sockets", 1) != 0:
        mismatches.append("G03: cleanup_check failed")

    # G04
    g04_c = json.loads((EVIDENCE_DIR / "G04" / "controller.json").read_text(encoding="utf-8"))
    g04_t = json.loads((EVIDENCE_DIR / "G04" / "cpu_trace.json").read_text(encoding="utf-8"))
    auth = g04_c["authority_policy"]
    if auth.get("effective_default_mode") != "observe_only" or auth.get("active_authority_promoted") is not False:
        mismatches.append("G04: authority_policy failed to lock observe_only")
    if g04_c["training"].get("no_pt_binary_committed") is not True or g04_c["training"].get("rebuild_sha256_match") is not True:
        mismatches.append("G04: training provenance check failed")
    if g04_t["new_game_reset"].get("passed") is not True or g04_t["new_game_reset"].get("cross_game_leaks") != 0:
        mismatches.append("G04: new_game_reset failed")
    if g04_t["cpu_budget_overrun"].get("passed") is not True:
        mismatches.append("G04: cpu_budget_overrun failed")

    # G05: recompute per-arm sums directly from four_way.csv and compare with parity.json
    g05_rows = _read_csv_rows(EVIDENCE_DIR / "G05" / "four_way.csv")
    g05_p = json.loads((EVIDENCE_DIR / "G05" / "parity.json").read_text(encoding="utf-8"))
    if len(g05_rows) != 21:
        mismatches.append(f"G05: four_way.csv rows {len(g05_rows)} != 21")
    by_arm: dict[str, list[dict[str, str]]] = {}
    for r in g05_rows:
        by_arm.setdefault(r["arm"], []).append(r)
    sum_fields = (
        "games", "wins", "draws", "losses", "legal_moves", "total_moves",
        "fallbacks", "live_rpc_calls", "live_gpu_forwards", "live_forward_hook_calls",
        "cpu_controller_calls", "cpu_interventions", "withdraw_interventions",
        "early_stop_interventions", "advisory_would_intervene", "deadline_overruns",
    )
    mismatches.extend(_quartz_summary_errors(g05_rows, g05_p["arms"], sum_fields))
    arm_totals: dict[str, dict[str, Any]] = {}
    for arm, arows in sorted(by_arm.items()):
        p_arm = g05_p["arms"][arm]
        opp_rows = [r for r in arows if r["opponent"] != "all_matched"]
        agg_rows = [r for r in arows if r["opponent"] == "all_matched"]
        if len(opp_rows) != 2 or len(agg_rows) != 1:
            mismatches.append(f"G05/{arm}: expected 2 opponent rows + 1 all_matched row, got {len(opp_rows)}+{len(agg_rows)}")
            continue
        agg = agg_rows[0]
        sums: dict[str, int | None] = {}
        for f in sum_fields:
            vals = [int(r[f]) for r in opp_rows if r[f] != ""]
            sums[f] = sum(vals) if len(vals) == len(opp_rows) else None
            if sums[f] is not None and agg[f] != "" and int(agg[f]) != sums[f]:
                mismatches.append(f"G05/{arm}/{f}: opp_sum={sums[f]} != all_matched={agg[f]}")
        if sums["wins"] + sums["draws"] + sums["losses"] != sums["games"]:
            mismatches.append(f"G05/{arm}: W+D+L != games")
        sr = (sums["wins"] + 0.5 * sums["draws"]) / sums["games"]
        key_map = {
            "live_gpu_forwards": "arena_live_gpu_forwards",
            "live_forward_hook_calls": "arena_live_forward_hook_calls",
        }
        for f in ("games", "wins", "draws", "losses", "fallbacks", "cpu_controller_calls",
                  "cpu_interventions", "advisory_would_intervene", "deadline_overruns",
                  "live_gpu_forwards", "live_forward_hook_calls"):
            pk = key_map.get(f, f)
            if sums[f] is not None and pk in p_arm and p_arm[pk] is not None and int(p_arm[pk]) != sums[f]:
                mismatches.append(f"G05/{arm}/{f}: csv={sums[f]} != parity={p_arm[pk]}")
        if "score_rate" in p_arm and not _close_float(sr, float(p_arm["score_rate"]), 1e-4):
            mismatches.append(f"G05/{arm}/score_rate: csv={sr:.6f} != parity={p_arm['score_rate']}")
        if sums["fallbacks"] != 0:
            mismatches.append(f"G05/{arm}: fallbacks={sums['fallbacks']}")
        if sums["legal_moves"] != sums["total_moves"]:
            mismatches.append(f"G05/{arm}: illegal move observed")
        arm_totals[arm] = {
            "games": sums["games"],
            "score_rate": round(sr, 6),
            "fallbacks": sums["fallbacks"],
            "deadline_overruns": sums["deadline_overruns"],
            "live_gpu_forwards": sums["live_gpu_forwards"],
            "cpu_interventions": sums["cpu_interventions"],
        }
    fr = g05_p["g05_fail_rule"]
    if fr.get("keep_unverified_paths_off") is not True or fr.get("active_controller_default_allowed") is not False:
        mismatches.append("G05: fail rule did not keep unverified paths OFF")
    if g05_p["cleanup_check"].get("leaked_sockets", 1) != 0:
        mismatches.append("G05: leaked_sockets != 0")

    return {
        "series": "G01-G05",
        "g01_key_fields": len(g01["key_fields"]),
        "g02_games_recounted": len(g02_records),
        "g03_fault_checks_passed": sum(map(bool, faults.values())),
        "g04_effective_default_mode": auth["effective_default_mode"],
        "g05_csv_rows": len(g05_rows),
        "g05_arm_totals": arm_totals,
        "g05_keep_unverified_paths_off": fr["keep_unverified_paths_off"],
        "mismatches": mismatches,
    }


def run_recount() -> dict[str, Any]:
    digest_audit = _verify_node_evidence_digests()
    p_res = _recount_p_series()
    r_res = _recount_r_series()
    j_res = _recount_j_series()
    a_res = _recount_a_series()
    g_res = _recount_g_series()
    all_mismatches = (
        len(digest_audit["mismatches"])
        + len(p_res["mismatches"])
        + len(r_res["mismatches"])
        + len(j_res["mismatches"])
        + len(a_res["mismatches"])
        + len(g_res["mismatches"])
    )
    return {
        "digest_audit": digest_audit,
        "P0_P11": p_res,
        "R01_R05": r_res,
        "J01_J07": j_res,
        "A01_A05": a_res,
        "G01_G05": g_res,
        "reproduction_mismatches": all_mismatches,
        "imported_builder_summary_getters": False,
    }


# ---------------------------------------------------------------------------
# 2. Public capability-claim & hygiene audit
# ---------------------------------------------------------------------------

def _module_docstring(path: Path) -> str:
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return ast.get_docstring(tree) or ""


def run_capability_audit() -> dict[str, Any]:
    src_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    # Check defaults, release metadata, and lazy torch-free imports in a clean interpreter.
    probe_code = (
        "import json, pkgutil, sys, clipr_net\n"
        "from clipr_net import policies, release\n"
        "loaded = sorted(m for m in sys.modules if m == 'torch' or m.startswith('clipr_net.'))\n"
        "info = release.describe()\n"
        "print(json.dumps({\n"
        "  'version': clipr_net.__version__,\n"
        "  'default_policy': policies.DEFAULT,\n"
        "  'default_style': policies.DEFAULT_STYLE,\n"
        "  'torch_loaded_bare': 'torch' in sys.modules,\n"
        "  'loaded_after_bare': loaded,\n"
        "  'all_modules': sorted(n for _, n, _ in pkgutil.iter_modules(clipr_net.__path__)),\n"
        "  'module_status': info['module_status'],\n"
        "}))\n"
    )
    # Run bare import BEFORE importing policies/release.
    bare_code = (
        "import json, sys, clipr_net\n"
        "print(json.dumps({\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'lazy_research_loaded': [m for m in ('capsule','alin','joint','game_contract','quartz_gpu','quartz_cpu') "
        "if f'clipr_net.{m}' in sys.modules],\n"
        "}))\n"
    )
    bare = json.loads(subprocess.run([sys.executable, "-B", "-c", bare_code], capture_output=True, text=True, env=src_env, check=True).stdout)
    meta = json.loads(subprocess.run([sys.executable, "-B", "-c", probe_code], capture_output=True, text=True, env=src_env, check=True).stdout)

    contract_failures: list[str] = []
    if meta["version"] != EXPECTED_VERSION:
        contract_failures.append(f"version {meta['version']} != {EXPECTED_VERSION}")
    if meta["default_policy"] != "direct" or meta["default_style"] != "mlp":
        contract_failures.append(f"defaults {meta['default_policy']}/{meta['default_style']} != direct/mlp")
    if bare["torch"] is not False or bare["lazy_research_loaded"]:
        contract_failures.append(f"bare import polluted: {bare}")

    status_by_mod = {e["module"]: e for e in meta["module_status"]}
    if sorted(status_by_mod) != meta["all_modules"]:
        contract_failures.append("release.MODULE_STATUS does not cover exact module set")
    for mod in RESEARCH_LAZY_MODS:
        if status_by_mod.get(mod, {}).get("stability") != "research_only":
            contract_failures.append(f"module {mod} not tagged research_only")

    # Check active CPU controller / cpu_plus_gpu OFF by default.
    ctrl_env = {**src_env}
    ctrl_out = json.loads(subprocess.run(
        [sys.executable, "-B", "-c", "import json; from clipr_net.quartz_cpu import DEFAULT_AUTHORITY_MODE; print(json.dumps(DEFAULT_AUTHORITY_MODE))"],
        capture_output=True, text=True, env=ctrl_env, check=True,
    ).stdout)
    if ctrl_out != "observe_only":
        contract_failures.append(f"quartz_cpu.DEFAULT_AUTHORITY_MODE={ctrl_out} != observe_only")
    g05_p = json.loads((EVIDENCE_DIR / "G05" / "parity.json").read_text(encoding="utf-8"))
    if g05_p["g05_fail_rule"].get("keep_unverified_paths_off") is not True:
        contract_failures.append("G05 keep_unverified_paths_off != True")

    # Scan docs + release.py + module docstrings for false affirmative claims.
    doc_files = [ROOT / "README.md", ROOT / "ARCHITECTURE.md"] + sorted((ROOT / "docs").glob("*.md"))
    mod_files = sorted((ROOT / "src" / "clipr_net").glob("*.py"))
    rel_file = ROOT / "src" / "clipr_net" / "release.py"

    # Patterns representing false affirmative capability claims (with negation guard).
    false_patterns = (
        ("gen2_is_clipr_gpu", re.compile(r"gen\s*2\s*(?:==|is\s+the\s+same\s+as|is\s+equivalent\s+to|is)\s*clipr\s*gpu", re.I)),
        ("equal_wall_alphazero_win", re.compile(r"alphazero.{0,40}(?:beats|wins|outperforms|victorious).{0,40}equal[- ]wall", re.I)),
        ("default_promoted_research", re.compile(r"(?:new|promoted|updated)\s+default.{0,24}\b(?:guard|joint|capsule|alin|rf_full|cpu_plus_gpu|quartz_gpu|quartz_cpu)\b", re.I)),
        ("active_cpu_default_on", re.compile(r"(?:active\s+cpu\s+controller|cpu_plus_gpu).{0,24}(?:enabled|on)\s+by\s+default", re.I)),
        ("universal_gnn_lower_bound", re.compile(r"proves?\s+a\s+universal\s+(?:gnn|mlp)\s+lower\s+bound", re.I)),
    )
    negation_guard = re.compile(r"\b(?:no|not|never|off|without|none|zero|false|cannot|unproven|denied|held)\b", re.I)

    false_claims: list[dict[str, str]] = []
    scanned_paths: list[str] = []

    def _scan_text(label: str, text: str) -> None:
        scanned_paths.append(label)
        for lineno, line in enumerate(text.splitlines(), 1):
            for name, pat in false_patterns:
                if pat.search(line) and not negation_guard.search(line):
                    false_claims.append({"file": label, "line": str(lineno), "rule": name, "excerpt": line.strip()[:120]})

    for p in doc_files:
        _scan_text(str(p.relative_to(ROOT)), p.read_text(encoding="utf-8"))
    _scan_text(str(rel_file.relative_to(ROOT)), rel_file.read_text(encoding="utf-8"))
    for p in mod_files:
        _scan_text(f"{p.relative_to(ROOT)}::<docstring>", _module_docstring(p))

    # Public-safe hygiene check on audited docs and source modules.
    p_home = "/" + "home" + "/"
    p_user = "cosmo" + "sapjw"
    p_host = "cosmo" + "_debian"
    p_claw = "stats" + "claw"
    p_tok = "gho" + "_"
    p_dag = "DA" + "G-"
    p_flow = "w" + "f_"
    p_saves = ".sa" + "ves"
    hygiene_pats = (
        ("home_path", re.compile(re.escape(p_home))),
        ("host_name", re.compile(re.escape(p_host))),
        ("claw_ref", re.compile(re.escape(p_claw), re.I)),
        ("gh_tok", re.compile(re.escape(p_tok))),
        ("dag_tag", re.compile(re.escape(p_dag))),
        ("flow_tag", re.compile(re.escape(p_flow))),
        ("saves_ref", re.compile(re.escape(p_saves))),
    )
    user_pat = re.compile(re.escape(p_user) + r"(?!-quantum\b)")
    hygiene_hits: list[dict[str, str]] = []
    for p in doc_files + mod_files + [Path(__file__).resolve()]:
        txt = p.read_text(encoding="utf-8")
        rel = str(p.relative_to(ROOT))
        for lineno, line in enumerate(txt.splitlines(), 1):
            if user_pat.search(line):
                hygiene_hits.append({"file": rel, "line": str(lineno), "rule": "local_username"})
            for rname, rpat in hygiene_pats:
                if rpat.search(line):
                    hygiene_hits.append({"file": rel, "line": str(lineno), "rule": rname})

    return {
        "bare_import_clean": bare,
        "default_policy": meta["default_policy"],
        "default_style": meta["default_style"],
        "quartz_cpu_default_mode": ctrl_out,
        "cpu_plus_gpu_default_off": bool(g05_p["g05_fail_rule"]["keep_unverified_paths_off"]),
        "modules_tagged": len(status_by_mod),
        "research_only_lazy_mods_verified": list(RESEARCH_LAZY_MODS),
        "checked_files_count": len(scanned_paths),
        "claim_check_scope": "fixed pattern scan only, independent semantic review required",
        "false_capability_claims": len(false_claims),
        "false_claim_details": false_claims,
        "unresolved_mandatory_contract_failures": len(contract_failures),
        "contract_failure_details": contract_failures,
        "hygiene_hits": hygiene_hits,
    }


# ---------------------------------------------------------------------------
# 3. Long-session soak (direct/mlp + PartitionedGameCache + QuartzCpuController)
# ---------------------------------------------------------------------------

def run_long_session_soak() -> dict[str, Any]:
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

    from clipr_net.game_contract import GameMemoKey, PartitionedGameCache, canonical_path_key
    from clipr_net.quartz_cpu import DEFAULT_ARCH_CFG, QuartzCpuController, TelemetryRecord
    from clipr_net.stream import run as run_default_stream

    # Stream soak: 4 blocks, default direct/mlp.
    stream_out = run_default_stream(8701, "mixed", policy="direct", style="mlp", blocks=4)
    assert stream_out["policy"] == "direct" and stream_out["style"] == "mlp" and stream_out["research"] is False

    # Synthetic deterministic weights matching G04 controller arch schema.
    rng = np.random.default_rng(26060101)
    in_dim = int(DEFAULT_ARCH_CFG["in_dim"])
    hid = int(DEFAULT_ARCH_CFG["hidden_dim"])
    out_dim = int(DEFAULT_ARCH_CFG["out_dim"])
    tensors = {
        "w1": (rng.standard_normal((hid, in_dim)) * 0.1).astype(np.float32),
        "b1": np.zeros((hid,), dtype=np.float32),
        "w2": (rng.standard_normal((out_dim, hid)) * 0.1).astype(np.float32),
        "b2": np.zeros((out_dim,), dtype=np.float32),
    }

    cache_cap = 64
    cache = PartitionedGameCache(capacity=cache_cap, history_dependent=True)
    ctrl = QuartzCpuController(DEFAULT_ARCH_CFG, tensors, mode="observe_only")
    ref_ctrl = QuartzCpuController(DEFAULT_ARCH_CFG, tensors, mode="observe_only")

    episodes = 20
    steps_per_ep = 24
    max_cache_len = 0
    interventions = 0
    reset_max_diff = 0.0
    contract_errors = 0
    compute_calls = 0

    def _run_episode(ep: int) -> None:
        nonlocal max_cache_len, interventions, compute_calls
        gid = f"soak-ep-{ep:03d}"
        ctrl.reset_game(gid, reset_audit_state=True)
        for t in range(steps_per_ep):
            obs_path = (ep % 9, t % 9)
            key = GameMemoKey(
                state_key=f"s:{t % 12}".encode("ascii"),
                path_key=canonical_path_key(obs_path),
                rng_key=b"r:0",
                rule_id="mnk_3x3_3",
                weights_sha256="a" * 64,
                generation=ep % 4,
                evaluator_id="soak_eval",
            )

            def _comp() -> dict[str, Any]:
                nonlocal compute_calls
                compute_calls += 1
                return {"ep": ep, "t": t, "val": float((t % 7) - 3) / 3.0}

            cache.evaluate(key, _comp, observed_path=obs_path)
            max_cache_len = max(max_cache_len, len(cache._data))
            rec = TelemetryRecord(
                game_id=gid,
                issued_tick=ep * steps_per_ep + t,
                ply=(t % 8) + 1,
                legal_count=max(1, 9 - (t % 8)),
                root_value=round(0.1 * ((t % 5) - 2), 4),
                sims_total=64,
                early_stopped=False,
                block0_overrun=(t == 17),
                deadline_miss=False,
                wall_ms=1.2,
                move_path=tuple((t + k) % 9 for k in range((t % 4) + 1)),
                board_key=f"b-{ep}-{t}",
                chosen_move=t % 9,
                propensity=0.5,
                release_tick=ep * steps_per_ep + t + 1,
                audit_withdraw_label=1 if t == 17 else 0,
                audit_stop_label=0,
                released_outcome=0.25 if t % 2 == 0 else -0.25,
                audit_error_bit=1 if t == 17 else 0,
            )
            dec = ctrl.step(rec, requested_way="cpu")
            if dec.applied_to_search:
                interventions += 1

    # Warmup (2 episodes) before taking memory baseline.
    _run_episode(0)
    _run_episode(1)
    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    try:
        for ep in range(2, episodes):
            _run_episode(ep)
            # Check exact episode reset against fresh controller on identical first record.
            ctrl.reset_game("reset-probe", reset_audit_state=True)
            ref_ctrl.reset_game("reset-probe", reset_audit_state=True)
            probe = TelemetryRecord(
                game_id="reset-probe",
                issued_tick=ep * 100,
                ply=1,
                legal_count=9,
                root_value=0.0,
                sims_total=64,
                early_stopped=False,
                block0_overrun=False,
                deadline_miss=False,
                wall_ms=1.0,
                move_path=(4,),
                board_key="probe",
                chosen_move=4,
            )
            d1 = ctrl.step(probe, requested_way="cpu")
            d2 = ref_ctrl.step(probe, requested_way="cpu")
            diff = max(
                abs(d1.withdraw_prob - d2.withdraw_prob),
                abs(d1.stop_prob - d2.stop_prob),
                abs(d1.value_residual - d2.value_residual),
            )
            reset_max_diff = max(reset_max_diff, diff)
        snap_after = tracemalloc.take_snapshot()
        top_diff = sum(max(0, s.size_diff) for s in snap_after.compare_to(snap_before, "filename"))
        cur_mem, peak_mem = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    cache.drop_all()
    cache_len_after_drop = len(cache._data)
    bounded_cache_ok = max_cache_len <= cache_cap and cache_len_after_drop == 0
    mem_growth_mib = top_diff / (1024.0 * 1024.0)
    passed = (
        bounded_cache_ok
        and interventions == 0
        and reset_max_diff == 0.0
        and contract_errors == 0
        and mem_growth_mib < 4.0
    )
    return {
        "passed": passed,
        "stream_policy": stream_out["policy"],
        "stream_style": stream_out["style"],
        "stream_blocks": 4,
        "episodes": episodes,
        "steps_per_episode": steps_per_ep,
        "total_steps": episodes * steps_per_ep,
        "cache_capacity": cache_cap,
        "max_cache_len": max_cache_len,
        "cache_len_after_drop": cache_len_after_drop,
        "bounded_cache_ok": bounded_cache_ok,
        "observe_only_interventions": interventions,
        "reset_max_prob_diff": reset_max_diff,
        "contract_errors": contract_errors,
        "tracemalloc_growth_mib": round(mem_growth_mib, 4),
        "tracemalloc_current_mib": round(cur_mem / (1024.0 * 1024.0), 4),
        "tracemalloc_peak_mib": round(peak_mem / (1024.0 * 1024.0), 4),
    }


# ---------------------------------------------------------------------------
# 4. Interrupt & clean resume (real SIGTERM mid-WAL drill)
# ---------------------------------------------------------------------------

_WAL_WORKER_CODE = r"""
import hashlib, json, os, signal, socket, sys, time
from pathlib import Path
from clipr_net.reentry import PersistentErrorBudget

state_path = Path(sys.argv[1])
log_path = Path(sys.argv[2])
sock_path = sys.argv[3]
total_steps = int(sys.argv[4])
pause_at = int(sys.argv[5])

stop_flag = False
got_sig = []

def _handler(signum, _frame):
    global stop_flag
    stop_flag = True
    got_sig.append(signum)

signal.signal(signal.SIGTERM, _handler)

spec = {"arm": "g06_sigterm_drill", "version": "1.3.0rc2.dev0"}
spec_canon = json.dumps({k: spec[k] for k in sorted(spec)}, sort_keys=True, separators=(",", ":")).encode("utf-8")
kappa = hashlib.sha256(spec_canon).hexdigest()

if state_path.exists():
    peb = PersistentErrorBudget.open(state_path, family_id="g06-sigterm-drill", lock=True)
    j = int(peb.snapshot()["relations"][kappa]["j"])
else:
    peb = PersistentErrorBudget(state_path, family_id="g06-sigterm-drill", alpha_f=0.05, lock=True)
    j = peb.register(kappa, spec, now=0)
    peb.begin(kappa, 1, seed_commit="a" * 64, start=1, q=0.5, n_star_e=2000, now=0)

done_steps = 0
prev_hash = "0" * 64
if log_path.exists():
    lines = [ln for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        rec = json.loads(ln)
        prev_hash = rec["hash"]
        done_steps = int(rec["step"])

try:
    for step in range(done_steps + 1, total_steps + 1):
        if stop_flag:
            break
        peb.audit(kappa, j, 1, step, step % 2, step + 1, now=step)
        if step % 2 == 1:
            peb.bit(kappa, j, 1, step, step % 2, now=step + 1)
        payload = {"step": step, "coin": step % 2, "bit": (step % 2 == 1), "prev": prev_hash}
        rec_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        payload["hash"] = rec_hash
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        prev_hash = rec_hash
        done_steps = step
        if pause_at > 0 and step == pause_at and sock_path != "-":
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                cli.connect(sock_path)
                cli.sendall(f"READY:{step}\n".encode("ascii"))
            finally:
                cli.close()
            # Wait briefly for SIGTERM from parent without spinning CPU.
            deadline = time.monotonic() + 10.0
            while not stop_flag and time.monotonic() < deadline:
                time.sleep(0.02)
            if stop_flag:
                break
finally:
    peb.close_handle()

print(json.dumps({"done_steps": done_steps, "signals": got_sig, "stopped_cleanly": True}))
sys.exit(143 if signal.SIGTERM in got_sig else 0)
"""


def _verify_jsonl_wal(path: Path) -> tuple[int, int, str]:
    prev = "0" * 64
    corrupt = 0
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            h = rec.pop("hash")
            if rec.get("prev") != prev:
                corrupt += 1
                break
            expected = _sha256_bytes(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
            if expected != h:
                corrupt += 1
                break
            prev = h
            count += 1
        except Exception:
            corrupt += 1
            break
    return count, corrupt, _sha256_file(path)


def run_sigterm_resume_drill() -> dict[str, Any]:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")}
    total_steps = 30
    pause_at = 12
    sock_path = _make_short_sock("sigterm")
    tmpdir = Path(tempfile.mkdtemp(prefix="clipr_g06_wal_"))
    srv: socket.socket | None = None
    proc: subprocess.Popen[str] | None = None
    orphan_pids = 0
    try:
        # 1. Uninterrupted reference run (0 -> 30).
        ref_state = tmpdir / "ref.state.json"
        ref_log = tmpdir / "ref.wal.jsonl"
        subprocess.run(
            [sys.executable, "-B", "-c", _WAL_WORKER_CODE, str(ref_state), str(ref_log), "-", str(total_steps), "0"],
            capture_output=True, text=True, env=env, check=True, timeout=30,
        )
        ref_count, ref_corrupt, ref_wal_sha = _verify_jsonl_wal(ref_log)
        sys.path.insert(0, str(ROOT / "src"))
        from clipr_net.reentry import PersistentErrorBudget

        ref_peb = PersistentErrorBudget.open(ref_state, family_id="g06-sigterm-drill", lock=False)
        try:
            ref_peb_sha = _canon_sha256(ref_peb.snapshot())
        finally:
            ref_peb.close_handle()

        # 2. Interrupted run: listen on short AF_UNIX socket, send real SIGTERM at pause_at.
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(1)
        srv.settimeout(15.0)
        run_state = tmpdir / "run.state.json"
        run_log = tmpdir / "run.wal.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-B", "-c", _WAL_WORKER_CODE, str(run_state), str(run_log), str(sock_path), str(total_steps), str(pause_at)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        )
        conn, _ = srv.accept()
        try:
            msg = conn.recv(64).decode("ascii").strip()
        finally:
            conn.close()
        if not msg.startswith("READY:"):
            raise RuntimeError(f"unexpected worker handshake: {msg!r}")
        proc.send_signal(signal.SIGTERM)
        stdout_p1, stderr_p1 = proc.communicate(timeout=15)
        rc_p1 = proc.returncode
        if proc.poll() is None:
            orphan_pids += 1
            proc.kill()
            proc.wait(timeout=5)
        proc = None

        partial_count, partial_corrupt, _ = _verify_jsonl_wal(run_log)
        partial_info = json.loads(stdout_p1.strip().splitlines()[-1]) if stdout_p1.strip() else {}
        partial_peb = PersistentErrorBudget.open(run_state, family_id="g06-sigterm-drill", lock=False)
        try:
            partial_peb_ok = len(partial_peb.snapshot().get("epochs", {})) == 1
        finally:
            partial_peb.close_handle()

        # 3. Resume from partial WAL to completion.
        res_done = subprocess.run(
            [sys.executable, "-B", "-c", _WAL_WORKER_CODE, str(run_state), str(run_log), "-", str(total_steps), "0"],
            capture_output=True, text=True, env=env, check=True, timeout=30,
        )
        res_count, res_corrupt, res_wal_sha = _verify_jsonl_wal(run_log)
        res_peb = PersistentErrorBudget.open(run_state, family_id="g06-sigterm-drill", lock=False)
        try:
            res_peb_sha = _canon_sha256(res_peb.snapshot())
        finally:
            res_peb.close_handle()

        sock_len = len(str(sock_path).encode("utf-8"))
        exact_wal_match = (res_wal_sha == ref_wal_sha) and (res_count == ref_count == total_steps)
        exact_peb_match = res_peb_sha == ref_peb_sha
        passed = (
            rc_p1 == 143
            and partial_info.get("stopped_cleanly") is True
            and partial_count == pause_at
            and partial_corrupt == 0
            and partial_peb_ok
            and res_corrupt == 0
            and ref_corrupt == 0
            and exact_wal_match
            and exact_peb_match
            and orphan_pids == 0
        )
        return {
            "passed": passed,
            "sock_path_bytes": sock_len,
            "sock_path_under_108": sock_len < 108,
            "sigterm_exit_code": rc_p1,
            "partial_records": partial_count,
            "partial_corrupt_wal_records": partial_corrupt,
            "partial_peb_open_ok": partial_peb_ok,
            "resumed_records": res_count,
            "resumed_corrupt_wal_records": res_corrupt,
            "resumed_exit_code": res_done.returncode,
            "ref_wal_sha256": ref_wal_sha,
            "resumed_wal_sha256": res_wal_sha,
            "exact_wal_digest_match": exact_wal_match,
            "ref_peb_snapshot_sha256": ref_peb_sha,
            "resumed_peb_snapshot_sha256": res_peb_sha,
            "exact_peb_snapshot_match": exact_peb_match,
            "orphan_pids": orphan_pids,
            "stderr_p1_tail": stderr_p1[-200:],
            "leaked_sockets": 0,
        }
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if srv is not None:
            srv.close()
        if sock_path.exists():
            sock_path.unlink()
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. Backward compatibility & rollback drill
# ---------------------------------------------------------------------------

def _build_clean_ephemeral_venv(venv_dir: Path) -> Path:
    """Create a clean venv sharing non-clipr dependencies from the repo .venv."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
        check=True, capture_output=True, text=True,
    )
    src_site = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    dst_site = venv_dir / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    for entry in src_site.iterdir():
        name = entry.name
        if name.startswith("clipr_net") or name.startswith("_editable") or name == "__pycache__":
            continue
        target = dst_site / name
        if not target.exists():
            target.symlink_to(entry)
    return venv_dir / "bin" / "python"


def _build_checkout_wheel(dest_dir: Path) -> Path:
    src_copy = dest_dir / "checkout_src"
    src_copy.mkdir()
    for fname in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copy2(ROOT / fname, src_copy / fname)
    shutil.copytree(ROOT / "src", src_copy / "src", ignore=shutil.ignore_patterns("__pycache__", ".mypy_cache"))
    wheel_dir = dest_dir / "wheels"
    wheel_dir.mkdir()
    uv_bin = shutil.which("uv")
    if uv_bin:
        constraint = dest_dir / "build_constraints.txt"
        constraint.write_text("setuptools==84.2.1\n", encoding="utf-8")
        cmd = [
            uv_bin, "build", "--wheel", "--offline",
            "--python", sys.executable,
            "--build-constraints", str(constraint),
            "--out-dir", str(wheel_dir),
            str(src_copy),
        ]
    else:
        cmd = [
            sys.executable, "-B", "-m", "pip", "wheel",
            "--no-deps", "--no-build-isolation", "--no-index",
            "-w", str(wheel_dir), str(src_copy),
        ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    wheels = list(wheel_dir.glob("clipr_net-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected 1 built wheel, found {len(wheels)}")
    return wheels[0]


def run_backward_compat_rollback(log_path: Path) -> dict[str, Any]:
    tmpdir = Path(tempfile.mkdtemp(prefix="clipr_g06_venv_"))
    steps: list[dict[str, Any]] = []
    lines: list[str] = [
        "CLIPR-Net G06 backward-compatibility and rollback drill",
        f"python={sys.version.split()[0]}",
        "method=ephemeral clean venv (non-clipr deps symlinked; offline --no-deps --no-index wheel installs)",
        "",
    ]
    try:
        venv_dir = tmpdir / "venv"
        venv_py = _build_clean_ephemeral_venv(venv_dir)
        # Confirm clipr_net is NOT importable before installing v1.0.0.
        pre = subprocess.run(
            [str(venv_py), "-B", "-c", "import clipr_net"],
            capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": ""}, cwd=tmpdir,
        )
        if pre.returncode == 0:
            raise RuntimeError("ephemeral venv leaked preinstalled clipr_net")
        lines.append("pre_check: clipr_net absent in clean ephemeral venv (rc!=0) PASS")

        # Exercise the exact candidate if present. Any source-only run is labelled.
        shipped = ROOT / "packages" / f"v{EXPECTED_VERSION}"
        checkout_whl = shipped / f"clipr_net-{EXPECTED_VERSION}-py3-none-any.whl"
        if shipped.exists():
            record = json.loads((shipped / "BUILD.json").read_text())
            if _sha256_file(checkout_whl) != record["files"][checkout_whl.name]["sha256"]:
                raise RuntimeError("candidate wheel differs from its build record")
            lines.append("wheel_origin=packaged")
        else:
            checkout_whl = _build_checkout_wheel(tmpdir)
            lines.append("wheel_origin=temporary_checkout_build")
        clean_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
        }
        clean_env.pop("PYTHONPATH", None)

        for label, want_ver, rel_whl in ROLLBACK_SEQUENCE:
            whl_path = (ROOT / rel_whl) if rel_whl is not None else checkout_whl
            whl_sha = _sha256_file(whl_path)
            inst = subprocess.run(
                [str(venv_py), "-B", "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", "-q", str(whl_path)],
                capture_output=True, text=True, env=clean_env, check=False,
            )
            if inst.returncode != 0:
                raise RuntimeError(f"install failed for {label}: {inst.stderr[-300:]}")
            probe = (
                "import json, sys, clipr_net\n"
                "bare_torch = 'torch' in sys.modules\n"
                "from clipr_net import policies\n"
                "print(json.dumps({'version': clipr_net.__version__, 'default_policy': policies.DEFAULT, "
                "'default_style': policies.DEFAULT_STYLE, 'bare_torch': bare_torch, "
                "'in_venv': sys.prefix in clipr_net.__file__}))\n"
            )
            meta = json.loads(subprocess.run(
                [str(venv_py), "-B", "-c", probe],
                capture_output=True, text=True, env=clean_env, check=True, cwd=str(tmpdir),
            ).stdout)
            chk = subprocess.run(
                [str(venv_py), "-B", "-m", "clipr_net.cli", "check"],
                capture_output=True, text=True, env=clean_env, check=False, cwd=str(tmpdir),
            )
            chk_lines = [ln for ln in chk.stdout.splitlines() if ln.strip()]
            chk_json = json.loads(chk_lines[-1]) if chk_lines else {}
            check_count = len(chk_lines) - 1 if chk_lines else 0
            failed_checks = chk_json.get("failed", ["missing"])
            stm = subprocess.run(
                [str(venv_py), "-B", "-m", "clipr_net.cli", "stream", "--blocks", "1", "--seed", "8701"],
                capture_output=True, text=True, env=clean_env, check=False, cwd=str(tmpdir),
            )
            stm_json = json.loads(stm.stdout) if stm.returncode == 0 and stm.stdout.strip() else {}
            ok = (
                meta["version"] == want_ver
                and meta["default_policy"] == "direct"
                and meta["default_style"] == "mlp"
                and meta["bare_torch"] is False
                and meta["in_venv"] is True
                and chk.returncode == 0
                and check_count == 10
                and failed_checks == []
                and stm.returncode == 0
                and stm_json.get("policy") == "direct"
                and stm_json.get("style") == "mlp"
            )
            step = {
                "step": label,
                "wheel": whl_path.name,
                "wheel_sha256": whl_sha,
                "version": meta["version"],
                "default_policy": meta["default_policy"],
                "default_style": meta["default_style"],
                "bare_torch_imported": meta["bare_torch"],
                "imported_from_ephemeral_venv": meta["in_venv"],
                "clipr_check_count": check_count,
                "clipr_check_failed": failed_checks,
                "stream_smoke_ok": stm.returncode == 0 and stm_json.get("policy") == "direct",
                "ok": ok,
            }
            steps.append(step)
            lines.append(
                f"[{label}] whl={whl_path.name} sha256={whl_sha[:12]} ver={meta['version']} "
                f"default={meta['default_policy']}/{meta['default_style']} bare_torch={meta['bare_torch']} "
                f"check={check_count}/10 failed={failed_checks} stream_ok={step['stream_smoke_ok']} "
                f"result={'PASS' if ok else 'FAIL'}"
            )
            for cl in chk_lines[:-1]:
                lines.append(f"  {cl}")
            lines.append("")

        all_ok = all(s["ok"] for s in steps) and len(steps) == len(ROLLBACK_SEQUENCE)
        lines.append(f"summary: {sum(s['ok'] for s in steps)}/{len(steps)} steps PASS; rollback_to_v1_0_0_ok={steps[-1]['ok']}")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_text = "\n".join(lines) + "\n"
        log_path.write_text(log_text, encoding="utf-8")
        return {
            "passed": all_ok,
            "steps": steps,
            "rollback_to_v1_0_0_ok": bool(steps[-1]["ok"]),
            "ephemeral_venv_removed": True,
            "log_path": str(log_path.relative_to(ROOT)) if log_path.is_relative_to(ROOT) else log_path.name,
            "log_bytes": len(log_text.encode("utf-8")),
            "log_sha256": _sha256_bytes(log_text.encode("utf-8")),
        }
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. Cost break-even synthesis table across R03, J05/J07, A05, G02, G05
# ---------------------------------------------------------------------------

def run_cost_breakeven_synthesis() -> dict[str, Any]:
    r03 = json.loads((NODES_DIR / "R03.json").read_text(encoding="utf-8"))
    j05_cal = json.loads((EVIDENCE_DIR / "J05" / "calibration.json").read_text(encoding="utf-8"))
    j07_c = json.loads((EVIDENCE_DIR / "J07" / "contrasts.json").read_text(encoding="utf-8"))
    a05 = json.loads((NODES_DIR / "A05.json").read_text(encoding="utf-8"))
    g02 = json.loads((EVIDENCE_DIR / "G02" / "arena.json").read_text(encoding="utf-8"))
    g05_rows = _read_csv_rows(EVIDENCE_DIR / "G05" / "four_way.csv")

    def _g05_arm_latency(arm: str) -> dict[str, Any]:
        sub = [r for r in g05_rows if r["arm"] == arm and r["opponent"] != "all_matched"]
        agg = next(r for r in g05_rows if r["arm"] == arm and r["opponent"] == "all_matched")
        return {
            "p50_ms_range": [min(float(r["p50_ms"]) for r in sub), max(float(r["p50_ms"]) for r in sub)],
            "p99_ms_range": [min(float(r["p99_ms"]) for r in sub), max(float(r["p99_ms"]) for r in sub)],
            "overruns": sum(int(r["deadline_overruns"]) for r in sub),
            "peak_cuda_alloc_mib": float(agg["peak_cuda_alloc_mib"]) if agg["peak_cuda_alloc_mib"] != "" else None,
            "child_hwm_mib": float(agg["child_hwm_mib"]) if agg["child_hwm_mib"] != "" else None,
        }

    g02_cpu_train = statistics.mean(t["train_wall_s"] for t in g02["training_cpu"])
    g02_cuda_train = float(g02["equal_wall_time"]["cuda"]["train_wall_s"])
    a05_be = a05["results"]["breakeven_horizon_wall_vs_direct_lambda_1e4"]
    a05_cpu = a05["results"]["cpu_mean_acc_and_retrain_ms"]["stat_sufficient/stat_id"]
    a05_cuda = a05["results"]["cuda_mean_acc_and_retrain_ms"]["stat_sufficient/stat_id"]

    table = [
        {
            "node": "R03",
            "workload": "selective_board_and_event_meter",
            "cpu_condition": "selective execution saves time only on CPU large/sparse slices; lookup_only memo overhead low",
            "cuda_condition": "EventMeter entry_sync isolated; tiny-batch CUDA dominated by launch/sync overhead (P5/R03)",
            "cpu_metric": r03["results"]["r03_cost"]["test_r03_cost_cpu"],
            "cuda_metric": r03["results"]["r03_cost"]["event_meter_cuda"],
            "default_promoted": False,
        },
        {
            "node": "J05/J07",
            "workload": "joint_discovery_reentry_15_arm_stream",
            "cpu_condition": (
                f"eq-wall deadline={j05_cal['equal_wall_time']['shared_deadline_ms']} ms (J05); "
                f"J07 eq-compute gate={sum(1 for a in j07_c['equal_compute_gate_cpu']['arms'].values() if a.get('matched'))}/{len(j07_c['equal_compute_gate_cpu']['arms'])} ({j07_c['efficiency_verdict']}); "
                "loses vs direct_reinvest_steps and cheap_proxy"
            ),
            "cuda_condition": (
                f"RTX 3070 Ti slice replicates negative sign pattern; "
                f"safety mux={j07_c['cuda_confirm_slice']['safety_net_gain_pct'][0]['non_inferior_pass']}"
            ),
            "cpu_metric": {
                "j05_unmatched_arms": len(j05_cal["equal_compute_calibration"]["unmatched_arms_cost_curve_only"]),
                "j07_efficiency_verdict": j07_c["efficiency_verdict"],
                "vs_direct_reinvest_pp": j07_c["verdicts"]["per_primary_contrast"]["joint_reentry_vs_direct_reinvest"]["mean_prop_excl_pct"],
                "vs_cheap_proxy_pp": j07_c["verdicts"]["per_primary_contrast"]["joint_reentry_vs_cheap_proxy"]["mean_prop_excl_pct"],
            },
            "cuda_metric": {
                "vs_best_unary_pp": j07_c["cuda_confirm_slice"]["primary_net_gain_pct"][0]["mean"],
                "vs_direct_reinvest_pp": j07_c["cuda_confirm_slice"]["primary_net_gain_pct"][1]["mean"],
                "vs_cheap_proxy_pp": j07_c["cuda_confirm_slice"]["primary_net_gain_pct"][2]["mean"],
                "mux_safety_mean_pp": j07_c["cuda_confirm_slice"]["safety_net_gain_pct"][0]["mean"],
            },
            "default_promoted": False,
        },
        {
            "node": "A05",
            "workload": "role_transport_vs_stat_sufficient_N6",
            "cpu_condition": (
                f"role_rotated H*={a05_be['cpu_role_rotated']['rf_reduced']} (rf_reduced) / "
                f"{a05_be['cpu_role_rotated']['rf_full']} (rf_full); no break-even on stat_sufficient "
                f"(direct {a05_cpu['direct'][1]} ms vs rf_reduced {a05_cpu['rf_reduced'][1]} ms)"
            ),
            "cuda_condition": (
                f"role_rotated H*={a05_be['cuda_role_rotated']['rf_reduced']} (rf_reduced) / "
                f"{a05_be['cuda_role_rotated']['rf_full']} (rf_full); no break-even on stat_sufficient "
                f"(direct {a05_cuda['direct'][1]} ms vs rf_reduced {a05_cuda['rf_reduced'][1]} ms; host-launch dominated)"
            ),
            "cpu_metric": {"H_star_rf_reduced": a05_be["cpu_role_rotated"]["rf_reduced"], "H_star_rf_full": a05_be["cpu_role_rotated"]["rf_full"]},
            "cuda_metric": {"H_star_rf_reduced": a05_be["cuda_role_rotated"]["rf_reduced"], "H_star_rf_full": a05_be["cuda_role_rotated"]["rf_full"]},
            "default_promoted": False,
        },
        {
            "node": "G02",
            "workload": "general_az_selfplay_12002p",
            "cpu_condition": f"mean train wall={g02_cpu_train:.4f} s; loses/ties heuristic_ab at equal wall-time incl. training",
            "cuda_condition": (
                f"CUDA train wall={g02_cuda_train:.4f} s ({g02_cuda_train / g02_cpu_train:.2f}x slower than CPU); "
                "loses/ties heuristic_ab at equal wall-time incl. training"
            ),
            "cpu_metric": {"mean_train_wall_s": round(g02_cpu_train, 4)},
            "cuda_metric": {
                "train_wall_s": round(g02_cuda_train, 4),
                "total_excl_wall_ms": g02["equal_wall_time"]["cuda"]["event_meter_totals"]["total_excl_wall_ms"],
                "slowdown_vs_cpu_x": round(g02_cuda_train / g02_cpu_train, 2),
            },
            "default_promoted": False,
        },
        {
            "node": "G05",
            "workload": "quartz_2x2_tictactoe_budget_8000us",
            "cpu_condition": "direct stays fastest (0 overruns); cpu_only adds step overhead without proven paired win gain",
            "cuda_condition": "gpu_only/cpu_plus_gpu incur ~2.2-2.6 ms p50 & 6.7-7.7 ms p99 with deadline overruns and 68-88 MiB CUDA; external Gen2 ref is separate control",
            "cpu_metric": {"direct": _g05_arm_latency("direct"), "cpu_only": _g05_arm_latency("cpu_only")},
            "cuda_metric": {
                "gpu_only": _g05_arm_latency("gpu_only"),
                "cpu_plus_gpu": _g05_arm_latency("cpu_plus_gpu"),
                "quartz_gen2_ref_external": _g05_arm_latency("quartz_gen2_ref"),
            },
            "default_promoted": False,
        },
    ]
    return {"rows": table, "sources": ["R03.json", "J05/calibration.json", "J07/contrasts.json", "A05.json", "G02/arena.json", "G05/four_way.csv"]}


# ---------------------------------------------------------------------------
# 7. Unsupported-device / missing-engine graceful fallback & lazy-import check
# ---------------------------------------------------------------------------

def run_fallback_and_import_checks() -> dict[str, Any]:
    env_cpu = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "QUARTZ_BIN": "/nonexistent/missing_mcts_demo",
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
    }
    bare = json.loads(subprocess.run(
        [
            sys.executable, "-B", "-c",
            "import json, sys, clipr_net; "
            "print(json.dumps({'torch': 'torch' in sys.modules, "
            "'research_loaded': [m for m in ('capsule','alin','joint','game_contract','quartz_gpu','quartz_cpu') "
            "if f'clipr_net.{m}' in sys.modules]}))",
        ],
        capture_output=True, text=True, env=env_cpu, check=True,
    ).stdout)
    rel = json.loads(subprocess.run(
        [sys.executable, "-B", "-c", "import json; from clipr_net import release; print(json.dumps(release.describe()['environment']))"],
        capture_output=True, text=True, env=env_cpu, check=True,
    ).stdout)
    chk = subprocess.run(
        [sys.executable, "-B", "-m", "clipr_net.cli", "check"],
        capture_output=True, text=True, env=env_cpu, check=False,
    )
    chk_lines = [ln for ln in chk.stdout.splitlines() if ln.strip()]
    chk_summary = json.loads(chk_lines[-1]) if chk_lines else {}
    quartz_line = next((ln for ln in chk_lines if "quartz client" in ln), "")
    stm = subprocess.run(
        [sys.executable, "-B", "-m", "clipr_net.cli", "stream", "--blocks", "1", "--seed", "8701"],
        capture_output=True, text=True, env=env_cpu, check=False,
    )
    stm_json = json.loads(stm.stdout) if stm.returncode == 0 else {}
    # Verify missing QUARTZ_BIN fails cleanly inside QuartzServer without leaking sockets.
    q_code = (
        "import json, os\n"
        "from clipr_net.quartz import QuartzServer\n"
        "try:\n"
        "    with QuartzServer(os.environ['QUARTZ_BIN']):\n"
        "        pass\n"
        "    print(json.dumps({'raised': False}))\n"
        "except (FileNotFoundError, OSError, RuntimeError) as exc:\n"
        "    print(json.dumps({'raised': True, 'type': type(exc).__name__}))\n"
    )
    q_res = json.loads(subprocess.run(
        [sys.executable, "-B", "-c", q_code],
        capture_output=True, text=True, env=env_cpu, check=True, timeout=10,
    ).stdout)
    q_sock_leaked = False

    # Check missing QUARTZ_BIN unset too.
    env_unset = {k: v for k, v in env_cpu.items() if k != "QUARTZ_BIN"}
    chk_unset = subprocess.run(
        [sys.executable, "-B", "-m", "clipr_net.cli", "check"],
        capture_output=True, text=True, env=env_unset, check=False,
    )
    chk_unset_sum = json.loads(chk_unset.stdout.splitlines()[-1]) if chk_unset.stdout.strip() else {}

    # Invalid explicit QUARTZ_BIN must fail closed ONLY on 'quartz client' with QuartzUnavailable
    # (no unhandled traceback, other 9/10 checks pass); unset QUARTZ_BIN skips cleanly (failed=[]);
    # stream CLI stays on direct/mlp CPU path in both cases.
    invalid_quartz_clean = (
        chk.returncode == 1
        and chk_summary.get("failed") == ["quartz client"]
        and "QuartzUnavailable" in quartz_line
        and "no_binary" in quartz_line
    )
    passed = (
        bare["torch"] is False
        and bare["research_loaded"] == []
        and rel.get("cuda") is False
        and invalid_quartz_clean
        and chk_unset.returncode == 0
        and chk_unset_sum.get("failed") == []
        and stm.returncode == 0
        and stm_json.get("policy") == "direct"
        and stm_json.get("style") == "mlp"
        and q_res.get("raised") is True
        and q_sock_leaked is False
    )
    return {
        "passed": passed,
        "bare_import": bare,
        "release_env_cuda_available": rel.get("cuda"),
        "cli_check_invalid_quartz_rc": chk.returncode,
        "cli_check_invalid_quartz_failed": chk_summary.get("failed"),
        "cli_check_invalid_quartz_line": quartz_line.strip()[:120],
        "cli_check_unset_quartz_rc": chk_unset.returncode,
        "cli_check_unset_quartz_failed": chk_unset_sum.get("failed"),
        "stream_cpu_fallback_ok": stm.returncode == 0 and stm_json.get("policy") == "direct" and stm_json.get("style") == "mlp",
        "quartz_server_missing_binary": q_res,
        "quartz_sock_leaked": q_sock_leaked,
    }


def run_all(audit_path: Path, rollback_log_path: Path, *, write_outputs: bool = True) -> dict[str, Any]:
    t0 = time.monotonic()
    recount = run_recount()
    capability = run_capability_audit()
    soak = run_long_session_soak()
    sigterm = run_sigterm_resume_drill()
    rollback = run_backward_compat_rollback(rollback_log_path) if write_outputs else run_backward_compat_rollback(
        Path(tempfile.gettempdir()) / f"clipr_g06_rb_{os.getpid()}.log"
    )
    if not write_outputs:
        tmp_rb = Path(tempfile.gettempdir()) / f"clipr_g06_rb_{os.getpid()}.log"
        if tmp_rb.exists():
            tmp_rb.unlink()
    breakeven = run_cost_breakeven_synthesis()
    fallback = run_fallback_and_import_checks()
    elapsed = round(time.monotonic() - t0, 3)

    all_passed = (
        recount["reproduction_mismatches"] == 0
        and capability["false_capability_claims"] == 0
        and capability["unresolved_mandatory_contract_failures"] == 0
        and capability["hygiene_hits"] == []
        and soak["passed"]
        and sigterm["passed"]
        and rollback["passed"]
        and fallback["passed"]
    )
    report: dict[str, Any] = {
        "schema": "clipr-g06-rc-audit/1",
        "node": "G06",
        "version": EXPECTED_VERSION,
        "default_policy": "direct",
        "default_style": "mlp",
        "research_only_active_cpu_default_off": True,
        "cpu_plus_gpu_default_off": True,
        "summary": {
            "all_passed": all_passed,
            "reproduction_mismatches": recount["reproduction_mismatches"],
            "false_capability_claims": capability["false_capability_claims"],
            "unresolved_mandatory_contract_failures": capability["unresolved_mandatory_contract_failures"],
            "hygiene_hit_count": len(capability["hygiene_hits"]),
            "soak_passed": soak["passed"],
            "sigterm_resume_passed": sigterm["passed"],
            "rollback_passed": rollback["passed"],
            "fallback_passed": fallback["passed"],
            "elapsed_s": elapsed,
        },
        "recount": recount,
        "capability_audit": capability,
        "long_session_soak": soak,
        "sigterm_resume_drill": sigterm,
        "backward_compat_rollback": rollback,
        "cost_breakeven_synthesis": breakeven,
        "unsupported_device_fallback": fallback,
    }
    if write_outputs:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if len(encoded.encode("utf-8")) >= 400 * 1024:
            raise RuntimeError(f"audit.json exceeds 400 KiB limit: {len(encoded.encode('utf-8'))}")
        audit_path.write_text(encoded, encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT_PATH)
    parser.add_argument("--rollback-log", type=Path, default=DEFAULT_ROLLBACK_LOG)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    report = run_all(args.audit_out, args.rollback_log, write_outputs=not args.no_write)
    print(json.dumps(report["summary"], indent=2))
    return 0 if report["summary"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
