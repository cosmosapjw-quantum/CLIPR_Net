"""G06 tests for the integrated release-candidate audit."""

from __future__ import annotations

import importlib.util
import json
import re
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT_SCRIPT = ROOT / "studies" / "games" / "rc_audit.py"
EVIDENCE_DIR = ROOT / "production" / "evidence" / "G06"
AUDIT_JSON = EVIDENCE_DIR / "audit.json"
ROLLBACK_LOG = EVIDENCE_DIR / "rollback.log"


def _load_rc_audit():
    spec = importlib.util.spec_from_file_location("rc_audit", AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scan_hygiene(text: str) -> list[str]:
    p_home = "/" + "home" + "/"
    p_user = "cosmo" + "sapjw"
    p_host = "cosmo" + "_debian"
    p_claw = "stats" + "claw"
    p_tok = "gho" + "_"
    p_dag = "DA" + "G-"
    p_flow = "w" + "f_"
    p_saves = ".sa" + "ves"
    hits = []
    if re.search(re.escape(p_user) + r"(?!-quantum\b)", text):
        hits.append("local_username")
    for name, needle in (
        ("home_path", p_home),
        ("host_name", p_host),
        ("claw_ref", p_claw),
        ("gh_tok", p_tok),
        ("dag_tag", p_dag),
        ("flow_tag", p_flow),
        ("saves_ref", p_saves),
    ):
        if needle.lower() in text.lower():
            hits.append(name)
    return hits


def test_g06_independent_recount_zero_mismatches():
    mod = _load_rc_audit()
    res = mod.run_recount()
    assert res["imported_builder_summary_getters"] is False
    assert res["reproduction_mismatches"] == 0, res
    assert res["digest_audit"]["mismatches"] == []
    for key in ("P0_P11", "R01_R05", "J01_J07", "A01_A05", "G01_G05"):
        assert res[key]["mismatches"] == [], (key, res[key]["mismatches"])
    assert res["A01_A05"]["a04_rf_full_acc_samples"] == 3
    assert res["G01_G05"]["g02_games_recounted"] == 2568
    assert res["G01_G05"]["g05_csv_rows"] == 21
    assert res["G01_G05"]["g05_keep_unverified_paths_off"] is True


def test_g06_capability_claim_and_hygiene_audit():
    mod = _load_rc_audit()
    cap = mod.run_capability_audit()
    assert cap["default_policy"] == "direct"
    assert cap["default_style"] == "mlp"
    assert cap["quartz_cpu_default_mode"] == "observe_only"
    assert cap["cpu_plus_gpu_default_off"] is True
    assert cap["bare_import_clean"]["torch"] is False
    assert cap["bare_import_clean"]["lazy_research_loaded"] == []
    assert cap["false_capability_claims"] == 0, cap["false_claim_details"]
    assert cap["unresolved_mandatory_contract_failures"] == 0, cap["contract_failure_details"]
    assert cap["hygiene_hits"] == [], cap["hygiene_hits"]


def test_g06_long_session_soak():
    mod = _load_rc_audit()
    soak = mod.run_long_session_soak()
    assert soak["passed"] is True, soak
    assert soak["bounded_cache_ok"] is True
    assert soak["max_cache_len"] <= soak["cache_capacity"]
    assert soak["cache_len_after_drop"] == 0
    assert soak["observe_only_interventions"] == 0
    assert soak["reset_max_prob_diff"] == 0.0
    assert soak["contract_errors"] == 0


def test_g06_sigterm_resume_drill_and_wal_corruption_detector():
    mod = _load_rc_audit()
    drill = mod.run_sigterm_resume_drill()
    assert drill["passed"] is True, drill
    assert drill["sock_path_under_108"] is True
    assert drill["sigterm_exit_code"] == 143
    assert drill["partial_corrupt_wal_records"] == 0
    assert drill["resumed_corrupt_wal_records"] == 0
    assert drill["partial_peb_open_ok"] is True
    assert drill["exact_wal_digest_match"] is True
    assert drill["exact_peb_snapshot_match"] is True
    assert drill["orphan_pids"] == 0
    assert drill["leaked_sockets"] == 0

    # Negative control: WAL verifier detects a tampered record.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bad.wal.jsonl"
        p.write_text('{"step":1,"prev":"' + "0" * 64 + '","hash":"' + "f" * 64 + '"}\n', encoding="utf-8")
        _, corrupt, _ = mod._verify_jsonl_wal(p)
        assert corrupt == 1


def test_g06_unsupported_device_fallback_and_lazy_import():
    mod = _load_rc_audit()
    fb = mod.run_fallback_and_import_checks()
    assert fb["passed"] is True, fb
    assert fb["bare_import"]["torch"] is False
    assert fb["bare_import"]["research_loaded"] == []
    assert fb["release_env_cuda_available"] is False
    assert fb["cli_check_invalid_quartz_failed"] == ["quartz client"]
    assert "QuartzUnavailable" in fb["cli_check_invalid_quartz_line"]
    assert fb["cli_check_unset_quartz_failed"] == []
    assert fb["stream_cpu_fallback_ok"] is True
    assert fb["quartz_server_missing_binary"]["raised"] is True
    assert fb["quartz_sock_leaked"] is False


def test_g06_committed_artifacts_rollback_and_breakeven():
    assert AUDIT_JSON.is_file() and ROLLBACK_LOG.is_file()
    audit_bytes = AUDIT_JSON.read_bytes()
    rollback_bytes = ROLLBACK_LOG.read_bytes()
    assert len(audit_bytes) < 400 * 1024
    assert len(rollback_bytes) < 100 * 1024

    audit = json.loads(audit_bytes.decode("utf-8"))
    assert audit["schema"] == "clipr-g06-rc-audit/1"
    assert audit["node"] == "G06"
    assert audit["default_policy"] == "direct"
    assert audit["default_style"] == "mlp"
    assert audit["summary"]["all_passed"] is True
    assert audit["summary"]["reproduction_mismatches"] == 0
    assert audit["summary"]["false_capability_claims"] == 0
    assert audit["summary"]["unresolved_mandatory_contract_failures"] == 0

    be_rows = audit["cost_breakeven_synthesis"]["rows"]
    assert [r["node"] for r in be_rows] == ["R03", "J05/J07", "A05", "G02", "G05"]
    assert all(r["default_promoted"] is False for r in be_rows)

    rb = audit["backward_compat_rollback"]
    assert rb["passed"] is True and rb["rollback_to_v1_0_0_ok"] is True
    assert [s["step"] for s in rb["steps"]] == [
        "v1.0.0", "v1.0.1", "v1.1.0rc1", "v1.2.0rc1", "checkout", "rollback_v1.0.0"
    ]
    assert all(s["ok"] is True and s["clipr_check_count"] == 10 and s["clipr_check_failed"] == [] for s in rb["steps"])

    rb_text = rollback_bytes.decode("utf-8")
    assert "summary: 6/6 steps PASS; rollback_to_v1_0_0_ok=True" in rb_text

    # Public-safe hygiene on G06 artifacts and scripts.
    for path in (AUDIT_JSON, ROLLBACK_LOG, AUDIT_SCRIPT, Path(__file__).resolve()):
        assert _scan_hygiene(path.read_text(encoding="utf-8")) == [], path.name
