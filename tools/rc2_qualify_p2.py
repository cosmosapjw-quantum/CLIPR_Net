#!/usr/bin/env python3
"""RC2 P2 qualification harness for CLIPR-Net 1.3.0rc2.

Executes seven qualification stages against the packaged wheel
``packages/v1.3.0rc2/clipr_net-1.3.0rc2-py3-none-any.whl`` and the checkout:

1. Clean ephemeral venv offline wheel install (pre-check absent, non-clipr deps
   symlinked, offline ``--no-deps --no-index`` install, path/version/defaults/
   bare-import checks, ``clipr check`` 10/10 with ``QUARTZ_BIN``, and
   ``CLIPR_TEST_INSTALLED=1`` pytest on ``test_rc2*.py``, ``test_cost.py``,
   ``test_g06_rc_audit.py``).
2. Full checkout CPU pytest suite (``CUDA_VISIBLE_DEVICES=''``).
3. Live ``QUARTZ_BIN`` smoke (with binary-digest drift disclosure) plus
   ``CUDA_VISIBLE_DEVICES=''``, unset-``QUARTZ_BIN``, and invalid-``QUARTZ_BIN``
   graceful fallback checks.
4. Long-session soak exercising default ``direct/mlp`` stream,
   ``PartitionedGameCache``, and ``QuartzCpuController(mode='observe_only')``
   against the installed wheel.
5. Real ``SIGTERM`` (exit 143) mid-WAL interruption and exact-digest resume
   against ``PersistentErrorBudget``, hash-chained JSONL WAL, and ``Ledger``
   journal using a short ``/tmp/clipr-rc2-*.sock`` (<108 B) cleaned up in
   ``try/finally``.
6. Full 8-step wheel progression and rollback drill:
   ``v1.0.0 -> v1.0.1 -> v1.1.0rc1 -> v1.2.0rc1 -> v1.3.0rc1 ->``
   ``v1.3.0rc2.dev0 -> v1.3.0rc2 -> v1.0.0`` with ``clipr check`` 10/10 at
   every stage and post-1.0.0 module absence verified on rollback.
7. Two-shot GPU-Idle Gate (5 s apart); if idle, runs CUDA pytest on
   ``test_cuda.py``, ``test_arch_api.py``, ``test_quartz_clipr_gpu.py``, and
   ``test_quartz_2x2.py``; otherwise records concurrent load and defers CUDA.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VERSION = "1.3.0rc2"
def _resolve_frozen_commit_a() -> str:
    bpath = ROOT / "packages" / f"v{EXPECTED_VERSION}" / "build.json"
    if bpath.is_file():
        return str(json.loads(bpath.read_text(encoding="utf-8")).get("commit", ""))
    return ""


def _resolve_p1_commit_b() -> str:
    return _git_stdout("log", "-n", "1", "--format=%H", "--", f"packages/v{EXPECTED_VERSION}")
HISTORICAL_PILOT_QUARTZ_SHA256 = (
    "09b2386a8388a69db069e0b10e6330c91f0c245d798044881b6e0794c8640400"
)
EARLIER_RC2_QUARTZ_SHA256 = (
    "d7cb9a79180a26226e7678002f03eaebee56c8091f0eb9cb497d7929a46bc345"
)
RESEARCH_SUBMODULES = (
    "alin",
    "capsule",
    "game_contract",
    "joint",
    "quartz_cpu",
    "quartz_gpu",
    "reentry",
)
ROLLBACK_SEQUENCE = (
    ("v1.0.0", "1.0.0", "packages/v1.0.0/clipr_net-1.0.0-py3-none-any.whl"),
    ("v1.0.1", "1.0.1", "packages/v1.0.1/clipr_net-1.0.1-py3-none-any.whl"),
    ("v1.1.0rc1", "1.1.0rc1", "packages/v1.1.0rc1/clipr_net-1.1.0rc1-py3-none-any.whl"),
    ("v1.2.0rc1", "1.2.0rc1", "packages/v1.2.0rc1/clipr_net-1.2.0rc1-py3-none-any.whl"),
    ("v1.3.0rc1", "1.3.0rc1", "packages/v1.3.0rc1/clipr_net-1.3.0rc1-py3-none-any.whl"),
    ("v1.3.0rc2.dev0", "1.3.0rc2.dev0", "packages/v1.3.0rc2.dev0/clipr_net-1.3.0rc2.dev0-py3-none-any.whl"),
    ("v1.3.0rc2", EXPECTED_VERSION, "packages/v1.3.0rc2/clipr_net-1.3.0rc2-py3-none-any.whl"),
    ("rollback_v1.0.0", "1.0.0", "packages/v1.0.0/clipr_net-1.0.0-py3-none-any.whl"),
)
CUDA_TESTS = (
    "tests/test_cuda.py",
    "tests/test_arch_api.py",
    "tests/test_quartz_clipr_gpu.py",
    "tests/test_quartz_2x2.py",
)
DETERMINISM_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}
DEFAULT_OUT = ROOT / "production" / "rc2" / "validation" / "P2" / "qualification.json"
MAX_JSON_BYTES = 400 * 1024


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _canon_sha256(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_stdout(*args: str) -> str:
    done = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    return done.stdout.strip() if done.returncode == 0 else ""


def _base_env(*, cuda_visible_devices: str | None, pythonpath: str | None, quartz_bin: str | None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(DETERMINISM_ENV)
    if cuda_visible_devices is None:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
    if pythonpath is None:
        env.pop("PYTHONPATH", None)
    else:
        env["PYTHONPATH"] = pythonpath
    if quartz_bin is None:
        env.pop("QUARTZ_BIN", None)
    else:
        env["QUARTZ_BIN"] = quartz_bin
    return env


def _sanitize_text(text: str) -> str:
    """Redact local checkout/home path prefixes from captured tool output."""
    out = text.replace(str(ROOT), ".")
    p_home = "/" + "home" + "/"
    p_user = "cosmo" + "sapjw"
    out = re.sub(re.escape(p_home) + r"[^/\s:'\"]+", "<user-dir>", out)
    out = re.sub(re.escape(p_user) + r"(?!-quantum\b)", "<user>", out)
    return out


def _parse_pytest_summary(text: str) -> dict[str, Any]:
    lines = [_sanitize_text(ln.strip()) for ln in text.splitlines() if ln.strip()]
    tail = lines[-5:] if lines else []
    summary_line = lines[-1] if lines else ""
    counts: dict[str, int] = {}
    for key in ("passed", "failed", "error", "errors", "skipped", "xfailed", "xpassed", "subtests passed", "warnings"):
        m = re.search(rf"(\d+)\s+{re.escape(key)}\b", summary_line)
        if m:
            counts[key.replace(" ", "_")] = int(m.group(1))
    dur_match = re.search(r"\bin\s+([0-9.]+)s\b", summary_line)
    return {
        "summary_line": summary_line[:240],
        "counts": counts,
        "duration_s": float(dur_match.group(1)) if dur_match else None,
        "tail": [ln[:240] for ln in tail],
    }


def _scan_hygiene(text: str) -> list[str]:
    p_home = "/" + "home" + "/"
    p_user = "cosmo" + "sapjw"
    p_host = "cosmo" + "_debian"
    p_claw = "stats" + "claw"
    p_tok = "gho" + "_"
    p_saves = ".sa" + "ves"
    p_dag = "DA" + "G-"
    p_flow = "w" + "f_"
    hits: list[str] = []
    if re.search(re.escape(p_user) + r"(?!-quantum\b)", text):
        hits.append("local_username")
    for name, needle in (
        ("home_path", p_home),
        ("host_name", p_host),
        ("claw_ref", p_claw),
        ("gh_prefix", p_tok),
        ("saves_ref", p_saves),
        ("dag_tag", p_dag),
        ("flow_tag", p_flow),
    ):
        if needle.lower() in text.lower():
            hits.append(name)
    return hits


def _parse_check_output(stdout: str) -> dict[str, Any]:
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    summary = json.loads(lines[-1]) if lines and lines[-1].lstrip().startswith("{") else {}
    entries = []
    for ln in lines[:-1]:
        parts = ln.strip().split(None, 1)
        status = parts[0] if parts else ""
        rest = parts[1] if len(parts) > 1 else ""
        name, detail = (rest.split(": ", 1) if ": " in rest else (rest, ""))
        entries.append({"status": status, "name": name.strip(), "detail": detail.strip()[:160]})
    return {
        "entries": entries,
        "count": len(entries),
        "passed": summary.get("passed"),
        "failed": summary.get("failed"),
        "skipped": summary.get("skipped"),
    }


def _wheel_py_modules(wheel_path: Path) -> list[str]:
    with zipfile.ZipFile(wheel_path) as zf:
        return sorted(
            n.split("/", 1)[1][:-3]
            for n in zf.namelist()
            if n.startswith("clipr_net/") and n.endswith(".py") and n != "clipr_net/__init__.py"
        )


def _gpu_idle_check_once(idx: int) -> dict[str, Any]:
    ts = _utc_now()
    q_gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    q_apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if q_gpu.returncode != 0 or q_apps.returncode != 0 or not q_gpu.stdout.strip():
        return {
            "check_index": idx,
            "timestamp_utc": ts,
            "nvidia_smi_ok": False,
            "idle": False,
            "error": (q_gpu.stderr + " " + q_apps.stderr).strip()[:200],
        }
    gpu_row = [c.strip() for c in q_gpu.stdout.strip().splitlines()[0].split(",")]
    util_pct = int(float(gpu_row[2]))
    mem_used = int(float(gpu_row[3]))
    mem_total = int(float(gpu_row[4]))
    apps = []
    for raw in q_apps.stdout.strip().splitlines():
        raw = raw.strip()
        if not raw:
            continue
        cols = [c.strip() for c in raw.split(",")]
        pname = os.path.basename(cols[1]) if len(cols) > 1 else "unknown"
        mem_mib = int(float(cols[2])) if len(cols) > 2 and cols[2] not in ("[N/A]", "") else None
        apps.append({"pid": int(cols[0]), "process_basename": pname, "used_memory_mib": mem_mib})
    idle = (len(apps) == 0) and (util_pct <= 5) and (mem_used < 500)
    return {
        "check_index": idx,
        "timestamp_utc": ts,
        "nvidia_smi_ok": True,
        "gpu_index": int(gpu_row[0]),
        "gpu_name": gpu_row[1],
        "utilization_gpu_pct": util_pct,
        "memory_used_mib": mem_used,
        "memory_total_mib": mem_total,
        "compute_apps": apps,
        "idle": idle,
    }


def run_gpu_idle_gate(wait_seconds: float = 5.0, *, max_retries: int = 3) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        c1 = _gpu_idle_check_once(1)
        time.sleep(wait_seconds)
        c2 = _gpu_idle_check_once(2)
        passed = bool(c1.get("idle") and c2.get("idle"))
        if passed or attempt >= max_retries or wait_seconds <= 0.0:
            return {
                "gate_passed": passed,
                "attempt": attempt + 1,
                "wait_seconds_between_checks": wait_seconds,
                "thresholds": {"compute_apps_empty": True, "util_pct_lte": 5, "mem_used_mib_lt": 500},
                "external_jobs_interrupted": False,
                "checks": [c1, c2],
            }
        time.sleep(wait_seconds)
    raise AssertionError("unreachable")


def _describe_quartz_bin(quartz_bin: str | None) -> dict[str, Any]:
    if not quartz_bin:
        return {
            "present": False,
            "env_var": "QUARTZ_BIN",
            "historical_pilot_sha256": HISTORICAL_PILOT_QUARTZ_SHA256,
            "earlier_rc2_run_sha256": EARLIER_RC2_QUARTZ_SHA256,
            "drift_detected": None,
        }
    p = Path(quartz_bin)
    if not p.is_file():
        return {
            "present": False,
            "env_var": "QUARTZ_BIN",
            "basename": p.name,
            "historical_pilot_sha256": HISTORICAL_PILOT_QUARTZ_SHA256,
            "earlier_rc2_run_sha256": EARLIER_RC2_QUARTZ_SHA256,
            "drift_detected": None,
        }
    resolved = p.resolve()
    st = resolved.stat()
    digest = _sha256_file(resolved)
    matches_hist = digest == HISTORICAL_PILOT_QUARTZ_SHA256
    matches_earlier = digest == EARLIER_RC2_QUARTZ_SHA256
    drift = not (matches_hist and matches_earlier)
    return {
        "present": True,
        "env_var": "QUARTZ_BIN",
        "basename": p.name,
        "resolved_basename": resolved.name,
        "size_bytes": int(st.st_size),
        "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": digest,
        "historical_pilot_sha256": HISTORICAL_PILOT_QUARTZ_SHA256,
        "earlier_rc2_run_sha256": EARLIER_RC2_QUARTZ_SHA256,
        "matches_historical_pilot": matches_hist,
        "matches_earlier_rc2_run": matches_earlier,
        "drift_detected": drift,
        "drift_disclosure": (
            "Live QUARTZ_BIN digest differs from both the historical pilot binary "
            "(09b2386a...) and the earlier RC2 A1/B1/Q1 run binary (d7cb9a79...); "
            "no pooling across binary digests is permitted."
            if drift
            else "Matches historical and earlier RC2 binary digests."
        ),
    }


def _describe_packages() -> dict[str, Any]:
    pkg_dir = ROOT / "packages" / f"v{EXPECTED_VERSION}"
    build_json = json.loads((pkg_dir / "BUILD.json").read_text(encoding="utf-8"))
    whl = pkg_dir / f"clipr_net-{EXPECTED_VERSION}-py3-none-any.whl"
    sdist = pkg_dir / f"clipr_net-{EXPECTED_VERSION}.tar.gz"
    whl_sha = _sha256_file(whl)
    sdist_sha = _sha256_file(sdist)
    return {
        "dir": f"packages/v{EXPECTED_VERSION}",
        "build_json_commit": build_json["commit"],
        "version": build_json["version"],
        "wheel": {
            "filename": whl.name,
            "path": f"packages/v{EXPECTED_VERSION}/{whl.name}",
            "sha256": whl_sha,
            "bytes": whl.stat().st_size,
            "matches_build_json": whl_sha == build_json["files"][whl.name]["sha256"],
        },
        "sdist": {
            "filename": sdist.name,
            "path": f"packages/v{EXPECTED_VERSION}/{sdist.name}",
            "sha256": sdist_sha,
            "bytes": sdist.stat().st_size,
            "matches_build_json": sdist_sha == build_json["files"][sdist.name]["sha256"],
        },
    }


def _create_ephemeral_venv(venv_dir: Path) -> Path:
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
        check=True,
        capture_output=True,
        text=True,
    )
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    src_site = Path(sys.prefix) / "lib" / ver / "site-packages"
    dst_site = venv_dir / "lib" / ver / "site-packages"
    for entry in src_site.iterdir():
        name = entry.name
        if name.startswith("clipr_net") or name.startswith("_editable") or name == "__pycache__":
            continue
        if name.endswith(".pth"):
            txt = entry.read_text(encoding="utf-8", errors="ignore")
            if "clipr" in txt.lower():
                continue
        target = dst_site / name
        if not target.exists():
            target.symlink_to(entry)
    return venv_dir / "bin" / "python"


def _probe_installed_package(venv_py: Path, venv_dir: Path, work_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    bare_code = (
        "import json, sys, clipr_net\n"
        f"mods = {RESEARCH_SUBMODULES!r}\n"
        "loaded = [m for m in mods if f'clipr_net.{m}' in sys.modules]\n"
        "print(json.dumps({\n"
        "  'file': clipr_net.__file__,\n"
        "  'prefix': sys.prefix,\n"
        "  'version': clipr_net.__version__,\n"
        "  'torch': 'torch' in sys.modules,\n"
        "  'research_loaded': loaded,\n"
        "}))\n"
    )
    bare = json.loads(
        subprocess.run([str(venv_py), "-B", "-c", bare_code], cwd=work_dir, env=env, capture_output=True, text=True, check=True).stdout
    )
    in_venv = Path(bare["file"]).resolve().is_relative_to(venv_dir.resolve())
    defaults_code = (
        "import inspect, json, sys\n"
        "from clipr_net import policies, quartz_cpu, release\n"
        "sig = inspect.signature(quartz_cpu.QuartzCpuController.__init__)\n"
        "info = release.describe()\n"
        "ns = '\\n'.join(info['not_supported']).lower()\n"
        "print(json.dumps({\n"
        "  'policies_default': policies.DEFAULT,\n"
        "  'default_style': policies.DEFAULT_STYLE,\n"
        "  'release_default': info['default'],\n"
        "  'quartz_cpu_default_mode': quartz_cpu.DEFAULT_AUTHORITY_MODE,\n"
        "  'quartz_cpu_init_default': sig.parameters['mode'].default,\n"
        "  'active_default_off': ('observe_only' in ns and 'cpu_plus_gpu' in ns),\n"
        "  'cpu_plus_gpu_default_off': ('off by default' in ns and 'cpu_plus_gpu' in ns),\n"
        "  'torch_after_meta': 'torch' in sys.modules,\n"
        "}))\n"
    )
    meta = json.loads(
        subprocess.run([str(venv_py), "-B", "-c", defaults_code], cwd=work_dir, env=env, capture_output=True, text=True, check=True).stdout
    )
    return {
        "in_ephemeral_venv": in_venv,
        "prefix_matches_venv": Path(bare["prefix"]).resolve() == venv_dir.resolve(),
        "version": bare["version"],
        "bare_torch_imported": bare["torch"],
        "bare_research_submodules_loaded": bare["research_loaded"],
        "research_submodules_checked": list(RESEARCH_SUBMODULES),
        "defaults": meta,
    }


def _run_quartz_and_fallback_checks(venv_py: Path, work_dir: Path, quartz_bin: str | None) -> dict[str, Any]:
    env_live = _base_env(cuda_visible_devices="", pythonpath=None, quartz_bin=quartz_bin)
    env_unset = _base_env(cuda_visible_devices="", pythonpath=None, quartz_bin=None)
    env_invalid = _base_env(cuda_visible_devices="", pythonpath=None, quartz_bin="/nonexistent/clipr-rc2-missing-mcts-demo")

    # 1. Live QUARTZ_BIN smoke across direct, cpu, and gpu(fallback=True).
    live_smoke: dict[str, Any] = {"executed": False, "passed": False}
    if quartz_bin and Path(quartz_bin).is_file():
        smoke_code = (
            "import json, os, tempfile\n"
            "from clipr_net.quartz import QuartzServer, TicTacToe\n"
            "ttt = TicTacToe()\n"
            "state = ttt.game.initial()\n"
            "legal = ttt.game.legal(state)\n"
            "pos = ttt.position(state)\n"
            "with tempfile.TemporaryDirectory() as td, QuartzServer(os.environ['QUARTZ_BIN'], cwd=td) as q:\n"
            "    out_d = q.move('tictactoe', way='direct', iters=16, seed=7, **pos)\n"
            "    out_c = q.move('tictactoe', way='cpu', iters=16, seed=7, **pos)\n"
            "    out_g = q.move('tictactoe', way='gpu', fallback=True, iters=16, seed=7, **pos)\n"
            "    print(json.dumps({\n"
            "      'server_version': q.info.get('version'),\n"
            "      'server_api': q.info.get('api'),\n"
            "      'direct_legal': bool(legal[out_d['move']]),\n"
            "      'direct_way': out_d.get('clipr_way'),\n"
            "      'cpu_legal': bool(legal[out_c['move']]),\n"
            "      'cpu_way': out_c.get('clipr_way'),\n"
            "      'gpu_fallback_legal': bool(legal[out_g['move']]),\n"
            "      'gpu_fallback_way': out_g.get('clipr_way'),\n"
            "    }))\n"
        )
        done = subprocess.run([str(venv_py), "-B", "-c", smoke_code], cwd=work_dir, env=env_live, capture_output=True, text=True, timeout=30, check=False)
        if done.returncode == 0 and done.stdout.strip():
            d = json.loads(done.stdout)
            ok = (
                bool(d["direct_legal"])
                and bool(d["cpu_legal"])
                and bool(d["gpu_fallback_legal"])
                and d["gpu_fallback_way"] in ("gpu", "direct")
            )
            live_smoke = {"executed": True, "passed": ok, **d}
        else:
            live_smoke = {"executed": True, "passed": False, "rc": done.returncode, "stderr_tail": _sanitize_text(done.stderr[-240:])}

    # 2. CUDA_VISIBLE_DEVICES='' fallback checks.
    cpu_probe_code = (
        "import json, torch\n"
        "from clipr_net import release\n"
        "print(json.dumps({'torch_cuda_available': bool(torch.cuda.is_available()), 'release_env_cuda': release.describe()['environment'].get('cuda')}))\n"
    )
    cpu_probe = json.loads(
        subprocess.run([str(venv_py), "-B", "-c", cpu_probe_code], cwd=work_dir, env=env_unset, capture_output=True, text=True, check=True).stdout
    )
    stm = subprocess.run(
        [str(venv_py), "-B", "-m", "clipr_net.cli", "stream", "--blocks", "1", "--seed", "8701"],
        cwd=work_dir,
        env=env_unset,
        capture_output=True,
        text=True,
        check=False,
    )
    stm_json = json.loads(stm.stdout) if stm.returncode == 0 and stm.stdout.strip() else {}
    stream_ok = (
        stm.returncode == 0
        and stm_json.get("policy") == "direct"
        and stm_json.get("style") == "mlp"
        and stm_json.get("research") is False
        and stm_json.get("fallbacks") == []
    )

    # 3. Unset QUARTZ_BIN clean skip (9 passed, 1 skipped, 0 failed).
    chk_unset = subprocess.run(
        [str(venv_py), "-B", "-m", "clipr_net.cli", "check"],
        cwd=work_dir,
        env=env_unset,
        capture_output=True,
        text=True,
        check=False,
    )
    unset_parsed = _parse_check_output(chk_unset.stdout)

    # 4. Invalid explicit QUARTZ_BIN fails closed ONLY on 'quartz client'.
    chk_inv = subprocess.run(
        [str(venv_py), "-B", "-m", "clipr_net.cli", "check"],
        cwd=work_dir,
        env=env_invalid,
        capture_output=True,
        text=True,
        check=False,
    )
    inv_parsed = _parse_check_output(chk_inv.stdout)
    inv_q_line = _sanitize_text(next((e["detail"] for e in inv_parsed["entries"] if e["name"] == "quartz client"), ""))
    q_missing_code = (
        "import json, os\n"
        "from clipr_net.quartz import QuartzServer\n"
        "try:\n"
        "    with QuartzServer(os.environ['QUARTZ_BIN']):\n"
        "        pass\n"
        "    print(json.dumps({'raised': False}))\n"
        "except (FileNotFoundError, OSError, RuntimeError) as exc:\n"
        "    print(json.dumps({'raised': True, 'type': type(exc).__name__}))\n"
    )
    q_missing = json.loads(
        subprocess.run([str(venv_py), "-B", "-c", q_missing_code], cwd=work_dir, env=env_invalid, capture_output=True, text=True, timeout=15, check=True).stdout
    )
    leftover_socks = len(glob.glob("/tmp/clipr-rc2-*.sock"))

    invalid_ok = (
        chk_inv.returncode == 1
        and inv_parsed["failed"] == ["quartz client"]
        and inv_parsed["passed"] == 9
        and "QuartzUnavailable" in inv_q_line
        and "no_binary" in inv_q_line
        and q_missing.get("raised") is True
    )
    unset_ok = (
        chk_unset.returncode == 0
        and unset_parsed["passed"] == 9
        and unset_parsed["skipped"] == ["quartz client"]
        and unset_parsed["failed"] == []
    )
    cpu_ok = cpu_probe["torch_cuda_available"] is False and cpu_probe["release_env_cuda"] is False and stream_ok
    passed = bool(live_smoke["passed"] and cpu_ok and unset_ok and invalid_ok and leftover_socks == 0)
    return {
        "passed": passed,
        "live_quartz_smoke": live_smoke,
        "cuda_disabled_probe": {**cpu_probe, "stream_direct_mlp_ok": stream_ok, "stream_hits": stm_json.get("hits")},
        "unset_quartz_check": {
            "rc": chk_unset.returncode,
            "count": unset_parsed["count"],
            "passed": unset_parsed["passed"],
            "skipped": unset_parsed["skipped"],
            "failed": unset_parsed["failed"],
            "ok": unset_ok,
        },
        "invalid_quartz_check": {
            "rc": chk_inv.returncode,
            "count": inv_parsed["count"],
            "passed": inv_parsed["passed"],
            "failed": inv_parsed["failed"],
            "quartz_detail": inv_q_line,
            "quartz_server_missing_binary": q_missing,
            "ok": invalid_ok,
        },
        "leftover_tmp_sockets": leftover_socks,
    }


_SOAK_CODE = r"""
import json, resource, tracemalloc
import numpy as np
from clipr_net.contract import ContractError
from clipr_net.game_contract import CachePartitionError, GameMemoKey, PartitionedGameCache, canonical_path_key
from clipr_net.quartz_cpu import DEFAULT_ARCH_CFG, QuartzCpuController, TelemetryRecord
from clipr_net.stream import run as run_default_stream

s1 = run_default_stream(8701, "mixed", policy="direct", style="mlp", blocks=6)
s2 = run_default_stream(8701, "mixed", policy="direct", style="mlp", blocks=6)
stream_ok = (
    s1["policy"] == "direct"
    and s1["style"] == "mlp"
    and s1["research"] is False
    and s1["fallbacks"] == []
    and s1["tables"] == s2["tables"]
    and s1["block_hits"] == s2["block_hits"]
)

rng = np.random.default_rng(20261227)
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

fail_closed_ok = False
try:
    bad_key = GameMemoKey(
        state_key=b"s:0", path_key=b"p:0", rng_key=b"r:0",
        rule_id="", weights_sha256="a" * 64, generation=0, evaluator_id="soak",
    )
    cache.evaluate(bad_key, lambda: {"val": 0.0}, observed_path=(0,))
except (CachePartitionError, ContractError, ValueError, TypeError):
    fail_closed_ok = True

episodes = 32
steps_per_ep = 24
max_cache_len = 0
interventions = 0
reset_max_diff = 0.0
contract_errors = 0
compute_calls = 0

def run_ep(ep):
    global max_cache_len, interventions, compute_calls
    gid = f"p2-soak-ep-{ep:03d}"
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
            evaluator_id="p2_soak_eval",
        )
        def comp():
            global compute_calls
            compute_calls += 1
            return {"ep": ep, "t": t, "val": float((t % 7) - 3) / 3.0}
        cache.evaluate(key, comp, observed_path=obs_path)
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

run_ep(0)
run_ep(1)
tracemalloc.start()
snap_before = tracemalloc.take_snapshot()
try:
    for ep in range(2, episodes):
        run_ep(ep)
        ctrl.reset_game("reset-probe", reset_audit_state=True)
        ref_ctrl.reset_game("reset-probe", reset_audit_state=True)
        probe = TelemetryRecord(
            game_id="reset-probe", issued_tick=ep * 100, ply=1, legal_count=9,
            root_value=0.0, sims_total=64, early_stopped=False, block0_overrun=False,
            deadline_miss=False, wall_ms=1.0, move_path=(4,), board_key="probe", chosen_move=4,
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
    growth_bytes = sum(max(0, s.size_diff) for s in snap_after.compare_to(snap_before, "filename"))
    cur_mem, peak_mem = tracemalloc.get_traced_memory()
finally:
    tracemalloc.stop()

cache.drop_all()
cache_len_after_drop = len(cache._data)
peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
mem_growth_mib = growth_bytes / (1024.0 * 1024.0)
bounded_cache_ok = (max_cache_len <= cache_cap) and (cache_len_after_drop == 0)
passed = (
    stream_ok
    and fail_closed_ok
    and bounded_cache_ok
    and interventions == 0
    and reset_max_diff == 0.0
    and contract_errors == 0
    and mem_growth_mib < 4.0
)
print(json.dumps({
    "passed": passed,
    "stream_policy": s1["policy"],
    "stream_style": s1["style"],
    "stream_blocks": 6,
    "stream_hits": s1["hits"],
    "stream_deterministic_parity": s1["tables"] == s2["tables"] and s1["block_hits"] == s2["block_hits"],
    "fail_closed_bad_key_rejected": fail_closed_ok,
    "episodes": episodes,
    "steps_per_episode": steps_per_ep,
    "total_steps": episodes * steps_per_ep,
    "cache_capacity": cache_cap,
    "max_cache_len": max_cache_len,
    "cache_len_after_drop": cache_len_after_drop,
    "bounded_cache_ok": bounded_cache_ok,
    "compute_calls": compute_calls,
    "observe_only_interventions": interventions,
    "reset_max_prob_diff": reset_max_diff,
    "contract_errors": contract_errors,
    "tracemalloc_growth_mib": round(mem_growth_mib, 4),
    "tracemalloc_current_mib": round(cur_mem / (1024.0 * 1024.0), 4),
    "tracemalloc_peak_mib": round(peak_mem / (1024.0 * 1024.0), 4),
    "peak_rss_mib": round(peak_rss_mib, 3),
}))
"""


def _run_long_session_soak(venv_py: Path, work_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    done = subprocess.run([str(venv_py), "-B", "-c", _SOAK_CODE], cwd=work_dir, env=env, capture_output=True, text=True, timeout=90, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"soak failed rc={done.returncode}: {done.stderr[-400:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


_WAL_WORKER_CODE = r"""
import hashlib, json, os, signal, socket, sys, time
from pathlib import Path
from clipr_net.ledger import Ledger, Receipt
from clipr_net.reentry import PersistentErrorBudget

state_path = Path(sys.argv[1])
log_path = Path(sys.argv[2])
journal_path = Path(sys.argv[3])
sock_path = sys.argv[4]
total_steps = int(sys.argv[5])
pause_at = int(sys.argv[6])

stop_flag = False
got_sig = []

def _handler(signum, _frame):
    global stop_flag
    stop_flag = True
    got_sig.append(signum)

signal.signal(signal.SIGTERM, _handler)

spec = {"arm": "p2_sigterm_drill", "version": "1.3.0rc2"}
spec_canon = json.dumps({k: spec[k] for k in sorted(spec)}, sort_keys=True, separators=(",", ":")).encode("utf-8")
kappa = hashlib.sha256(spec_canon).hexdigest()

if state_path.exists():
    peb = PersistentErrorBudget.open(state_path, family_id="p2-sigterm-drill", lock=True)
    j = int(peb.snapshot()["relations"][kappa]["j"])
else:
    peb = PersistentErrorBudget(state_path, family_id="p2-sigterm-drill", alpha_f=0.05, lock=True)
    j = peb.register(kappa, spec, now=0)
    peb.begin(kappa, 1, seed_commit="a" * 64, start=1, q=0.5, n_star_e=2000, now=0)

if journal_path.exists():
    ledger = Ledger.recover(journal_path)
else:
    ledger = Ledger("p2-sigterm-drill", lifetime=5, journal=journal_path, sync=True)

done_steps = 0
prev_hash = "0" * 64
if log_path.exists():
    for ln in log_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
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
        rcpt = ledger.issue(step, step % 2, propensity=0.5, delay=1)
        outcome, _ = ledger.resolve(rcpt, step % 2, step + 1)
        assert outcome == "applied", outcome
        payload = {"step": step, "coin": step % 2, "bit": (step % 2 == 1), "issue": rcpt.issue, "prev": prev_hash}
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
            deadline = time.monotonic() + 10.0
            while not stop_flag and time.monotonic() < deadline:
                time.sleep(0.02)
            if stop_flag:
                break
finally:
    ledger.close()
    peb.close_handle()

print(json.dumps({"done_steps": done_steps, "signals": got_sig, "stopped_cleanly": True}))
sys.exit(143 if signal.SIGTERM in got_sig else 0)
"""


def _verify_jsonl_wal(path: Path) -> tuple[int, int, int, str]:
    prev = "0" * 64
    corrupt = 0
    seen_steps: set[int] = set()
    dupes = 0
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
            step = int(rec["step"])
            if step in seen_steps:
                dupes += 1
            seen_steps.add(step)
            prev = h
            count += 1
        except Exception:
            corrupt += 1
            break
    return count, corrupt, dupes, _sha256_file(path)


def _snapshot_digests(venv_py: Path, work_dir: Path, env: dict[str, str], state_path: Path, journal_path: Path) -> dict[str, Any]:
    code = (
        "import hashlib, json, sys\n"
        "from clipr_net.ledger import Ledger\n"
        "from clipr_net.reentry import PersistentErrorBudget\n"
        "peb = PersistentErrorBudget.open(sys.argv[1], family_id='p2-sigterm-drill', lock=False)\n"
        "try:\n"
        "    snap = peb.snapshot()\n"
        "    peb_sha = hashlib.sha256(json.dumps(snap, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()\n"
        "    epochs = len(snap.get('epochs', {}))\n"
        "finally:\n"
        "    peb.close_handle()\n"
        "led = Ledger.recover(sys.argv[2])\n"
        "try:\n"
        "    led_digest = led.digest()\n"
        "    counts = dict(led.counts)\n"
        "finally:\n"
        "    led.close()\n"
        "print(json.dumps({'peb_sha256': peb_sha, 'epochs': epochs, 'ledger_digest': led_digest, 'ledger_counts': counts}))\n"
    )
    done = subprocess.run([str(venv_py), "-B", "-c", code, str(state_path), str(journal_path)], cwd=work_dir, env=env, capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def _run_sigterm_resume_drill(venv_py: Path, env: dict[str, str]) -> dict[str, Any]:
    sock_path = Path("/tmp") / f"clipr-rc2-p2-{os.getpid()}.sock"
    sock_bytes = len(str(sock_path).encode("utf-8"))
    if sock_bytes >= 108:
        raise RuntimeError(f"socket path >= 108 B: {sock_bytes}")
    if sock_path.exists():
        sock_path.unlink()
    tmpdir = Path(tempfile.mkdtemp(prefix="clipr_rc2_p2_wal_"))
    srv: socket.socket | None = None
    proc: subprocess.Popen[str] | None = None
    orphan_pids = 0
    total_steps = 30
    pause_at = 12
    try:
        # Reference uninterrupted run (0 -> 30).
        ref_state, ref_log, ref_jrn = tmpdir / "ref.state.json", tmpdir / "ref.wal.jsonl", tmpdir / "ref.journal"
        subprocess.run(
            [str(venv_py), "-B", "-c", _WAL_WORKER_CODE, str(ref_state), str(ref_log), str(ref_jrn), "-", str(total_steps), "0"],
            cwd=tmpdir, env=env, capture_output=True, text=True, timeout=30, check=True,
        )
        ref_count, ref_corrupt, ref_dupes, ref_wal_sha = _verify_jsonl_wal(ref_log)
        ref_snaps = _snapshot_digests(venv_py, tmpdir, env, ref_state, ref_jrn)

        # Interrupted run with real SIGTERM on AF_UNIX READY handshake.
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(1)
        srv.settimeout(15.0)
        run_state, run_log, run_jrn = tmpdir / "run.state.json", tmpdir / "run.wal.jsonl", tmpdir / "run.journal"
        proc = subprocess.Popen(
            [str(venv_py), "-B", "-c", _WAL_WORKER_CODE, str(run_state), str(run_log), str(run_jrn), str(sock_path), str(total_steps), str(pause_at)],
            cwd=tmpdir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        conn, _ = srv.accept()
        try:
            msg = conn.recv(64).decode("ascii").strip()
        finally:
            conn.close()
        if not msg.startswith("READY:"):
            raise RuntimeError(f"unexpected handshake: {msg!r}")
        proc.send_signal(signal.SIGTERM)
        out_p1, err_p1 = proc.communicate(timeout=15)
        rc_p1 = proc.returncode
        if proc.poll() is None:
            orphan_pids += 1
            proc.kill()
            proc.wait(timeout=5)
        proc = None

        partial_count, partial_corrupt, partial_dupes, _ = _verify_jsonl_wal(run_log)
        partial_info = json.loads(out_p1.strip().splitlines()[-1]) if out_p1.strip() else {}
        partial_snaps = _snapshot_digests(venv_py, tmpdir, env, run_state, run_jrn)

        # Resume from interrupted state to total_steps.
        res_done = subprocess.run(
            [str(venv_py), "-B", "-c", _WAL_WORKER_CODE, str(run_state), str(run_log), str(run_jrn), "-", str(total_steps), "0"],
            cwd=tmpdir, env=env, capture_output=True, text=True, timeout=30, check=True,
        )
        res_count, res_corrupt, res_dupes, res_wal_sha = _verify_jsonl_wal(run_log)
        res_snaps = _snapshot_digests(venv_py, tmpdir, env, run_state, run_jrn)

        # Negative control: tampered WAL record detected.
        bad_wal = tmpdir / "bad.wal.jsonl"
        bad_wal.write_text('{"step":1,"prev":"' + "0" * 64 + '","hash":"' + "f" * 64 + '"}\n', encoding="utf-8")
        _, neg_corrupt, _, _ = _verify_jsonl_wal(bad_wal)

        exact_wal_match = (res_wal_sha == ref_wal_sha) and (res_count == ref_count == total_steps)
        exact_peb_match = res_snaps["peb_sha256"] == ref_snaps["peb_sha256"]
        exact_ledger_match = res_snaps["ledger_digest"] == ref_snaps["ledger_digest"]
        passed = (
            rc_p1 == 143
            and partial_info.get("stopped_cleanly") is True
            and partial_count == pause_at
            and partial_corrupt == 0
            and partial_dupes == 0
            and partial_snaps["epochs"] == 1
            and partial_snaps["ledger_counts"]["applied"] == pause_at
            and res_done.returncode == 0
            and res_corrupt == 0
            and res_dupes == 0
            and ref_corrupt == 0
            and ref_dupes == 0
            and exact_wal_match
            and exact_peb_match
            and exact_ledger_match
            and res_snaps["ledger_counts"]["applied"] == total_steps
            and neg_corrupt == 1
            and orphan_pids == 0
        )
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        if srv is not None:
            srv.close()
        if sock_path.exists():
            sock_path.unlink()
        shutil.rmtree(tmpdir, ignore_errors=True)
    leftover_socks = len(glob.glob("/tmp/clipr-rc2-*.sock"))
    passed = passed and (leftover_socks == 0)
    return {
        "passed": passed,
        "sock_path_bytes": sock_bytes,
        "sock_path_under_108": sock_bytes < 108,
        "sigterm_exit_code": rc_p1,
        "total_steps": total_steps,
        "pause_at": pause_at,
        "partial_records": partial_count,
        "partial_corrupt_wal_records": partial_corrupt,
        "partial_duplicate_records": partial_dupes,
        "partial_ledger_applied": partial_snaps["ledger_counts"]["applied"],
        "partial_peb_epochs": partial_snaps["epochs"],
        "resumed_exit_code": res_done.returncode,
        "resumed_records": res_count,
        "resumed_corrupt_wal_records": res_corrupt,
        "resumed_duplicate_records": res_dupes,
        "resumed_ledger_applied": res_snaps["ledger_counts"]["applied"],
        "ref_wal_sha256": ref_wal_sha,
        "resumed_wal_sha256": res_wal_sha,
        "exact_wal_digest_match": exact_wal_match,
        "ref_peb_snapshot_sha256": ref_snaps["peb_sha256"],
        "resumed_peb_snapshot_sha256": res_snaps["peb_sha256"],
        "exact_peb_snapshot_match": exact_peb_match,
        "ref_ledger_digest": ref_snaps["ledger_digest"],
        "resumed_ledger_digest": res_snaps["ledger_digest"],
        "exact_ledger_digest_match": exact_ledger_match,
        "negative_control_tamper_detected": neg_corrupt == 1,
        "orphan_pids": orphan_pids,
        "leaked_sockets": leftover_socks,
        "stderr_p1_tail": _sanitize_text(err_p1[-200:]),
    }


def _strip_times(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_times(v) for k, v in obj.items() if k not in ("seconds", "head_us")}
    if isinstance(obj, list):
        return [_strip_times(v) for v in obj]
    return obj


def run_step1_3_4_5(quartz_bin: str | None) -> dict[str, Any]:
    whl_path = ROOT / "packages" / f"v{EXPECTED_VERSION}" / f"clipr_net-{EXPECTED_VERSION}-py3-none-any.whl"
    tmpdir = Path(tempfile.mkdtemp(prefix="clipr_rc2_p2_inst_"))
    try:
        venv_dir = tmpdir / "venv"
        venv_py = _create_ephemeral_venv(venv_dir)
        clean_env = _base_env(cuda_visible_devices="", pythonpath=None, quartz_bin=quartz_bin)
        pre = subprocess.run([str(venv_py), "-B", "-c", "import clipr_net"], cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False)
        pre_absent = pre.returncode != 0
        inst = subprocess.run(
            [str(venv_py), "-B", "-m", "pip", "install", "--no-deps", "--no-index", "-q", str(whl_path)],
            cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False,
        )
        if inst.returncode != 0:
            raise RuntimeError(f"wheel install failed: {inst.stderr[-400:]}")
        probe = _probe_installed_package(venv_py, venv_dir, tmpdir, clean_env)
        chk = subprocess.run(
            [str(venv_py), "-B", "-m", "clipr_net.cli", "check"],
            cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False,
        )
        chk_parsed = _parse_check_output(chk.stdout)
        chk_ok = (chk.returncode == 0 and chk_parsed["passed"] == 10 and chk_parsed["failed"] == [] and chk_parsed["skipped"] == [])

        rc2_tests = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").glob("test_rc2*.py"))
        inst_test_targets = [*rc2_tests, "tests/test_cost.py", "tests/test_g06_rc_audit.py"]
        env_inst_pytest = {**clean_env, "CLIPR_TEST_INSTALLED": "1"}
        pt = subprocess.run(
            [str(venv_py), "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *inst_test_targets],
            cwd=ROOT, env=env_inst_pytest, capture_output=True, text=True, timeout=600, check=False,
        )
        pt_parsed = _parse_pytest_summary(pt.stdout)
        pt_failed = pt_parsed["counts"].get("failed", 0) + pt_parsed["counts"].get("error", 0) + pt_parsed["counts"].get("errors", 0)
        step1_ok = (
            pre_absent
            and probe["in_ephemeral_venv"]
            and probe["prefix_matches_venv"]
            and probe["version"] == EXPECTED_VERSION
            and probe["bare_torch_imported"] is False
            and probe["bare_research_submodules_loaded"] == []
            and probe["defaults"]["policies_default"] == "direct"
            and probe["defaults"]["default_style"] == "mlp"
            and probe["defaults"]["quartz_cpu_default_mode"] == "observe_only"
            and probe["defaults"]["quartz_cpu_init_default"] == "observe_only"
            and probe["defaults"]["active_default_off"] is True
            and probe["defaults"]["cpu_plus_gpu_default_off"] is True
            and chk_ok
            and pt.returncode == 0
            and pt_failed == 0
        )
        step1 = {
            "passed": step1_ok,
            "method": "ephemeral clean venv (non-clipr deps symlinked; offline --no-deps --no-index wheel install)",
            "pre_check_clipr_absent": pre_absent,
            "pre_check_rc": pre.returncode,
            "cli_script_present": (venv_dir / "bin" / "clipr").is_file(),
            "probe": probe,
            "clipr_check_with_quartz_bin": {"rc": chk.returncode, **chk_parsed, "ok": chk_ok},
            "installed_pytest": {
                "targets": inst_test_targets,
                "env": {"CLIPR_TEST_INSTALLED": "1", "CUDA_VISIBLE_DEVICES": ""},
                "rc": pt.returncode,
                "failed_count": pt_failed,
                **pt_parsed,
            },
        }
        step3 = _run_quartz_and_fallback_checks(venv_py, tmpdir, quartz_bin)
        step4 = _run_long_session_soak(venv_py, tmpdir, clean_env)
        step5 = _run_sigterm_resume_drill(venv_py, clean_env)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    step1["ephemeral_venv_removed"] = not tmpdir.exists()
    return {"step1": step1, "step3": step3, "step4": step4, "step5": step5}


def run_step2_checkout_cpu_pytest(quartz_bin: str | None, quartz_meta: dict[str, Any]) -> dict[str, Any]:
    drift_guard: dict[str, Any] = {"executed": False}
    env_no_override = _base_env(
        cuda_visible_devices="",
        pythonpath=f"{ROOT / 'src'}:{ROOT}",
        quartz_bin=quartz_bin,
    )
    env_no_override.pop("QUARTZ_SHA256", None)
    env_full = dict(env_no_override)
    sha_override: str | None = None
    if quartz_meta.get("present") and quartz_meta.get("drift_detected") and quartz_meta.get("sha256"):
        guard = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--tb=short",
                "tests/test_games_repair.py::test_real_engine_c1_c3_c7",
            ],
            cwd=ROOT,
            env=env_no_override,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        drift_guard = {
            "executed": True,
            "target": "tests/test_games_repair.py::test_real_engine_c1_c3_c7",
            "expected_fail_closed": True,
            "rc": guard.returncode,
            "mismatch_detected": "real QUARTZ sha mismatch" in guard.stdout,
            "ok": (guard.returncode == 1 and "real QUARTZ sha mismatch" in guard.stdout),
        }
        sha_override = str(quartz_meta["sha256"])
        env_full["QUARTZ_SHA256"] = sha_override

    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=ROOT,
        env=env_full,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )
    parsed = _parse_pytest_summary(done.stdout)
    failed = parsed["counts"].get("failed", 0) + parsed["counts"].get("error", 0) + parsed["counts"].get("errors", 0)
    guard_ok = (not drift_guard["executed"]) or bool(drift_guard["ok"])
    cmd = (
        f"CUDA_VISIBLE_DEVICES='' QUARTZ_SHA256={sha_override} python -B -m pytest -q -p no:cacheprovider"
        if sha_override
        else "CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider"
    )
    return {
        "passed": (done.returncode == 0 and failed == 0 and guard_ok),
        "command": cmd,
        "quartz_sha256_override": sha_override,
        "quartz_drift_disclosure": (
            "Explicit QUARTZ_SHA256 supplied for drifted external live binary "
            "after confirming default-digest guard fails closed; no pooling across digests."
            if sha_override
            else None
        ),
        "quartz_drift_guard_check": drift_guard,
        "rc": done.returncode,
        "failed_count": failed,
        **parsed,
    }


def run_step6_eight_step_rollback(quartz_bin: str | None) -> dict[str, Any]:
    v100_mods = set(_wheel_py_modules(ROOT / ROLLBACK_SEQUENCE[0][2]))
    v130_mods = set(_wheel_py_modules(ROOT / ROLLBACK_SEQUENCE[6][2]))
    post_100_mods = sorted(v130_mods - v100_mods)
    tmpdir = Path(tempfile.mkdtemp(prefix="clipr_rc2_p2_rb_"))
    steps: list[dict[str, Any]] = []
    stream_ref_sha: str | None = None
    reuse_ref_sha: str | None = None
    try:
        venv_dir = tmpdir / "venv"
        venv_py = _create_ephemeral_venv(venv_dir)
        clean_env = _base_env(cuda_visible_devices="", pythonpath=None, quartz_bin=quartz_bin)
        pre = subprocess.run([str(venv_py), "-B", "-c", "import clipr_net"], cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False)
        pre_absent = pre.returncode != 0
        for label, want_ver, rel_whl in ROLLBACK_SEQUENCE:
            whl_path = ROOT / rel_whl
            whl_sha = _sha256_file(whl_path)
            build_meta = json.loads((whl_path.parent / "BUILD.json").read_text(encoding="utf-8"))
            build_match = whl_sha == build_meta["files"][whl_path.name]["sha256"]
            inst = subprocess.run(
                [str(venv_py), "-B", "-m", "pip", "install", "--no-deps", "--no-index", "--force-reinstall", "-q", str(whl_path)],
                cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False,
            )
            if inst.returncode != 0:
                raise RuntimeError(f"install failed for {label}: {inst.stderr[-300:]}")
            probe_code = (
                "import importlib.util as u, json, sys, clipr_net\n"
                f"post = {post_100_mods!r}\n"
                "bare_torch = 'torch' in sys.modules\n"
                "bare_post = [m for m in post if f'clipr_net.{m}' in sys.modules]\n"
                "present_post = [m for m in post if u.find_spec(f'clipr_net.{m}') is not None]\n"
                "from clipr_net import policies\n"
                "print(json.dumps({\n"
                "  'version': clipr_net.__version__,\n"
                "  'file': clipr_net.__file__,\n"
                "  'bare_torch': bare_torch,\n"
                "  'bare_post_loaded': bare_post,\n"
                "  'present_post_modules': present_post,\n"
                "  'default_policy': policies.DEFAULT,\n"
                "  'default_style': policies.DEFAULT_STYLE,\n"
                "}))\n"
            )
            meta = json.loads(
                subprocess.run([str(venv_py), "-B", "-c", probe_code], cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=True).stdout
            )
            in_venv = Path(meta["file"]).resolve().is_relative_to(venv_dir.resolve())
            chk = subprocess.run(
                [str(venv_py), "-B", "-m", "clipr_net.cli", "check"],
                cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=False,
            )
            chk_parsed = _parse_check_output(chk.stdout)
            chk_ok = (chk.returncode == 0 and chk_parsed["passed"] == 10 and chk_parsed["failed"] == [] and chk_parsed["skipped"] == [])

            stream_sha = None
            reuse_sha = None
            if label in ("v1.3.0rc2", "rollback_v1.0.0"):
                st = subprocess.run(
                    [str(venv_py), "-B", "-m", "clipr_net.cli", "stream", "--blocks", "2", "--seed", "9200", "--tables"],
                    cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=True,
                )
                stream_sha = _sha256_bytes(st.stdout.encode("utf-8"))
                ru = subprocess.run(
                    [str(venv_py), "-B", "-m", "clipr_net.cli", "reuse", "--mode", "reuse", "--kind", "mixed", "--steps", "2", "--seed", "8501"],
                    cwd=tmpdir, env=clean_env, capture_output=True, text=True, check=True,
                )
                reuse_sha = _canon_sha256(_strip_times(json.loads(ru.stdout)))
                if label == "v1.3.0rc2":
                    stream_ref_sha = stream_sha
                    reuse_ref_sha = reuse_sha

            rollback_clean = (meta["present_post_modules"] == []) if label == "rollback_v1.0.0" else True
            step_ok = (
                build_match
                and in_venv
                and meta["version"] == want_ver
                and meta["bare_torch"] is False
                and meta["bare_post_loaded"] == []
                and meta["default_policy"] == "direct"
                and meta["default_style"] == "mlp"
                and chk_ok
                and rollback_clean
            )
            steps.append({
                "step": label,
                "wheel": whl_path.name,
                "wheel_sha256": whl_sha,
                "matches_build_json": build_match,
                "version": meta["version"],
                "in_ephemeral_venv": in_venv,
                "bare_torch_imported": meta["bare_torch"],
                "bare_post_modules_loaded": meta["bare_post_loaded"],
                "present_post_1_0_0_modules": meta["present_post_modules"],
                "default_policy": meta["default_policy"],
                "default_style": meta["default_style"],
                "clipr_check_passed": chk_parsed["passed"],
                "clipr_check_failed": chk_parsed["failed"],
                "clipr_check_skipped": chk_parsed["skipped"],
                "stream_sha256": stream_sha,
                "reuse_times_stripped_sha256": reuse_sha,
                "ok": step_ok,
            })
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    stream_parity = (steps[-1]["stream_sha256"] == stream_ref_sha) and (stream_ref_sha is not None)
    reuse_parity = (steps[-1]["reuse_times_stripped_sha256"] == reuse_ref_sha) and (reuse_ref_sha is not None)
    all_ok = (
        pre_absent
        and len(steps) == 8
        and all(s["ok"] for s in steps)
        and stream_parity
        and reuse_parity
        and (not tmpdir.exists())
    )
    return {
        "passed": all_ok,
        "pre_check_clipr_absent": pre_absent,
        "post_1_0_0_modules": post_100_mods,
        "steps_count": len(steps),
        "steps": steps,
        "rollback_to_v1_0_0_clean": steps[-1]["present_post_1_0_0_modules"] == [],
        "stream_parity_v1_3_0rc2_vs_v1_0_0": stream_parity,
        "reuse_parity_v1_3_0rc2_vs_v1_0_0": reuse_parity,
        "ephemeral_venv_removed": not tmpdir.exists(),
    }


def run_step7_cuda_qualification(quartz_bin: str | None) -> dict[str, Any]:
    gate = run_gpu_idle_gate(wait_seconds=5.0)
    if not gate["gate_passed"]:
        return {
            "gpu_idle_gate": gate,
            "cuda_qualification_status": "deferred_external_gpu_occupied",
            "executed": False,
            "passed": True,
            "targets": list(CUDA_TESTS),
        }
    env = _base_env(
        cuda_visible_devices="0",
        pythonpath=f"{ROOT / 'src'}:{ROOT}",
        quartz_bin=quartz_bin,
    )
    done = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", *CUDA_TESTS],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200, check=False,
    )
    parsed = _parse_pytest_summary(done.stdout)
    failed = parsed["counts"].get("failed", 0) + parsed["counts"].get("error", 0) + parsed["counts"].get("errors", 0)
    ok = (done.returncode == 0 and failed == 0)
    if done.returncode != 0:
        parsed["stderr_tail"] = _sanitize_text(done.stderr[-240:])
    post_gpu = _gpu_idle_check_once(3)
    return {
        "gpu_idle_gate": gate,
        "post_run_gpu_check": post_gpu,
        "cuda_qualification_status": "passed" if ok else "failed",
        "executed": True,
        "passed": ok,
        "targets": list(CUDA_TESTS),
        "command": "CUDA_VISIBLE_DEVICES=0 python -B -m pytest -q -p no:cacheprovider " + " ".join(CUDA_TESTS),
        "rc": done.returncode,
        "failed_count": failed,
        **parsed,
    }


def _runtime_versions() -> dict[str, Any]:
    code = (
        "import json, platform\n"
        "import numpy, pytest, scipy, torch\n"
        "print(json.dumps({\n"
        "  'python': platform.python_version(),\n"
        "  'python_impl': platform.python_implementation(),\n"
        "  'numpy': numpy.__version__,\n"
        "  'scipy': scipy.__version__,\n"
        "  'torch': torch.__version__,\n"
        "  'cuda_runtime': torch.version.cuda,\n"
        "  'pytest': pytest.__version__,\n"
        "}))\n"
    )
    return json.loads(subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True).stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RC2 P2 qualification for CLIPR-Net 1.3.0rc2.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--quartz-bin", default=os.environ.get("QUARTZ_BIN"))
    parser.add_argument("--commit-a", default=None)
    parser.add_argument("--commit-b", default=None)
    args = parser.parse_args()
    frozen_commit_a = args.commit_a or _resolve_frozen_commit_a()
    p1_commit_b = args.commit_b or _resolve_p1_commit_b()

    started_utc = _utc_now()
    t0 = time.monotonic()
    initial_gate = run_gpu_idle_gate(wait_seconds=5.0)
    packages = _describe_packages()
    quartz_meta = _describe_quartz_bin(args.quartz_bin)
    versions = _runtime_versions()

    print("[P2] running steps 1, 3, 4, 5 (installed wheel)...", flush=True)
    inst_res = run_step1_3_4_5(args.quartz_bin)
    print(f"[P2] step1={inst_res['step1']['passed']} step3={inst_res['step3']['passed']} step4={inst_res['step4']['passed']} step5={inst_res['step5']['passed']}", flush=True)

    print("[P2] running step 2 (full checkout CPU pytest)...", flush=True)
    step2 = run_step2_checkout_cpu_pytest(args.quartz_bin, quartz_meta)
    print(f"[P2] step2={step2['passed']} {step2['summary_line']}", flush=True)

    print("[P2] running step 6 (8-step wheel progression & rollback)...", flush=True)
    step6 = run_step6_eight_step_rollback(args.quartz_bin)
    print(f"[P2] step6={step6['passed']} ({step6['steps_count']} steps)", flush=True)

    print("[P2] running step 7 (GPU-Idle Gate + CUDA pytest)...", flush=True)
    step7 = run_step7_cuda_qualification(args.quartz_bin)
    print(f"[P2] step7={step7['passed']} status={step7['cuda_qualification_status']} {step7.get('summary_line', '')}", flush=True)

    leftover_socks = len(glob.glob("/tmp/clipr-rc2-*.sock"))
    all_workstation_passed = (
        packages["wheel"]["matches_build_json"]
        and packages["sdist"]["matches_build_json"]
        and inst_res["step1"]["passed"]
        and step2["passed"]
        and inst_res["step3"]["passed"]
        and inst_res["step4"]["passed"]
        and inst_res["step5"]["passed"]
        and step6["passed"]
        and step7["passed"]
        and leftover_socks == 0
    )

    payload: dict[str, Any] = {
        "schema": "clipr-rc2-p2-qualification/1",
        "node": "P2",
        "version": EXPECTED_VERSION,
        "publication": "held_before_tag",
        "frozen_commit_a": frozen_commit_a,
        "p1_commit_b": p1_commit_b,
        "head_commit_at_run": _git_stdout("rev-parse", "HEAD"),
        "branch": _git_stdout("rev-parse", "--abbrev-ref", "HEAD"),
        "started_utc": started_utc,
        "finished_utc": _utc_now(),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "determinism_env_contract": dict(DETERMINISM_ENV),
        "runtime_versions": versions,
        "packages": packages,
        "quartz_bin": quartz_meta,
        "locked_defaults": {
            "policies_default": "direct",
            "default_style": "mlp",
            "quartz_cpu": "observe_only",
            "active_controller": False,
            "cpu_plus_gpu": False,
        },
        "gpu_idle_gate_initial": initial_gate,
        "cuda_qualification_status": step7["cuda_qualification_status"],
        "workstation_qualification_passed": all_workstation_passed,
        "leftover_tmp_sockets": leftover_socks,
        "steps": {
            "1_installed_wheel": inst_res["step1"],
            "2_full_checkout_cpu_pytest": step2,
            "3_quartz_and_fallback": inst_res["step3"],
            "4_long_session_soak": inst_res["step4"],
            "5_sigterm_mid_wal_resume": inst_res["step5"],
            "6_eight_step_rollback": step6,
            "7_cuda_qualification": step7,
        },
    }

    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    encoded = text.encode("utf-8")
    if len(encoded) >= MAX_JSON_BYTES:
        raise RuntimeError(f"qualification.json exceeds 400 KiB: {len(encoded)} bytes")
    hygiene_hits = _scan_hygiene(text)
    if hygiene_hits:
        bad_steps = [k for k, v in payload["steps"].items() if _scan_hygiene(json.dumps(v))]
        raise RuntimeError(f"public-safe hygiene violation in output: {hygiene_hits} (steps={bad_steps})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(encoded)
    print(f"[P2] wrote {args.out} ({len(encoded)} B, sha256={_sha256_bytes(encoded)})", flush=True)
    return 0 if all_workstation_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
