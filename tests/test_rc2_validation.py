"""RC2 validation checks safe under both checkout and CLIPR_TEST_INSTALLED=1."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import clipr_net
from clipr_net import policies, release

ROOT = Path(__file__).resolve().parents[1]
D1_FINDINGS = ROOT / "production" / "rc2" / "validation" / "D1" / "findings.json"
RESEARCH_LAZY_MODULES = (
    "capsule",
    "alin",
    "joint",
    "game_contract",
    "quartz_gpu",
    "quartz_cpu",
)


def test_rc2_version_and_locked_defaults():
    info = release.describe()
    assert clipr_net.__version__ == "1.3.0rc2"
    assert info["version"] == "1.3.0rc2"
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert info["default"] == {"policy": "direct", "style": "mlp"}
    not_supported_text = "\n".join(info["not_supported"]).lower()
    assert "observe_only" in not_supported_text
    assert "cpu_plus_gpu" in not_supported_text
    assert "deferred" in not_supported_text
    assert "drift" in not_supported_text


def test_rc2_bare_import_torch_and_research_free():
    code = (
        "import json, sys, clipr_net\n"
        f"lazy = {RESEARCH_LAZY_MODULES!r}\n"
        "loaded = [m for m in lazy if f'clipr_net.{m}' in sys.modules]\n"
        "print(json.dumps({'version': clipr_net.__version__, 'torch': 'torch' in sys.modules, 'lazy': loaded}))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    out = json.loads(done.stdout)
    assert out == {"version": "1.3.0rc2", "torch": False, "lazy": []}


def test_rc2_quartz_cpu_defaults_observe_only():
    code = (
        "import inspect, json, sys\n"
        "from clipr_net import quartz_cpu\n"
        "sig = inspect.signature(quartz_cpu.QuartzCpuController.__init__)\n"
        "print(json.dumps({"
        "'default_mode': quartz_cpu.DEFAULT_AUTHORITY_MODE, "
        "'modes': list(quartz_cpu.AUTHORITY_MODES), "
        "'init_default': sig.parameters['mode'].default, "
        "'torch': 'torch' in sys.modules"
        "}))\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    out = json.loads(done.stdout)
    assert out == {
        "default_mode": "observe_only",
        "modes": ["observe_only", "active"],
        "init_default": "observe_only",
        "torch": False,
    }


def test_rc2_quadratic_reduction_and_gl4_gauge_identity():
    rng = np.random.default_rng(20261227)
    max_quad_diff = 0.0
    max_glr_diff = 0.0
    for _ in range(24):
        x = rng.normal(size=(16, 4, 2))
        z = x - x.mean(axis=1, keepdims=True)
        axes = rng.normal(size=(4, 4))
        while np.linalg.cond(axes) > 10.0:
            axes = rng.normal(size=(4, 4))
        w = rng.normal(size=(4, 4))
        q = axes.T @ w @ axes

        # Exact reduction: tr((A Z)^T W (A Z)) == tr(Q (Z Z^T))
        for i in range(z.shape[0]):
            az = axes @ z[i]
            basis_score = float(np.trace(az.T @ w @ az))
            s = z[i] @ z[i].T
            quad_score = float(np.trace(q @ s))
            max_quad_diff = max(max_quad_diff, abs(basis_score - quad_score))

        # Exact GL(4) gauge invariance: G Z and (G^{-1})^T Q G^{-1}
        g = rng.normal(size=(4, 4))
        while np.linalg.cond(g) > 10.0:
            g = rng.normal(size=(4, 4))
        g_inv = np.linalg.inv(g)
        q_prime = g_inv.T @ q @ g_inv
        for i in range(z.shape[0]):
            s = z[i] @ z[i].T
            s_prime = (g @ z[i]) @ (g @ z[i]).T
            max_glr_diff = max(max_glr_diff, abs(float(np.trace(q @ s)) - float(np.trace(q_prime @ s_prime))))

    assert max_quad_diff <= 1e-12
    assert max_glr_diff <= 1e-12

    # C02 counterexample witness: identical 2nd moment S, distinct 4th moment.
    a = np.array([-1.0, -1.0, 1.0, 1.0], dtype=np.float64)
    b = np.array([-math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)], dtype=np.float64)
    assert abs(float(np.sum(a**2) - np.sum(b**2))) <= 1e-12
    assert abs(float(np.var(a, ddof=1) - np.var(b, ddof=1))) <= 1e-12
    assert abs(float(np.sum(a**4)) - 4.0) <= 1e-12
    assert abs(float(np.sum(b**4)) - 8.0) <= 1e-12


def test_rc2_d1_findings_summary_if_checkout():
    if not D1_FINDINGS.is_file():
        pytest.skip("checkout-only D1 findings JSON")
    data = json.loads(D1_FINDINGS.read_text(encoding="utf-8"))
    assert data["schema"] == "clipr-rc2-d1-findings/1"
    assert data["target"] == "1.3.0rc2"
    assert data["publication"] == "held_before_tag"
    assert data["default_policy_change_allowed"] is False
    assert data["recount_mismatches"] == 0
    assert data["exaggeration_violations"] == 0
    assert data["locked_defaults"] == {
        "policies_default": "direct",
        "default_style": "mlp",
        "quartz_cpu": "observe_only",
        "active_controller": False,
        "cpu_plus_gpu": False,
    }
    assert sorted(s["node"] for s in data["deferred_gpu_slices"]) == ["A1", "B1", "Q1"]
