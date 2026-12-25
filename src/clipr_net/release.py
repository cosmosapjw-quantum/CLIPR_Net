"""Scope of release candidate 1.1.0rc1, what it ships as a research feature, and what it does not claim.

Each entry names the node record under ``production/nodes`` of the source
checkout that holds its evidence. "Supported" means the interface is stable
and its stated property was verified; it is not a claim that the feature makes
a learner better.
"""

from __future__ import annotations

import os
import platform
import subprocess

from .policies import DEFAULT, DEFAULT_STYLE
from .policies import RESEARCH as RESEARCH_POLICIES

__all__ = ["NOT_SUPPORTED", "RESEARCH", "SUPPORTED", "describe"]

SUPPORTED = (
    ("contract", "Tick stream with isolated observations and original legal masks and a counterfactual leak check", "P1"),
    ("ledger", "Exactly-once feedback ledger with expiry, reset generations and crash recovery", "P2"),
    ("board", "Board model with a direct path and a relational branch that can be skipped per row; "
              "the certificate covers skipped rows. Use strict for a dense reference on uncertain batches", "P3"),
    ("gate, cache", "Decision-value arithmetic, mismatch monitor and exact memo of identical outputs", "P4"),
    ("cost", "Phase meter for selective execution", "P5"),
    ("stream, policies", f"Six-bit stream runner; default policy {DEFAULT!r} with style {DEFAULT_STYLE!r}", "P6"),
    ("games, search", "Game interface and deterministic PUCT with memoized evaluation; "
                      "verified on the 8-site ring and on tic-tac-toe", "P7"),
    ("quartz", "Client of the QUARTZ server, API 1.x; lane tictactoe, ways direct, cpu, gpu and both, "
               "verified against server 1.3.0 on Linux", "P8"),
)

RESEARCH = (
    ("policies", "Every stream policy other than the default: " + ", ".join(RESEARCH_POLICIES)
                 + ". Not ahead of the strongest simple control on the primary task; behind the direct table on "
                   "the second task. Needs research=True.", "P6"),
    ("stream", "Network styles other than 'mlp' on the six-bit stream. Behind the perceptron at equal updates "
               "and at equal time. Needs research=True.", "P6"),
    ("cache.TransferReuse", "Reuse of a decision across model versions under an audit licence. Off without consent; "
                            "the licence was never earned within a 16-block stream.", "P4, P6"),
    ("board", "Selective execution as a speed-up. On a GPU a partial selection was slower than the dense pass in "
              "30 of 36 measured configurations, every small-board one among them; on the CPU it saved time in 25 of "
              "27, but a sixteenth of the rows still cost 27 % to 95 % of the dense pass.", "P5"),
    ("reentry", "Opt-in randomized audits of a withdrawn guard (GuardReentry) plus research-only lease, "
                "persistent hash-chained WAL error-budget, e-LOND, and LeaseStateMachine extensions. Unused by the "
                "default direct/mlp path; GuardReentry itself has no persistence or multi-writer guarantee.", "J04"),
    ("joint", "Research-only two-arm probe/release DTOs, propensity/score commitments, issue-order delayed ledger, "
              "no-feedback twin, exact-binomial MEI design helpers, and streaming/screening utilities. Unused by the "
              "default direct/mlp path; in the locked J07 confirmation (128 CPU, 32 CUDA, underpowered_exploratory "
              "lock), joint_discovery_reentry beat best_unary (+1.7101 pp) but lost to direct_reinvest_steps "
              "(-1.1309 pp) and cheap_proxy (-1.6763 pp), so direct/mlp remains the default and experimental "
              "policies require research=True.", "J01, J02, J03, J07"),
)

NOT_SUPPORTED = (
    "QUARTZ lanes other than tictactoe: no position mapping is shipped",
    "QUARTZ server versions other than 1.3.0 with API 1.1: not tested",
    "Platforms other than Linux on x86-64: not tested; clipr_net.quartz needs POSIX pipes",
    "Bit-identical refits across processors or PyTorch builds: exact on the host that produced a record; "
    "on CUDA, deterministic refits require torch.use_deterministic_algorithms(True) and "
    "CUBLAS_WORKSPACE_CONFIG=:4096:8 set before CUDA initialization (cudnn.deterministic alone is "
    "insufficient for relational configurations with ALIN); elsewhere a close decision of a long relational "
    "fit can differ",
    "Any claim of playing strength or of a general advantage of selective recovery",
)


def _query_nvidia_smi(uuid):
    """Best-effort PCI bus ID and driver version for the active CUDA device."""
    cmd = ["nvidia-smi", "--query-gpu=pci.bus_id,driver_version", "--format=csv,noheader"]
    if uuid is not None:
        cmd.extend(["-i", f"GPU-{uuid}"])
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        return None, None
    if done.returncode != 0:
        return None, None
    lines = [line.strip() for line in done.stdout.splitlines() if line.strip()]
    if not lines:
        return None, None
    if uuid is None and len(lines) != 1:
        return None, None
    parts = [part.strip() for part in lines[0].split(",", 1)]
    if len(parts) != 2:
        return None, None
    return parts[0] or None, parts[1] or None


def describe():
    """Version, defaults, support table and the environment that is running."""
    from . import __version__

    env = dict(
        python=platform.python_version(),
        platform=platform.system(),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        load_average=list(os.getloadavg()) if hasattr(os, "getloadavg") else None,
        gpu_name=None,
        gpu_pci_bus_id=None,
        gpu_total_memory_bytes=None,
        gpu_compute_capability=None,
        gpu_multiprocessor_count=None,
        driver_version=None,
        cuda_runtime=None,
        cudnn_version=None,
        cudnn_conv_fp32_precision=None,
        matmul_fp32_precision=None,
        cudnn_deterministic=None,
        cudnn_benchmark=None,
        deterministic_algorithms=None,
    )
    try:
        import numpy

        env["numpy"] = numpy.__version__
    except ImportError:  # pragma: no cover - numpy is a hard dependency
        env["numpy"] = None
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a hard dependency
        env.update(torch=None, cuda=False)
    else:
        cuda_ok = bool(torch.cuda.is_available())
        env.update(torch=str(torch.__version__), cuda=cuda_ok)
        # Avoid legacy torch.backends.cudnn.allow_tf32: reading it after setting
        # cudnn.conv.fp32_precision raises RuntimeError in PyTorch 2.11.
        cudnn = getattr(torch.backends, "cudnn", None)
        cudnn_conv = getattr(cudnn, "conv", None)
        matmul = getattr(getattr(torch.backends, "cuda", None), "matmul", None)
        env["cudnn_conv_fp32_precision"] = getattr(cudnn_conv, "fp32_precision", None)
        env["matmul_fp32_precision"] = getattr(matmul, "fp32_precision", None)
        if cudnn is not None:
            det = getattr(cudnn, "deterministic", None)
            bench = getattr(cudnn, "benchmark", None)
            env["cudnn_deterministic"] = None if det is None else bool(det)
            env["cudnn_benchmark"] = None if bench is None else bool(bench)
        det_alg = getattr(torch, "are_deterministic_algorithms_enabled", None)
        if callable(det_alg):
            env["deterministic_algorithms"] = bool(det_alg())
        if cuda_ok:
            env["cuda_runtime"] = getattr(getattr(torch, "version", None), "cuda", None)
            ver_fn = getattr(cudnn, "version", None) if cudnn is not None else None
            env["cudnn_version"] = ver_fn() if callable(ver_fn) else None
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            env["gpu_name"] = str(props.name)
            env["gpu_total_memory_bytes"] = int(props.total_memory)
            env["gpu_compute_capability"] = f"{props.major}.{props.minor}"
            env["gpu_multiprocessor_count"] = int(props.multi_processor_count)
            uuid = getattr(props, "uuid", None)
            pci_bus_id, driver_version = _query_nvidia_smi(uuid)
            env["gpu_pci_bus_id"] = pci_bus_id
            env["driver_version"] = driver_version
    return dict(
        version=__version__,
        default=dict(policy=DEFAULT, style=DEFAULT_STYLE),
        research_policies=list(RESEARCH_POLICIES),
        supported=[dict(modules=m, what=w, record=r) for m, w, r in SUPPORTED],
        research=[dict(modules=m, what=w, record=r) for m, w, r in RESEARCH],
        not_supported=list(NOT_SUPPORTED),
        environment=env,
    )
