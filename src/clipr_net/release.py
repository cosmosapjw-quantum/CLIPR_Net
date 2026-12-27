"""Scope of release 1.3.0rc2 (following 1.3.0rc1; held before tag), research features, and non-claims.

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

__all__ = ["MODULE_STATUS", "NOT_SUPPORTED", "RESEARCH", "SUPPORTED", "describe"]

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
    ("capsule", "Research-only lazy-imported content x role Conceptual Field with dynamic routing, Gram/adjoint "
                "unbinding, and zero-leakage masked decoding (A02, A04, A05). Beats equal-parameter/MAC mean controls "
                "under role rotations and swaps (A02 Regime A 0.9359/0.6144 R^2, A05 rf_reduced 0.909/0.99 R^2), "
                "but loses to mean_hr on mean-sufficient tasks (A02 Regime C 0.6219 vs 0.9266), to cnn_matched on "
                "order-dependent sequences (A05 0.516 vs 0.806), and to direct on stat_sufficient tasks (A05 0.932 "
                "vs 0.977 at 9x CPU retrain time). T=3 routing, residual feedback, and Gram vs adjoint show no gain "
                "on clean orthonormal roles; CUDA gram unbinding is not AMP-supported. Not imported by default.",
                "A02, A04, A05, A06"),
    ("alin", "Research-only lazy-imported ALIN decoupling latent relation GNN G_latent(x) from computation DAG "
             "G_comp (fixed chain/ResNet, RandWire WS/DAG) with forward-hook sparse execution audit "
             "(dense_mask_bypass=False; A03, A04, A05). Fixed graphs suffice on local/static tasks; on "
             "cond_2hop_dynamic, dense uniform (0.9609) beats hard top-2 (0.8151), and randwire_ws shows no gain "
             "over fixed_chain. In A05, full rf_full (ALIN+SFL+CRS+LC+binding+HR) is Pareto-dominated by rf_reduced "
             "(binding+HR). Not AMP-supported (CPU/CUDA bfloat16/float16 raise RuntimeError). Not imported by default.",
             "A03, A04, A05, A06"),
    ("game_contract", "Research-only lazy-imported observation contracts separating SingleReadoutContract "
                      "(bandit/stream, single delayed bit, logged propensity, no unread outcomes) and "
                      "SelfPlayContract (policy/value trajectory, terminal/delayed outcome, legal mask), "
                      "7-identifier GameMemoKey partitioning, fail-closed PartitionedGameCache, and "
                      "SiblingBranchGuard. Used by G02 self-play/arena; unused by default direct/mlp. "
                      "Not imported by default.",
     "G01, G02"),
    ("quartz_gpu", "Research-only CLIPR PyTorch GPU pattern-network QZ173 worker (bin_io_fast_unix) with "
                   "lazy torch import, deterministic canonical weights (CLPRW01), live forward-hook RPC "
                   "telemetry, optional unchecked fast-forward, and fail-closed weight swap/deadline guards. "
                   "Never loads QUARTZ Gen2 checkpoints (G05 keeps external Gen2 separate as is_clipr_model=false). "
                   "Unused by default direct/mlp.",
     "G03, G05"),
    ("quartz_cpu", "Research-only lightweight CPU feedback controller trained strictly on past released "
                   "QUARTZ search/audit telemetry with lazy torch import, observe_only/active authority "
                   "separation (default observe_only), delayed-receipt censoring, G01 memo partitioning, "
                   "and fail-safe overrun/path-contamination restriction. Active mode and cpu_plus_gpu stay "
                   "OFF by default (G04 gate; G05 is confounded by timing and target errors). Unused by default direct/mlp.",
     "G04, G05"),
)

# Per-module stability and honest evidence level for every module under clipr_net.
# Format: (module, stability, evidence_level, record, note)
MODULE_STATUS = (
    ("contract", "stable", "IMPLEMENTATION_VERIFIED", "P1, R02", "Isolated tick stream and counterfactual leak check"),
    ("ledger", "stable", "IMPLEMENTATION_VERIFIED", "P2, R02", "Exactly-once delayed feedback ledger with recovery"),
    ("board", "stable", "IMPLEMENTATION_VERIFIED", "P3, R03, A04, A06",
     "Direct path + skippable relational branch; legacy held_out is affine LOO mean (A04, demoted_static)"),
    ("model", "stable", "IMPLEMENTATION_VERIFIED", "P3, R02, A06",
     "v1.0 CliprBoard reference model; exact state_dict/output parity with RelationalBoard"),
    ("gate", "stable", "IMPLEMENTATION_VERIFIED", "P4, R04", "Exact Fraction decision-value arithmetic and MismatchMonitor"),
    ("cache", "stable", "IMPLEMENTATION_VERIFIED", "P4, R03, R04", "ExactMemo and opt-in TransferReuse"),
    ("cost", "stable", "IMPLEMENTATION_VERIFIED", "P5, R03, J05", "Phase Meter and CUDA EventMeter"),
    ("sixbit", "stable", "IMPLEMENTATION_VERIFIED", "P1, P6", "Six-bit stream environment on the contract interface"),
    ("stream", "stable", "IMPLEMENTATION_VERIFIED", "P6, R02", "Stream runner; default policy direct/mlp"),
    ("policies", "stable", "IMPLEMENTATION_VERIFIED", "P6, R02", "Release default direct/mlp; other policies gated by research=True"),
    ("games", "stable", "IMPLEMENTATION_VERIFIED", "P7, R02", "MNK and Ring game interfaces"),
    ("search", "stable", "IMPLEMENTATION_VERIFIED", "P7, R03, R05", "Deterministic PUCT with memoized NetEvaluator"),
    ("quartz", "stable", "IMPLEMENTATION_VERIFIED", "P8, R03, G06",
     "POSIX client for QUARTZ server API 1.x (tictactoe lane); G06 verified missing/invalid binary fallback"),
    ("cli", "stable", "IMPLEMENTATION_VERIFIED", "P9, R05", "Command-line entry point"),
    ("selfcheck", "stable", "IMPLEMENTATION_VERIFIED", "P9, G06",
     "Installed-package self-check suite (verified 6/6 wheel progression and v1.0.0 rollback in G06)"),
    ("release", "stable", "IMPLEMENTATION_VERIFIED", "P9, R05, J08, A06, G07",
     "Support table, evidence tags, and environment probe (1.3.0rc2 held before tag; RC2 D1 26-claim recount complete with live CUDA B1/A1/Q1)"),
    ("decision", "stable", "PROVED_WITHIN_ASSUMPTIONS", "P0, A01",
     "Original estimator cross-checked against exact Fraction insufficiency/sufficiency witnesses (A01)"),
    ("capsule", "research_only", "NUMERICALLY_CHECKED", "A02, A04, A05, A06",
     "Lazy-imported content x role Conceptual Field; strong under role swaps/rotations, loses on mean-sufficient/order tasks"),
    ("alin", "research_only", "NUMERICALLY_CHECKED", "A03, A04, A05, A06",
     "Lazy-imported decoupled G_latent/G_comp with sparse hooks; dense uniform beats hard top-2 on 2-hop dynamic task"),
    ("game_contract", "research_only", "IMPLEMENTATION_VERIFIED", "G01, G02",
     "Lazy-imported SingleReadoutContract/SelfPlayContract registry, 7-identifier GameMemoKey, and fail-closed PartitionedGameCache"),
    ("quartz_gpu", "research_only", "NUMERICALLY_CHECKED", "G03, G05",
     "Lazy-torch CLIPR GPU QZ173 worker for QUARTZ tictactoe; parity/hook/fault and 2x2 factorial checked, no Gen2 or strength claim"),
    ("quartz_cpu", "research_only", "NUMERICALLY_CHECKED", "G04, G05",
     "Lazy-torch CPU feedback controller on released QUARTZ telemetry; observe_only by default, active/cpu_plus_gpu OFF"),
    ("joint", "research_only", "NEGATIVE_RESULT", "J01, J02, J03, J07",
     "DTOs/commitments/MEI verified; locked J07 lost to direct_reinvest_steps and cheap_proxy"),
    ("reentry", "research_only", "NUMERICALLY_CHECKED", "J04, G06",
     "Opt-in GuardReentry and lease/WAL extensions (G06 SIGTERM resume verified); unused by default direct/mlp"),
    ("reuse", "research_only", "NUMERICALLY_CHECKED", "P0", "0.x single-fit reuse study module"),
    ("locked", "research_only", "NUMERICALLY_CHECKED", "P0", "0.x locked policy evaluation study module"),
    ("experiment", "research_only", "NUMERICALLY_CHECKED", "P0", "0.x split-sample study helper"),
    ("world", "research_only", "NUMERICALLY_CHECKED", "P0", "0.x synthetic environment helper"),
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
    "AMP autocast for research-only ALINModel (CPU/CUDA float16 and bfloat16 raise RuntimeError) "
    "and CapsuleConceptualField with unbinding='gram' on CUDA (linalg.solve dtype mismatch RuntimeError); "
    "use FP32 or FP64",
    "Any universal lower bound over all GNNs/MLPs from A01 (witnesses apply strictly to the declared summary statistics)",
    "Any equal-wall-time AlphaZero claim (G02: including training cost, 13.76 s CPU and 36.75 s CUDA, GeneralAZNet "
    "loses or ties equal-wall baselines and shows held-out MNK value miscalibration; 3x3 minimax is diagnostic_only)",
    "Active CPU controller or cpu_plus_gpu enabled by default (OFF by default: G04 path-contamination gate locks "
    "quartz_cpu to observe_only; historical G05 used mixed budgets and invalid controller targets. Its descriptive CIs include zero and keep unverified paths off; G06 cost "
    "break-even confirms no default promotion over direct/mlp)",
    "RC2 D1 confirmatory and supplemental results: all three CUDA/GPU slices (B1 exclusive CUDA calibration, "
    "A1 CUDA transfer slice N=4, Q1 full 2x2 CPUxGPU factorial plus external Gen2 reference) executed on idle GPU "
    "with 0 deferred GPU slices and 26 clean-room claims; A1 equal-wall loses to uniform_puct on both CPU (-14.31 pp) "
    "and CUDA (-21.56 pp), Q1 7-arm (median ratio 29.248) and 3-arm GPU-conditioned (median ratio 1.078) timing gates "
    "fail as time_unmatched_invalid_for_superiority with null 2x2 interactions, R5/J2 zero-exposure strata (22 and 16) "
    "are unestimated, E3 finds no crossover beating convex direct_fourth_moment up to d=14, and all negative results "
    "keep policies.DEFAULT='direct', DEFAULT_STYLE='mlp', quartz_cpu='observe_only', active=False, and cpu_plus_gpu=False",
    "Pooling live QUARTZ mcts_demo runs across differing binary digests: three-way binary drift exists among the "
    "historical pilot digest (09b2386a...), the L1/lock.json digest (d7cb9a79...), and the live rc-v13 Q1 digest "
    "(5c1da2fc...); pooling across binary digests is not permitted",
    "Any Gen2-as-CLIPR-GPU claim (G03/G05: external QUARTZ checkpoint fit174_gen2_s1941_mean.pt has is_clipr_model=false "
    "and is never loaded by clipr_net.quartz_gpu, which uses its own canonical CLPRW01 weights)",
    "Explicitly invalid QUARTZ_BIN passes silently: clipr check fails closed on 'quartz client' with "
    "QuartzUnavailable: no_binary (G06); unset QUARTZ_BIN skips cleanly and clipr stream stays direct/mlp on CPU",
    "Any claim of playing strength, general advantage of selective recovery, or promoting capsule/alin/rf_full/"
    "game_contract/quartz_gpu/quartz_cpu over direct/mlp",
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
        module_status=[
            dict(module=m, stability=s, evidence_level=e, record=r, note=n)
            for m, s, e, r, n in MODULE_STATUS
        ],
        not_supported=list(NOT_SUPPORTED),
        environment=env,
    )
