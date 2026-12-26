"""A06. Verified representation API checks (CPU + CUDA-gated).

Covers:
* Checkpoint save/load (``state_dict`` round-trip via ``weights_only=True``).
* Batch sizes (1, 7, 32) across ``CliprBoard``, ``RelationalBoard``,
  ``CapsuleConceptualField``, and ``ALINModel`` (with masks and backward checks).
* FP32 / FP64 / AMP precision contracts (clean errors or verified finite outputs).
* CPU <-> CUDA device transitions and cross-device error checks (CUDA-gated).
* Backwards-compatible loading of v1.0 / v1.1 ``CliprBoard``,
  ``RelationalBoard``, and ``joint`` contracts plus lazy-import hygiene.
"""

from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager

import pytest
import torch

from clipr_net import joint, policies, reentry
from clipr_net.alin import (
    ALINConfig,
    ALINModel,
    InterventionSpec,
    verify_no_dense_mask_bypass,
)
from clipr_net.board import LEGACY, BoardConfig, RelationalBoard
from clipr_net.capsule import CapsuleConfig, CapsuleConceptualField
from clipr_net.contract import ContractError
from clipr_net.model import CliprBoard

BATCH_SIZES = (1, 7, 32)


@contextmanager
def _deterministic_cuda():
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_cudnn_det = torch.backends.cudnn.deterministic
    prev_cudnn_bench = torch.backends.cudnn.benchmark
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_det)
        torch.backends.cudnn.deterministic = prev_cudnn_det
        torch.backends.cudnn.benchmark = prev_cudnn_bench


def _make_capsule(seed: int = 17, *, n_queries: int | None = 2, unbinding: str = "gram"):
    cfg = CapsuleConfig(
        content_dim=4,
        role_dim=3,
        rank=3,
        capsules=2,
        routing_iters=2,
        outputs=2,
        n_queries=n_queries,
        unbinding=unbinding,
        seed=seed,
    )
    return CapsuleConceptualField(cfg)


def _make_capsule_inputs(batch: int, *, dtype=torch.float32, device="cpu", seed: int = 101,
                         with_queries: bool = True, with_mask: bool = True):
    gen = torch.Generator().manual_seed(seed + batch)
    raw = torch.randn(batch, 5, 4, generator=gen, dtype=dtype).to(device)
    roles = torch.randn(batch, 5, 3, generator=gen, dtype=dtype).to(device)
    mask = None
    if with_mask:
        mask = torch.zeros((batch, 5), dtype=torch.bool, device=device)
        mask[:, 0] = True
    q = torch.randn(batch, 2, 3, generator=gen, dtype=dtype).to(device) if with_queries else None
    return raw, roles, mask, q


def _make_alin(seed: int = 17, *, latent_mode: str = "dynamic_topk", comp_wiring: str = "randwire_ws"):
    cfg = ALINConfig(
        in_channels=2,
        height=3,
        width=3,
        outputs=4,
        hidden=8,
        msg_hidden=8,
        comp_wiring=comp_wiring,
        comp_nodes=4,
        latent_mode=latent_mode,
        top_k=2,
        latent_iters=2,
        seed=seed,
        comp_seed=seed + 10,
    )
    return ALINModel(cfg)


def _make_board_input(batch: int, *, dtype=torch.float32, device="cpu", seed: int = 202):
    gen = torch.Generator().manual_seed(seed + batch)
    return torch.randn(batch, 2, 3, 3, generator=gen, dtype=dtype).to(device)


def _assert_state_dict_equal(sd_a: dict, sd_b: dict):
    assert sd_a.keys() == sd_b.keys()
    for key in sd_a:
        assert torch.equal(sd_a[key], sd_b[key]), key


# ------------------------------------------------------- checkpoint round-trip

@pytest.mark.parametrize("style", ["mlp", "cnn", "full"])
def test_checkpoint_roundtrip_board_and_clipr(tmp_path, style):
    x = _make_board_input(5)
    cb_src = CliprBoard(2, 3, 3, 4, style, seed=17).eval()
    rb_src = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, style, seed=17).with_(bound=0.5)).eval()

    cb_path = tmp_path / f"clipr_{style}.pt"
    rb_path = tmp_path / f"rel_{style}.pt"
    torch.save(cb_src.state_dict(), cb_path)
    torch.save(rb_src.state_dict(), rb_path)

    # Topology (self.parents) is determined by seed and not stored in state_dict,
    # so destinations instantiate the matching seed and perturb weights first.
    cb_dst = CliprBoard(2, 3, 3, 4, style, seed=17).eval()
    rb_dst = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, style, seed=17).with_(bound=0.5)).eval()
    with torch.no_grad():
        for p in cb_dst.parameters():
            p.zero_()
        for p in rb_dst.parameters():
            p.zero_()
    cb_dst.load_state_dict(torch.load(cb_path, map_location="cpu", weights_only=True), strict=True)
    rb_dst.load_state_dict(torch.load(rb_path, map_location="cpu", weights_only=True), strict=True)

    _assert_state_dict_equal(cb_src.state_dict(), cb_dst.state_dict())
    _assert_state_dict_equal(rb_src.state_dict(), rb_dst.state_dict())
    assert torch.equal(cb_src(x), cb_dst(x))
    assert torch.equal(rb_src(x, select="strict"), rb_dst(x, select="strict"))


@pytest.mark.parametrize("n_queries,unbinding", [(None, "gram"), (2, "gram"), (2, "adjoint")])
def test_checkpoint_roundtrip_capsule(tmp_path, n_queries, unbinding):
    raw, roles, mask, q = _make_capsule_inputs(5, with_queries=(n_queries is not None))
    src = _make_capsule(seed=17, n_queries=n_queries, unbinding=unbinding).eval()
    path = tmp_path / f"cap_{n_queries}_{unbinding}.pt"
    torch.save(src.state_dict(), path)

    dst = _make_capsule(seed=999, n_queries=n_queries, unbinding=unbinding).eval()
    dst.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)

    _assert_state_dict_equal(src.state_dict(), dst.state_dict())
    assert torch.equal(src(raw, roles, mask, q), dst(raw, roles, mask, q))


@pytest.mark.parametrize("latent_mode", ["dynamic_topk", "fixed_all", "self_attention", "none"])
def test_checkpoint_roundtrip_alin(tmp_path, latent_mode):
    x = _make_board_input(5)
    src = _make_alin(seed=17, latent_mode=latent_mode).eval()
    path = tmp_path / f"alin_{latent_mode}.pt"
    torch.save(src.state_dict(), path)

    dst = _make_alin(seed=999, latent_mode=latent_mode).eval()
    dst.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)

    _assert_state_dict_equal(src.state_dict(), dst.state_dict())
    assert torch.equal(src(x), dst(x))


# ------------------------------------------------------- batch sizes 1, 7, 32

@pytest.mark.parametrize("batch", BATCH_SIZES)
@pytest.mark.parametrize("style", ["mlp", "cnn", "full"])
def test_batch_sizes_boards(batch, style):
    x = _make_board_input(batch)
    cb = CliprBoard(2, 3, 3, 4, style, seed=17)
    rb = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, style, seed=17).with_(bound=0.5))

    y_cb = cb(x)
    assert y_cb.shape == (batch, 4) and torch.isfinite(y_cb).all()
    y_cb.sum().backward()

    y_rb, aux = rb(x, select="certified", details=True)
    assert y_rb.shape == (batch, 4) and torch.isfinite(y_rb).all()
    assert aux["base"].shape == (batch, 4)
    y_rb.sum().backward()

    y_strict = rb(x, select="strict")
    assert y_strict.shape == (batch, 4) and torch.isfinite(y_strict).all()


@pytest.mark.parametrize("batch", BATCH_SIZES)
def test_batch_sizes_capsule(batch):
    raw, roles, mask, q = _make_capsule_inputs(batch, with_queries=True, with_mask=True)
    raw.requires_grad_(True)
    cap = _make_capsule(seed=17, n_queries=2, unbinding="gram")
    logits, aux = cap(raw, roles, mask, q, details=True)
    assert logits.shape == (batch, 2) and aux["decoded"].shape == (batch, 5, 4)
    assert torch.isfinite(logits).all() and torch.isfinite(aux["decoded"]).all()
    (logits.sum() + aux["decoded"].sum()).backward()
    assert raw.grad is not None and torch.isfinite(raw.grad).all()
    assert float(raw.grad[mask].abs().max().item()) == 0.0


@pytest.mark.parametrize("batch", BATCH_SIZES)
@pytest.mark.parametrize("latent_mode", ["dynamic_topk", "fixed_all", "self_attention", "none"])
def test_batch_sizes_alin_with_row_mask(batch, latent_mode):
    x = _make_board_input(batch)
    alin = _make_alin(seed=17, latent_mode=latent_mode)
    row_mask = torch.arange(batch) % 2 == 0
    logits, stats = alin(x, intervention=InterventionSpec(row_mask=row_mask), return_stats=True)
    assert logits.shape == (batch, 4) and torch.isfinite(logits).all()
    verify_no_dense_mask_bypass(stats)
    logits.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in alin.parameters())


# ------------------------------------------------------- FP32 / FP64 / AMP

def test_fp32_and_fp64_precision_and_mismatch_errors():
    x32 = _make_board_input(4, dtype=torch.float32)
    x64 = x32.double()

    for style in ("mlp", "cnn", "full"):
        cb64 = CliprBoard(2, 3, 3, 4, style, seed=17).double()
        rb64 = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, style, seed=17)).double()
        rb64.load_state_dict(cb64.state_dict(), strict=True)
        y_cb, y_rb = cb64(x64), rb64(x64)
        assert y_cb.dtype == y_rb.dtype == torch.float64
        assert float((y_cb - y_rb).abs().max().item()) == 0.0
        y_rb.sum().backward()

    rb32 = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17))
    with pytest.raises(ContractError):
        rb32(x64)

    cb32 = CliprBoard(2, 3, 3, 4, "full", seed=17)
    with pytest.raises(RuntimeError):
        cb32(x64)

    raw32, roles32, mask, q32 = _make_capsule_inputs(4, dtype=torch.float32)
    cap32 = _make_capsule(seed=17)
    assert cap32(raw32, roles32, mask, q32).dtype == torch.float32
    with pytest.raises(RuntimeError):
        cap32(raw32.double(), roles32.double(), mask, q32.double())

    cap64 = _make_capsule(seed=17).double()
    yc64 = cap64(raw32.double(), roles32.double(), mask, q32.double())
    assert yc64.dtype == torch.float64 and torch.isfinite(yc64).all()
    yc64.sum().backward()

    alin32 = _make_alin(seed=17)
    assert alin32(x32).dtype == torch.float32
    with pytest.raises(RuntimeError):
        alin32(x64)

    alin64 = _make_alin(seed=17).double()
    ya64 = alin64(x64)
    assert ya64.dtype == torch.float64 and torch.isfinite(ya64).all()
    ya64.sum().backward()


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_amp_cpu_contract(amp_dtype):
    x = _make_board_input(4)
    cb = CliprBoard(2, 3, 3, 4, "full", seed=17)
    rb = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17).with_(bound=0.5))
    raw, roles, mask, q = _make_capsule_inputs(4)
    cap_gram = _make_capsule(seed=17, unbinding="gram")
    cap_adj = _make_capsule(seed=17, unbinding="adjoint")
    alin = _make_alin(seed=17, latent_mode="dynamic_topk")

    with torch.amp.autocast("cpu", dtype=amp_dtype):
        y_cb = cb(x)
        y_rb = rb(x, select="certified")
        y_cap_g = cap_gram(raw, roles, mask, q)
        y_cap_a = cap_adj(raw, roles, mask, q)
    assert y_cb.dtype == amp_dtype and torch.isfinite(y_cb).all()
    assert y_rb.dtype == amp_dtype and torch.isfinite(y_rb).all()
    assert y_cap_g.dtype == amp_dtype and torch.isfinite(y_cap_g).all()
    assert y_cap_a.dtype == amp_dtype and torch.isfinite(y_cap_a).all()

    # Documented contract: ALINModel is not AMP-supported on CPU (bfloat16 index_add_
    # dtype mismatch; float16 -1e9 mask overflow).
    with pytest.raises(RuntimeError):
        with torch.amp.autocast("cpu", dtype=amp_dtype):
            alin(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
def test_amp_cuda_contract(amp_dtype):
    x = _make_board_input(4, device="cuda")
    cb = CliprBoard(2, 3, 3, 4, "full", seed=17).cuda()
    rb = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17).with_(bound=0.5)).cuda()
    raw, roles, mask, q = _make_capsule_inputs(4, device="cuda")
    cap_gram = _make_capsule(seed=17, unbinding="gram").cuda()
    cap_adj = _make_capsule(seed=17, unbinding="adjoint").cuda()
    alin = _make_alin(seed=17, latent_mode="dynamic_topk").cuda()

    with torch.amp.autocast("cuda", dtype=amp_dtype):
        y_cb = cb(x)
        y_rb = rb(x, select="certified")
        y_cap_a = cap_adj(raw, roles, mask, q)
    assert y_cb.dtype == amp_dtype and torch.isfinite(y_cb).all()
    assert y_rb.dtype == amp_dtype and torch.isfinite(y_rb).all()
    assert y_cap_a.dtype == amp_dtype and torch.isfinite(y_cap_a).all()

    # Documented contract: CapsuleConceptualField(unbinding="gram") raises RuntimeError
    # in linalg.solve under CUDA autocast, and ALINModel is not AMP-supported on CUDA.
    with pytest.raises(RuntimeError):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            cap_gram(raw, roles, mask, q)
    with pytest.raises(RuntimeError):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            alin(x)


# ------------------------------------------------------- CPU <-> CUDA transitions

@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cpu_cuda_device_transitions_and_mismatch(tmp_path):
    x_cpu = _make_board_input(7, device="cpu")
    x_cuda = x_cpu.cuda()
    raw_cpu, roles_cpu, mask_cpu, q_cpu = _make_capsule_inputs(7, device="cpu")
    raw_cuda, roles_cuda, mask_cuda, q_cuda = raw_cpu.cuda(), roles_cpu.cuda(), mask_cpu.cuda(), q_cpu.cuda()

    with _deterministic_cuda():
        # RelationalBoard checkpoint CPU -> CUDA -> CPU + cross-device ContractError
        rb_cpu = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17)).eval()
        y_cpu = rb_cpu(x_cpu)
        with pytest.raises(ContractError):
            rb_cpu(x_cuda)

        path = tmp_path / "rb_cpu.pt"
        torch.save(rb_cpu.state_dict(), path)
        rb_cuda = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17)).cuda().eval()
        with torch.no_grad():
            for p in rb_cuda.parameters():
                p.zero_()
        rb_cuda.load_state_dict(torch.load(path, map_location="cuda", weights_only=True), strict=True)
        with pytest.raises(ContractError):
            rb_cuda(x_cpu)
        y_cuda = rb_cuda(x_cuda)
        assert y_cuda.device.type == "cuda"
        assert torch.allclose(y_cpu, y_cuda.cpu(), atol=1e-5, rtol=1e-5)

        cuda_path = tmp_path / "rb_cuda.pt"
        torch.save(rb_cuda.state_dict(), cuda_path)
        rb_back = RelationalBoard(BoardConfig.legacy(2, 3, 3, 4, "full", seed=17)).eval()
        with torch.no_grad():
            for p in rb_back.parameters():
                p.zero_()
        rb_back.load_state_dict(torch.load(cuda_path, map_location="cpu", weights_only=True), strict=True)
        assert torch.equal(y_cpu, rb_back(x_cpu))

        # CliprBoard, CapsuleConceptualField, and ALINModel .to("cuda") -> .to("cpu")
        for mod, args_cpu, args_cuda in (
            (CliprBoard(2, 3, 3, 4, "full", seed=17).eval(), (x_cpu,), (x_cuda,)),
            (_make_capsule(seed=17).eval(), (raw_cpu, roles_cpu, mask_cpu, q_cpu),
             (raw_cuda, roles_cuda, mask_cuda, q_cuda)),
            (_make_alin(seed=17).eval(), (x_cpu,), (x_cuda,)),
        ):
            out_ref = mod(*args_cpu)
            mod.to("cuda")
            out_gpu = mod(*args_cuda)
            assert out_gpu.device.type == "cuda"
            assert torch.allclose(out_ref, out_gpu.cpu(), atol=1e-5, rtol=1e-5)
            mod.to("cpu")
            out_back = mod(*args_cpu)
            assert out_back.device.type == "cpu"
            assert torch.equal(out_ref, out_back)


# ------------------------------------------------------- v1.0 / v1.1 compat

@pytest.mark.parametrize("style", sorted(LEGACY))
def test_v10_clipr_and_relational_board_backwards_compat(style):
    x = _make_board_input(6)
    # Construct using strictly the v1.0.0 BoardConfig keyword schema.
    v10_kwargs = dict(in_channels=2, height=3, width=3, outputs=4, hidden=12, seed=17, **LEGACY[style])
    cfg_v10 = BoardConfig(**v10_kwargs)
    assert cfg_v10 == BoardConfig.legacy(2, 3, 3, 4, style, hidden=12, seed=17)

    cb = CliprBoard(2, 3, 3, 4, style, width_hidden=12, seed=17).eval()
    rb = RelationalBoard(cfg_v10).eval()
    assert cb.state_dict().keys() == rb.state_dict().keys()

    rb.load_state_dict(cb.state_dict(), strict=True)
    assert torch.equal(cb(x), rb(x))

    cb_copy = CliprBoard(2, 3, 3, 4, style, width_hidden=12, seed=17).eval()
    with torch.no_grad():
        for p in cb_copy.parameters():
            p.zero_()
    cb_copy.load_state_dict(rb.state_dict(), strict=True)
    assert torch.equal(rb(x), cb_copy(x))


def test_v11_joint_reentry_defaults_and_lazy_import_hygiene():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    assert joint.FIXED_PI == 0.5
    assert joint.PUBLIC_DESIGN_FIELDS == frozenset(
        {"C0", "H", "M", "d", "delta_fa", "delta_miss", "lam_tau", "r_bar"}
    )
    assert joint.RESOURCE_LIMITS["max_d_order3"] == 64
    assert joint.RESOURCE_LIMITS["max_d_order2"] == 128

    probe = joint.TwoArmProbeDTO(tick=0, context_bits=(1, 0, 1, 0), chosen_arm=1, propensity=0.5)
    rel = joint.TwoArmReleaseDTO(tick=0, reward_bit=1)
    guard = joint.TwoArmStreamGuard("compat", generation=0)
    commit = guard.issue(probe)
    assert isinstance(commit, joint.PropensityCommitment)
    guard.release(rel)

    ledger = joint.DelayedFeedbackLedger("compat-ledger", generation=0)
    assert hasattr(ledger, "issue") and hasattr(ledger, "complete_prefix")
    twin = joint.NoFeedbackTwinEnv("compat-twin", generation=0)
    assert hasattr(twin, "issue") and hasattr(twin, "advance_and_censor")
    assert hasattr(reentry, "GuardReentry") and hasattr(reentry, "LeaseStateMachine")

    code = (
        "import sys, clipr_net\n"
        "bad = [m for m in ('torch', 'clipr_net.capsule', 'clipr_net.alin', 'clipr_net.joint') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('clean')"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "clean", done.stderr
