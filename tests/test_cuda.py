"""CUDA-gated regression suite for R03-exec, R03-cost, R03-quartz, R04, and R05."""

from __future__ import annotations

import importlib.util
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch

from clipr_net import cost, release
from clipr_net.board import BoardConfig, RelationalBoard, sfl_loss
from clipr_net.cache import CacheCorrupt, ExactMemo, TransferReuse, state_key
from clipr_net.contract import ContractError
from clipr_net.cost import EventMeter, Meter
from clipr_net.games import MNK
from clipr_net.gate import MismatchMonitor
from clipr_net.model import CliprBoard
from clipr_net.quartz import QuartzServer
from clipr_net.search import NetEvaluator

REPO = Path(__file__).resolve().parents[1]
STUDY = REPO / "studies" / "production"
REAL_QUARTZ = os.environ.get("QUARTZ_BIN")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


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


def _load_study(name: str):
    path = STUDY / f"{name}.py"
    if not path.is_file():
        pytest.skip("needs the source checkout")
    spec = importlib.util.spec_from_file_location(f"_cuda_study_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_r03_exec_exact_memo_cross_device_verify_corrupts_and_clears():
    cpu_t = torch.tensor([1.0, 2.0])
    cuda_t = cpu_t.cuda()

    for first, second in ((cpu_t, cuda_t), (cuda_t, cpu_t)):
        memo = ExactMemo(verify=1.0)
        out = memo.evaluate("v1", [b"k"], lambda rows: [first])
        assert out[0].device == first.device
        with pytest.raises(CacheCorrupt):
            memo.evaluate("v1", [b"k"], lambda rows: [second])
        assert len(memo) == 0
        recomputed = memo.evaluate("v1", [b"k"], lambda rows: [second])
        assert recomputed[0].device == second.device and len(memo) == 1

    nested = ExactMemo(verify=1.0)
    nested.evaluate("v1", [b"k"], lambda rows: [{"x": [cpu_t]}])
    with pytest.raises(CacheCorrupt):
        nested.evaluate("v1", [b"k"], lambda rows: [{"x": [cuda_t]}])
    assert len(nested) == 0

    bound = ExactMemo(device="cpu")
    with pytest.raises(ContractError):
        bound.evaluate("v1", [b"k"], lambda rows: [cuda_t])
    assert len(bound) == 0


def test_r03_exec_memo_separates_cpu_vs_cuda_slots():
    memo = ExactMemo()
    cpu_val = torch.tensor([0.5], device="cpu")
    cuda_val = torch.tensor([0.75], device="cuda:0")
    out_cpu = memo.evaluate("v1", [b"s"], lambda rows: [cpu_val], device="cpu")
    out_cuda = memo.evaluate("v1", [b"s"], lambda rows: [cuda_val], device="cuda:0")
    assert out_cpu[0].device.type == "cpu" and out_cuda[0].device.type == "cuda"
    assert memo.stats["computed"] == 2 and memo.stats["hits"] == 0
    hit_cpu = memo.evaluate("v1", [b"s"], lambda rows: pytest.fail("unexpected cpu miss"), device="cpu")
    hit_cuda = memo.evaluate("v1", [b"s"], lambda rows: pytest.fail("unexpected cuda miss"), device="cuda:0")
    assert torch.equal(hit_cpu[0], cpu_val) and torch.equal(hit_cuda[0], cuda_val)
    assert memo.stats["hits"] == 2


@pytest.mark.parametrize("style", ["mlp", "cnn", "plain", "full", "chain", "flat", "unbound", "nohr"])
def test_r03_exec_board_vs_cliprboard_gradients_deterministic_cuda(style):
    with _deterministic_cuda():
        cfg = BoardConfig.legacy(1, 2, 3, 4, style, seed=17)
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        board = RelationalBoard(cfg).cuda()
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        ref = CliprBoard(1, 2, 3, 4, style).cuda()
        ref.load_state_dict(board.state_dict())

        gen = torch.Generator(device="cuda").manual_seed(101)
        x = torch.randn(5, 1, 2, 3, device="cuda", generator=gen)
        out_b = board(x)
        out_r = ref(x)
        assert torch.equal(out_b, out_r), f"output diff on {style}"
        out_b.square().sum().backward()
        out_r.square().sum().backward()
        for (name, pb), (_, pr) in zip(board.named_parameters(), ref.named_parameters()):
            assert (pb.grad is None) == (pr.grad is None), name
            if pb.grad is not None:
                assert torch.equal(pb.grad, pr.grad), f"grad diff on {style}.{name}"


def test_r03_exec_mixed_device_dtype_raises_contract_error():
    cfg = BoardConfig(1, 2, 3, 4, hidden=8, seed=17)
    m_cpu = RelationalBoard(cfg)
    m_cuda = RelationalBoard(cfg).cuda()
    with pytest.raises(ContractError):
        m_cpu(torch.zeros((2, 1, 2, 3), device="cuda"))
    with pytest.raises(ContractError):
        m_cuda(torch.zeros((2, 1, 2, 3), device="cpu"))
    with pytest.raises(ContractError):
        m_cuda(torch.zeros((2, 1, 2, 3), device="cuda", dtype=torch.float64))
    with pytest.raises(ContractError):
        state_key(torch.zeros(2, dtype=torch.bfloat16))
    with pytest.raises(ContractError):
        state_key(torch.zeros(2, device="meta"))

    game = MNK()
    cuda_net = torch.nn.Linear(27, game.actions + 1).cuda()
    ev = NetEvaluator(game, cuda_net, "v1")
    assert ev.device.type == "cuda"


def test_r03_cost_event_meter_cuda_nesting_and_stream_scope():
    stream = torch.cuda.Stream()
    bg = torch.cuda.Stream()
    a = torch.randn((512, 512), device="cuda")
    b = torch.randn((512, 512), device="cuda")
    bg_a = torch.randn((1024, 1024), device="cuda")
    bg_b = torch.randn((1024, 1024), device="cuda")
    torch.cuda.synchronize()

    em = EventMeter("cuda:0")
    with torch.cuda.stream(bg):
        _ = bg_a @ bg_b
    with em.phase("outer", rows=2, stream=stream):
        with torch.cuda.stream(stream):
            with em.phase("inner", rows=2, stream=stream):
                _ = a @ b
    stream.synchronize()
    bg.synchronize()

    summary = em.summary()
    totals = em.equal_compute_totals()
    assert summary["inner"]["excl_gpu_event_ms"] > 0.0
    assert summary["inner"]["cpu_submit_ms"] >= 0.0
    assert summary["inner"]["cpu_sync_ms"] >= 0.0
    assert totals["total_excl_wall_ms"] <= summary["outer"]["wall_ms"] + 1e-6

    scratch = torch.empty((128 * 1024 * 1024,), dtype=torch.uint8, device="cuda")
    del scratch
    torch.cuda.empty_cache()
    with em.phase("tiny", rows=1, stream=stream, reset_peak=True):
        tiny = torch.empty((1024,), dtype=torch.uint8, device="cuda")
        del tiny
    assert em.summary()["tiny"]["max_peak_delta_bytes"] < 64 * 1024 * 1024


def test_r03_cost_search_check_fit_cuda_deterministic():
    sc = _load_study("search_check")
    states, x, pi, value, _ = sc.targets()
    legal = np.stack([sc.GAME.legal(s) for s in states])
    train = np.arange(0, len(x), 2)
    device = torch.device("cuda:0")
    for cfg in (
        BoardConfig(x.shape[1], x.shape[2], x.shape[3], sc.GAME.actions + 1, relational=False, seed=17),
        BoardConfig(x.shape[1], x.shape[2], x.shape[3], sc.GAME.actions + 1, bound=0.1, seed=17),
    ):
        with _deterministic_cuda():
            net1, loss1 = sc.fit(x, pi, value, legal, train, cfg, steps=6, seed=7, device=device)
            net2, loss2 = sc.fit(x, pi, value, legal, train, cfg, steps=6, seed=7, device=device)
            assert loss1 == loss2
            for (k1, p1), (k2, p2) in zip(net1.named_parameters(), net2.named_parameters()):
                assert k1 == k2 and torch.equal(p1, p2)
            xt = torch.from_numpy(x[:16]).to(device)
            assert torch.equal(net1(xt).argmax(1), net2(xt).argmax(1))


@pytest.mark.skipif(not REAL_QUARTZ, reason="set QUARTZ_BIN to a QUARTZ server binary")
def test_r03_quartz_real_binary_p15_reserve_window():
    with QuartzServer(REAL_QUARTZ) as q:
        # Warm server on both lanes before checking the reserve window.
        for lane, board in (("tictactoe", [0] * 9), ("gomoku15_omok", [0] * 225)):
            warm = q.move(lane, way="cpu", board=board, player=1, iters=16, seed=7)
            assert warm["clipr_way"] == "cpu" and q.alive
            for reserve in (1250, 0):
                out = q.move(
                    lane,
                    way="cpu",
                    board=board,
                    player=1,
                    iters=64,
                    seed=7,
                    budget_us=8000,
                    budget_reserve_us=reserve,
                    budget_scope="request",
                )
                assert out["clipr_way"] == "cpu"
                assert board[out["move"]] == 0
                assert q.alive
                if lane == "tictactoe":
                    assert out.get("request_deadline_miss") is False


def test_r03_quartz_net_evaluator_cuda_default_and_split():
    game = MNK()

    class _Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(int(np.prod(game.shape)), game.actions + 1)

        def forward(self, x):
            return self.layer(x.flatten(1))

    net = _Net().cuda()
    meter = Meter("cuda:0")
    ev = NetEvaluator(game, net, "v1", meter=meter)
    assert ev.device.type == "cuda"
    prior, val = ev(game.initial())
    assert prior.shape == (game.actions,) and np.isfinite(val)
    summary = meter.summary()
    assert summary["network"]["calls"] == 1 and summary["d2h"]["calls"] == 1


def test_r04_transfer_reuse_cross_device_preserves_monitor():
    cpu_t = torch.tensor([1.0, 2.0], device="cpu")
    cuda_t = torch.tensor([1.0, 2.0], device="cuda:0")

    mon = MismatchMonitor(0.1)
    store = TransferReuse(mon, consent=True, relicense="version", audit_rate=1.0)
    assert store.decide("k", 1, "v1", lambda: cpu_t, 5)[1] == "paid"
    _, how = store.decide("k", 2, "v2", lambda: cuda_t, 5)
    assert how == "audit"
    assert store.stats["paid"] == 1 and store.stats["audit"] == 1 and store.stats["mismatch"] == 1
    assert mon.epoch == 1 and mon.n == 1 and mon.mismatches == 1

    # Aborted CUDA relicense must leave monitor epoch, count, state, and version untouched.
    snap = (mon.epoch, mon.n, mon.state, store._version, dict(store.stats))

    def _boom():
        raise RuntimeError("cuda compute aborted")

    with pytest.raises(RuntimeError, match="cuda compute aborted"):
        store.decide("k", 3, "v3", _boom, 5)
    assert (mon.epoch, mon.n, mon.state, store._version, dict(store.stats)) == snap


def test_certified_sfl_loss_cuda_determinism():
    outputs = 4
    gen = torch.Generator(device="cuda").manual_seed(2026)
    x = torch.randn(6, 1, 2, 3, device="cuda", generator=gen)
    index = torch.tensor([[0, 1, 2], [3, 4, 5], [0, 2, 4], [1, 3, 5]], dtype=torch.long, device="cuda")
    label = torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]], device="cuda")

    def _run_once():
        with _deterministic_cuda():
            torch.manual_seed(17)
            torch.cuda.manual_seed_all(17)
            net = RelationalBoard(BoardConfig(1, 2, 3, outputs, bound=0.1, seed=17)).cuda()
            logits, aux = net(x, select="certified", details=True)
            loss = sfl_loss(logits, aux, index, label, grid=x)
            loss.backward()
            grads = {name: p.grad.detach().clone() for name, p in net.named_parameters() if p.grad is not None}
            return logits.detach().clone(), loss.detach().clone(), grads

    l1, loss1, g1 = _run_once()
    l2, loss2, g2 = _run_once()
    assert torch.equal(l1, l2)
    assert torch.equal(loss1, loss2)
    assert set(g1) == set(g2)
    for name in g1:
        assert torch.equal(g1[name], g2[name]), name


def test_release_describe_cuda_precision_metadata(monkeypatch):
    required = {
        "python", "platform", "numpy", "torch", "cuda",
        "gpu_name", "gpu_pci_bus_id", "gpu_total_memory_bytes",
        "gpu_compute_capability", "gpu_multiprocessor_count",
        "driver_version", "cuda_runtime", "cudnn_version",
        "cudnn_conv_fp32_precision", "matmul_fp32_precision",
        "cudnn_deterministic", "cudnn_benchmark",
        "deterministic_algorithms", "cublas_workspace_config", "load_average",
    }
    cudnn_conv = getattr(torch.backends.cudnn, "conv", None)
    prev_conv_prec = getattr(cudnn_conv, "fp32_precision", None)
    try:
        if cudnn_conv is not None and prev_conv_prec is not None:
            cudnn_conv.fp32_precision = "ieee"
        env = release.describe()["environment"]
    finally:
        if cudnn_conv is not None and prev_conv_prec is not None:
            cudnn_conv.fp32_precision = prev_conv_prec

    assert required <= set(env)
    assert env["cuda"] is True
    assert isinstance(env["gpu_name"], str) and env["gpu_name"]
    assert isinstance(env["gpu_total_memory_bytes"], int) and env["gpu_total_memory_bytes"] > 0
    assert isinstance(env["gpu_compute_capability"], str) and "." in env["gpu_compute_capability"]
    assert isinstance(env["gpu_multiprocessor_count"], int) and env["gpu_multiprocessor_count"] > 0
    assert isinstance(env["cuda_runtime"], str)
    assert any("CUBLAS_WORKSPACE_CONFIG" in s for s in release.NOT_SUPPORTED)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    env_cpu = release.describe()["environment"]
    assert required <= set(env_cpu)
    assert env_cpu["cuda"] is False
    for key in (
        "gpu_name", "gpu_pci_bus_id", "gpu_total_memory_bytes",
        "gpu_compute_capability", "gpu_multiprocessor_count",
        "driver_version", "cuda_runtime", "cudnn_version",
    ):
        assert env_cpu[key] is None, key
