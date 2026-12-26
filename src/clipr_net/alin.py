"""Research-only ALIN module decoupling latent relation GNN from computation wiring DAG.

Two independent graph axes:
* ``G_latent(x)``: input-dependent latent relation GNN over site slots with
  genuine sparse/gathered top-k edge execution (plus fixed-graph controls and
  a selective Self-Attention baseline).
* ``G_comp``: fixed / RandWire (Watts-Strogatz small-world DAG or random
  topological DAG) computation wiring graph operating independently of ``x``.

Principle 9 (no dense compute-then-mask):
Unselected edges and pruned batch rows are physically excluded before entering
edge message kernels (``msg_mlp`` / ``attn_edge_proj``) and node/stage update
kernels (``node_mlp`` / ``comp_ops``). Forward hooks record the exact tensor
leading dimensions executed inside each kernel:
``(edges_executed, edges_possible, rows_executed, rows_possible, dense_mask_bypass)``.
Lightweight dot-product routing scores used to choose top-k neighbors are
reported separately as ``router_scores_computed`` so routing overhead is never
hidden.

This module is research-only and is NOT imported by ``import clipr_net``.
The package default remains ``policies.DEFAULT == "direct"`` and
``DEFAULT_STYLE == "mlp"``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .contract import ContractError

__all__ = [
    "ALINConfig",
    "ALINModel",
    "CompGraphSpec",
    "ExecutionStats",
    "InterventionSpec",
    "build_comp_graph",
    "build_fixed_latent_edges",
    "count_parameters",
    "detect_dense_mask_bypass",
    "verify_no_dense_mask_bypass",
]

COMP_WIRINGS = ("fixed_chain", "fixed_resnet", "randwire_ws", "randwire_dag")
LOCAL_ENCODERS = ("resnet", "cnn", "linear")
LATENT_MODES = (
    "dynamic_topk",
    "fixed_ring",
    "fixed_random",
    "fixed_pairs",
    "fixed_all",
    "self_attention",
    "none",
)


@dataclass(frozen=True)
class CompGraphSpec:
    """Input-independent computation wiring DAG specification ``G_comp``.

    Nodes are ordered topologically ``0 .. n_nodes - 1`` with source ``0`` and
    sink ``n_nodes - 1``. Every edge ``(u, v)`` satisfies ``u < v``.
    """

    wiring: str
    n_nodes: int
    edges: tuple[tuple[int, int], ...]
    seed: int
    ws_k: int = 2
    ws_p: float = 0.5

    def __post_init__(self) -> None:
        if self.n_nodes < 2:
            raise ContractError("CompGraphSpec requires at least 2 nodes")
        for u, v in self.edges:
            if not (0 <= u < v < self.n_nodes):
                raise ContractError(f"CompGraphSpec edge ({u}, {v}) violates topological order")
        if len(set(self.edges)) != len(self.edges):
            raise ContractError("CompGraphSpec contains duplicate edges")

    def predecessors(self, node: int) -> tuple[int, ...]:
        return tuple(u for u, v in self.edges if v == node)

    def to_dict(self) -> dict[str, Any]:
        indeg = [len(self.predecessors(v)) for v in range(1, self.n_nodes)]
        return {
            "wiring": self.wiring,
            "n_nodes": self.n_nodes,
            "n_edges": len(self.edges),
            "possible_dag_edges": self.n_nodes * (self.n_nodes - 1) // 2,
            "edges": [list(e) for e in self.edges],
            "seed": self.seed,
            "ws_k": self.ws_k,
            "ws_p": self.ws_p,
            "in_degree_stats": {
                "min": min(indeg) if indeg else 0,
                "max": max(indeg) if indeg else 0,
                "mean": round(sum(indeg) / len(indeg), 4) if indeg else 0.0,
            },
        }


def build_comp_graph(
    wiring: str,
    n_nodes: int = 6,
    *,
    seed: int = 220301,
    ws_k: int = 2,
    ws_p: float = 0.5,
    extra_parents: int = 1,
) -> CompGraphSpec:
    """Build a deterministic topological computation DAG ``G_comp``."""
    if wiring not in COMP_WIRINGS:
        raise ContractError(f"unknown comp wiring {wiring!r}")
    if not isinstance(n_nodes, int) or isinstance(n_nodes, bool) or n_nodes < 3:
        raise ContractError("n_nodes must be an integer >= 3")
    rng = random.Random(seed)
    edges: set[tuple[int, int]] = set()

    if wiring == "fixed_chain":
        for v in range(1, n_nodes):
            edges.add((v - 1, v))
    elif wiring == "fixed_resnet":
        for v in range(1, n_nodes):
            edges.add((v - 1, v))
            if v >= 2 and v % 2 == 0:
                edges.add((v - 2, v))
    elif wiring == "randwire_ws":
        # Watts-Strogatz small-world graph on internal nodes 1 .. n_nodes - 2,
        # oriented strictly u < v to form a DAG (Xie et al. 2019 RandWire style).
        m = n_nodes - 2
        if m < 2:
            edges.add((0, n_nodes - 1))
        else:
            k_eff = min(max(2, ws_k - (ws_k % 2)), m - (1 if m % 2 == 0 else 0))
            if k_eff < 2:
                for i in range(m - 1):
                    edges.add((1 + i, 1 + i + 1))
            else:
                half = k_eff // 2
                adj: dict[int, set[int]] = {i: set() for i in range(m)}
                for i in range(m):
                    for d in range(1, half + 1):
                        j = (i + d) % m
                        if i != j:
                            adj[i].add(j)
                            adj[j].add(i)
                # Rewire forward ring edges with probability ws_p.
                for i in range(m):
                    for d in range(1, half + 1):
                        j = (i + d) % m
                        if rng.random() < ws_p and j in adj[i]:
                            candidates = [c for c in range(m) if c != i and c not in adj[i]]
                            if candidates:
                                new_j = rng.choice(candidates)
                                adj[i].remove(j)
                                adj[j].remove(i)
                                adj[i].add(new_j)
                                adj[new_j].add(i)
                for i in range(m):
                    for j in adj[i]:
                        if i < j:
                            edges.add((1 + i, 1 + j))
            # Connect source 0 to all internal nodes with in-degree 0.
            has_in = {v for _, v in edges}
            for v in range(1, n_nodes - 1):
                if v not in has_in:
                    edges.add((0, v))
            # Connect all internal nodes with out-degree 0 to sink n_nodes - 1.
            has_out = {u for u, _ in edges}
            for u in range(1, n_nodes - 1):
                if u not in has_out:
                    edges.add((u, n_nodes - 1))
    elif wiring == "randwire_dag":
        # Each node v has mandatory predecessor v-1 and sampled earlier parents.
        for v in range(1, n_nodes):
            edges.add((v - 1, v))
            pool = list(range(v - 1))
            if pool and extra_parents > 0:
                take = min(extra_parents, len(pool))
                for u in rng.sample(pool, take):
                    edges.add((u, v))

    return CompGraphSpec(
        wiring=wiring,
        n_nodes=n_nodes,
        edges=tuple(sorted(edges)),
        seed=seed,
        ws_k=ws_k,
        ws_p=ws_p,
    )


def build_fixed_latent_edges(
    mode: str,
    n_sites: int,
    top_k: int,
    *,
    seed: int = 220309,
) -> list[list[int]]:
    """Build an input-independent neighbor list of shape ``(n_sites, k_eff)``."""
    if n_sites < 2:
        raise ContractError("n_sites must be >= 2")
    if mode == "fixed_all":
        return [[j for j in range(n_sites) if j != i] for i in range(n_sites)]
    k_eff = max(0, min(top_k, n_sites - 1))
    if k_eff == 0:
        return [[] for _ in range(n_sites)]
    if mode == "fixed_ring":
        edges: list[list[int]] = []
        for i in range(n_sites):
            nbrs: list[int] = []
            step = 1
            while len(nbrs) < k_eff:
                cand_r = (i + step) % n_sites
                if cand_r != i and cand_r not in nbrs:
                    nbrs.append(cand_r)
                if len(nbrs) >= k_eff:
                    break
                cand_l = (i - step) % n_sites
                if cand_l != i and cand_l not in nbrs:
                    nbrs.append(cand_l)
                step += 1
            edges.append(nbrs)
        return edges
    if mode == "fixed_pairs":
        # Non-local antipodal pairing (i <-> (i + n_sites // 2) % n_sites), then ring fill.
        half = n_sites // 2
        edges = []
        for i in range(n_sites):
            nbrs = [(i + half) % n_sites]
            step = 1
            while len(nbrs) < k_eff:
                cand = (i + step) % n_sites
                if cand != i and cand not in nbrs:
                    nbrs.append(cand)
                step += 1
            edges.append(nbrs[:k_eff])
        return edges
    if mode == "fixed_random":
        rng = random.Random(seed)
        edges = []
        for i in range(n_sites):
            pool = [j for j in range(n_sites) if j != i]
            edges.append(sorted(rng.sample(pool, k_eff)))
        return edges
    raise ContractError(f"unsupported fixed latent edge mode {mode!r}")


@dataclass(frozen=True)
class ALINConfig:
    """Configuration for :class:`ALINModel`."""

    in_channels: int
    height: int
    width: int
    outputs: int
    hidden: int = 24
    msg_hidden: int = 24
    local_encoder: str = "resnet"
    comp_wiring: str = "randwire_ws"
    comp_nodes: int = 6
    comp_ws_k: int = 2
    comp_ws_p: float = 0.5
    latent_mode: str = "dynamic_topk"
    top_k: int = 2
    latent_iters: int = 2
    rewire_each_step: bool = True
    allow_self: bool = False
    seed: int = 220301
    comp_seed: int = 220311
    latent_seed: int = 220321

    def __post_init__(self) -> None:
        ints = (
            self.in_channels,
            self.height,
            self.width,
            self.outputs,
            self.hidden,
            self.msg_hidden,
            self.comp_nodes,
        )
        if any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in ints):
            raise ContractError("dimensions, outputs, and comp_nodes must be positive integers")
        if self.height * self.width < 2:
            raise ContractError("at least two spatial sites are required")
        if self.local_encoder not in LOCAL_ENCODERS:
            raise ContractError(f"unknown local_encoder {self.local_encoder!r}")
        if self.comp_wiring not in COMP_WIRINGS:
            raise ContractError(f"unknown comp_wiring {self.comp_wiring!r}")
        if self.latent_mode not in LATENT_MODES:
            raise ContractError(f"unknown latent_mode {self.latent_mode!r}")
        if self.top_k < 0:
            raise ContractError("top_k must be non-negative")
        if self.latent_iters < 0:
            raise ContractError("latent_iters must be non-negative")

    def with_(self, **changes: Any) -> ALINConfig:
        return replace(self, **changes)


@dataclass
class InterventionSpec:
    """Runtime causal interventions applied without retraining."""

    row_mask: torch.Tensor | None = None
    zero_comp_weights: bool = False
    comp_spec_override: CompGraphSpec | None = None
    drop_comp_edges: tuple[tuple[int, int], ...] = ()
    zero_latent_weights: bool = False
    latent_iters_override: int | None = None
    rewire_each_step_override: bool | None = None
    top_k_override: int | None = None
    permute_latent_edges: bool = False
    permute_seed: int = 220399
    forced_latent_edges: torch.Tensor | None = None
    forced_latent_weights: torch.Tensor | None = None
    edge_active_mask: torch.Tensor | None = None
    zero_local_encoder: bool = False


@dataclass
class ExecutionStats:
    """Kernel-level execution counts gathered from forward hooks."""

    edges_executed: int = 0
    edges_possible: int = 0
    rows_executed: int = 0
    rows_possible: int = 0
    dense_mask_bypass: bool = False
    comp_edges_executed: int = 0
    comp_edges_possible: int = 0
    comp_rows_executed: int = 0
    comp_rows_possible: int = 0
    node_mlp_rows_executed: int = 0
    node_mlp_rows_possible: int = 0
    router_scores_computed: int = 0
    edge_kernel_calls: int = 0
    node_kernel_calls: int = 0
    comp_kernel_calls: int = 0
    max_edge_batch_seen: int = 0
    latent_iters_run: int = 0
    edge_trace_per_iter: list[list[list[int]]] = field(default_factory=list)
    comp_edges_trace: list[list[int]] = field(default_factory=list)
    active_row_indices: list[int] = field(default_factory=list)

    def as_summary_tuple(self) -> tuple[int, int, int, int, bool]:
        return (
            self.edges_executed,
            self.edges_possible,
            self.rows_executed,
            self.rows_possible,
            self.dense_mask_bypass,
        )

    def to_dict(self, *, include_trace: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "edges_executed": self.edges_executed,
            "edges_possible": self.edges_possible,
            "rows_executed": self.rows_executed,
            "rows_possible": self.rows_possible,
            "dense_mask_bypass": self.dense_mask_bypass,
            "edge_exec_ratio": (
                round(self.edges_executed / self.edges_possible, 6)
                if self.edges_possible > 0
                else 0.0
            ),
            "row_exec_ratio": (
                round(self.rows_executed / self.rows_possible, 6)
                if self.rows_possible > 0
                else 0.0
            ),
            "comp_edges_executed": self.comp_edges_executed,
            "comp_edges_possible": self.comp_edges_possible,
            "comp_rows_executed": self.comp_rows_executed,
            "comp_rows_possible": self.comp_rows_possible,
            "node_mlp_rows_executed": self.node_mlp_rows_executed,
            "node_mlp_rows_possible": self.node_mlp_rows_possible,
            "router_scores_computed": self.router_scores_computed,
            "edge_kernel_calls": self.edge_kernel_calls,
            "node_kernel_calls": self.node_kernel_calls,
            "comp_kernel_calls": self.comp_kernel_calls,
            "max_edge_batch_seen": self.max_edge_batch_seen,
            "latent_iters_run": self.latent_iters_run,
        }
        if include_trace:
            out["active_row_indices"] = list(self.active_row_indices)
            out["comp_edges_trace"] = list(self.comp_edges_trace)
            out["edge_trace_per_iter"] = list(self.edge_trace_per_iter)
        return out


def detect_dense_mask_bypass(
    *,
    hook_edges_executed: int,
    expected_selected_edges: int,
    edges_possible: int,
    hook_rows_executed: int,
    expected_active_rows: int,
    rows_possible: int,
) -> bool:
    """Return ``True`` if kernel hook counts exceed selected edges or active rows."""
    if hook_edges_executed > expected_selected_edges:
        return True
    if hook_rows_executed > expected_active_rows:
        return True
    if expected_selected_edges < edges_possible and hook_edges_executed >= edges_possible and edges_possible > 0:
        return True
    if expected_active_rows < rows_possible and hook_rows_executed >= rows_possible and rows_possible > 0:
        return True
    return False


def verify_no_dense_mask_bypass(stats: ExecutionStats) -> None:
    """Raise ``ContractError`` if dense compute-then-mask execution is detected."""
    if stats.dense_mask_bypass:
        raise ContractError(
            f"dense_mask_bypass detected: edges {stats.edges_executed}/{stats.edges_possible}, "
            f"rows {stats.rows_executed}/{stats.rows_possible}"
        )


def count_parameters(module: nn.Module) -> int:
    """Count total trainable scalar parameters."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class _SparseEdgeMessage(nn.Module):
    """Edge kernel executed strictly on gathered active ``(E_active, 2*d)`` pairs."""

    def __init__(self, hidden: int, msg_hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * hidden, msg_hidden),
            nn.SiLU(),
            nn.Linear(msg_hidden, hidden),
        )

    def forward(self, edge_pair: torch.Tensor) -> torch.Tensor:
        return self.net(edge_pair)


class _SparseEdgeValueOp(nn.Module):
    """Value kernel executed strictly on gathered active ``(E_active, d)`` edges."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, src_val: torch.Tensor) -> torch.Tensor:
        return self.proj(src_val)


class _SparseNodeUpdate(nn.Module):
    """Node update MLP executed strictly on active ``(K_rows * N, 2*d)`` states."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, node_cat: torch.Tensor) -> torch.Tensor:
        return self.net(node_cat)


class ALINModel(nn.Module):
    """Local CNN/ResNet encoder + decoupled ``G_comp`` DAG + sparse ``G_latent(x)`` GNN."""

    def __init__(self, config: ALINConfig) -> None:
        super().__init__()
        self.config = c = config
        self.n_sites = c.height * c.width
        self.dim = d = c.hidden
        self.size = (c.in_channels, c.height, c.width)
        self.comp_spec = build_comp_graph(
            c.comp_wiring,
            c.comp_nodes,
            seed=c.comp_seed,
            ws_k=c.comp_ws_k,
            ws_p=c.comp_ws_p,
        )

        devices = []
        with torch.random.fork_rng(devices=devices, enabled=True):
            torch.manual_seed(c.seed)
            kernel = (1, 3) if c.height == 1 else (3, 3)
            pad = (kernel[0] // 2, 1)
            # Local encoder (CNN / ResNet / linear projection).
            if c.local_encoder == "linear":
                self.stem = nn.Conv2d(c.in_channels, d, kernel_size=1)
                self.res = None
            else:
                self.stem = nn.Conv2d(c.in_channels, d, kernel, padding=pad)
                self.res = nn.Sequential(
                    nn.Conv2d(d, d, kernel, padding=pad),
                    nn.SiLU(),
                    nn.Conv2d(d, d, 1),
                )

            # Direct readout path (always available, independent of relational branch).
            self.direct_head = nn.Sequential(
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, c.outputs),
            )
            self.direct_pool_gate = nn.Linear(d, 1)

            # Axis 1: G_comp fixed / RandWire DAG ops (one linear+SiLU per node 1..M-1).
            self.comp_ops = nn.ModuleList(nn.Linear(d, d) for _ in range(1, c.comp_nodes))
            # Edge gates keyed by "u->v" over all possible DAG edges so causal rewiring
            # overrides can swap topologies while keeping a fixed parameter budget.
            self.comp_edge_logits = nn.ParameterDict(
                {
                    f"{u}->{v}": nn.Parameter(torch.zeros(1))
                    for u in range(c.comp_nodes)
                    for v in range(u + 1, c.comp_nodes)
                    if (u, v) in self.comp_spec.edges
                }
            )
            self.comp_edge_fallback = nn.Parameter(torch.zeros(1))
            self.comp_gate = nn.Parameter(torch.ones(1))

            # Axis 2: G_latent(x) sparse relation GNN or selective Self-Attention.
            if c.latent_mode == "self_attention":
                self.q_proj = nn.Linear(d, d)
                self.k_proj = nn.Linear(d, d)
                self.edge_msg = None
                self.edge_val = _SparseEdgeValueOp(d)
                self.node_update = _SparseNodeUpdate(d)
            elif c.latent_mode == "none":
                self.q_proj = None
                self.k_proj = None
                self.edge_msg = None
                self.edge_val = None
                self.node_update = None
            else:
                self.q_proj = nn.Linear(d, d)
                self.k_proj = nn.Linear(d, d)
                self.edge_msg = _SparseEdgeMessage(d, c.msg_hidden)
                self.edge_val = None
                self.node_update = _SparseNodeUpdate(d)

            self.rel_norm = nn.LayerNorm(d)
            self.rel_pool_gate = nn.Linear(d, 1)
            self.rel_head = nn.Sequential(
                nn.Linear(d, d),
                nn.SiLU(),
                nn.Linear(d, c.outputs),
            )
            self.rel_scale = nn.Parameter(torch.ones(1))

        # Execution counters driven strictly by PyTorch forward hooks.
        self._active_stats: ExecutionStats | None = None
        self._hook_handles: list[Any] = []
        self._install_hooks()

    def _install_hooks(self) -> None:
        if self.edge_msg is not None:
            def _edge_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
                st = self._active_stats
                if st is None or not inp:
                    return
                n_edges = int(inp[0].shape[0])
                st.edges_executed += n_edges
                st.edge_kernel_calls += 1
                if n_edges > st.max_edge_batch_seen:
                    st.max_edge_batch_seen = n_edges

            self._hook_handles.append(self.edge_msg.register_forward_hook(_edge_hook))

        if self.edge_val is not None:
            def _val_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
                st = self._active_stats
                if st is None or not inp:
                    return
                n_edges = int(inp[0].shape[0])
                st.edges_executed += n_edges
                st.edge_kernel_calls += 1
                if n_edges > st.max_edge_batch_seen:
                    st.max_edge_batch_seen = n_edges

            self._hook_handles.append(self.edge_val.register_forward_hook(_val_hook))

        if self.node_update is not None:
            def _node_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
                st = self._active_stats
                if st is None or not inp:
                    return
                n_node_rows = int(inp[0].shape[0])
                st.node_mlp_rows_executed += n_node_rows
                st.node_kernel_calls += 1

            self._hook_handles.append(self.node_update.register_forward_hook(_node_hook))

        for op in self.comp_ops:
            def _comp_hook(_mod: nn.Module, inp: tuple[Any, ...], _out: Any) -> None:
                st = self._active_stats
                if st is None or not inp:
                    return
                st.comp_rows_executed += int(inp[0].shape[0])
                st.comp_kernel_calls += 1

            self._hook_handles.append(op.register_forward_hook(_comp_hook))

    def _check_input(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or x.dim() != 4 or tuple(x.shape[1:]) != self.size:
            raise ContractError(f"expected BCHW with shape (*, {self.size[0]}, {self.size[1]}, {self.size[2]})")
        if not x.is_floating_point():
            raise ContractError("expected floating point input tensor")
        if not torch.isfinite(x).all():
            raise ContractError("input tensor contains non-finite values")
        return x

    def _resolve_active_rows(self, batch: int, row_mask: torch.Tensor | None, device: torch.device) -> torch.Tensor:
        if row_mask is None:
            return torch.arange(batch, dtype=torch.long, device=device)
        rm = torch.as_tensor(row_mask, device=device)
        if rm.dtype == torch.bool:
            if rm.shape != (batch,):
                raise ContractError(f"row_mask bool tensor must have shape ({batch},)")
            return torch.nonzero(rm, as_tuple=False).flatten()
        if rm.dim() != 1 or rm.is_floating_point() or rm.is_complex():
            raise ContractError("row_mask indices must be a 1D integer tensor")
        rm = rm.long()
        if rm.numel() and (int(rm.min().item()) < 0 or int(rm.max().item()) >= batch):
            raise ContractError("row_mask index out of bounds")
        if rm.unique().numel() != rm.numel():
            raise ContractError("row_mask indices must be unique")
        return rm

    def encode_local(self, x: torch.Tensor, *, zero_encoder: bool = False) -> torch.Tensor:
        """CNN / ResNet / linear local site encoder producing ``(B, N, d)``."""
        if zero_encoder:
            return torch.zeros((x.shape[0], self.n_sites, self.dim), dtype=x.dtype, device=x.device)
        h = F.silu(self.stem(x))
        if self.res is not None:
            delta = self.res(h)
            if self.config.local_encoder == "resnet":
                h = F.silu(delta + h)
            else:
                h = F.silu(delta)
        return h.flatten(2).transpose(1, 2)

    def _run_comp_dag(
        self,
        h_act: torch.Tensor,
        spec: CompGraphSpec,
        stats: ExecutionStats,
        *,
        drop_edges: tuple[tuple[int, int], ...] = (),
        zero_weights: bool = False,
        record_trace: bool = False,
    ) -> torch.Tensor:
        """Execute ``G_comp`` DAG strictly on ``h_act`` and existing DAG edges."""
        k_rows, n_sites, d = h_act.shape
        stats.comp_edges_possible += k_rows * (spec.n_nodes * (spec.n_nodes - 1) // 2)
        stats.comp_rows_possible += k_rows * (spec.n_nodes - 1) * n_sites
        if zero_weights or k_rows == 0:
            return h_act

        drop_set = set(drop_edges)
        states: dict[int, torch.Tensor] = {0: h_act}
        executed_pairs: list[list[int]] = []

        for v in range(1, spec.n_nodes):
            preds = [u for u in spec.predecessors(v) if (u, v) not in drop_set and u in states]
            if not preds:
                continue
            if len(preds) == 1:
                u = preds[0]
                agg = states[u]
                stats.comp_edges_executed += k_rows
                if record_trace:
                    executed_pairs.append([u, v])
            else:
                logits = torch.cat(
                    [
                        self.comp_edge_logits[f"{u}->{v}"]
                        if f"{u}->{v}" in self.comp_edge_logits
                        else self.comp_edge_fallback
                        for u in preds
                    ],
                    dim=0,
                )
                w = logits.softmax(dim=0)
                agg = torch.zeros_like(h_act)
                for idx_p, u in enumerate(preds):
                    agg = agg + w[idx_p] * states[u]
                    stats.comp_edges_executed += k_rows
                    if record_trace:
                        executed_pairs.append([u, v])
            flat = agg.reshape(k_rows * n_sites, d)
            out_flat = F.silu(self.comp_ops[v - 1](flat))
            states[v] = out_flat.reshape(k_rows, n_sites, d)

        if record_trace:
            stats.comp_edges_trace = executed_pairs
        out = states.get(spec.n_nodes - 1, h_act)
        return h_act + self.comp_gate * out

    def _select_latent_edges(
        self,
        z: torch.Tensor,
        k_eff: int,
        stats: ExecutionStats,
        *,
        intervention: InterventionSpec,
        step_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(idx, probs)`` of shape ``(K_rows, N, k_sel)``."""
        k_rows, n_sites, d = z.shape
        device = z.device
        dtype = z.dtype
        mode = self.config.latent_mode

        if intervention.forced_latent_edges is not None:
            idx = intervention.forced_latent_edges.to(device=device, dtype=torch.long)
            if idx.shape[0] != k_rows or idx.shape[1] != n_sites:
                raise ContractError("forced_latent_edges batch/site shape mismatch")
            k_sel = idx.shape[2]
            if intervention.forced_latent_weights is not None:
                probs = intervention.forced_latent_weights.to(device=device, dtype=dtype)
            else:
                probs = torch.full((k_rows, n_sites, k_sel), 1.0 / max(1, k_sel), dtype=dtype, device=device)
            return idx, probs

        if mode in ("fixed_ring", "fixed_random", "fixed_pairs", "fixed_all"):
            nbrs = build_fixed_latent_edges(
                mode, n_sites, k_eff, seed=self.config.latent_seed
            )
            k_sel = len(nbrs[0]) if nbrs else 0
            idx_base = torch.tensor(nbrs, dtype=torch.long, device=device)
            idx = idx_base.unsqueeze(0).expand(k_rows, -1, -1).contiguous()
            if k_sel == 0:
                probs = torch.empty((k_rows, n_sites, 0), dtype=dtype, device=device)
            else:
                probs = torch.full((k_rows, n_sites, k_sel), 1.0 / k_sel, dtype=dtype, device=device)
        else:
            # dynamic_topk or self_attention
            assert self.q_proj is not None and self.k_proj is not None
            q = self.q_proj(z)
            k = self.k_proj(z)
            scores = (q @ k.transpose(1, 2)) / math.sqrt(d)
            stats.router_scores_computed += k_rows * n_sites * (
                n_sites if self.config.allow_self else n_sites - 1
            )
            if not self.config.allow_self:
                eye = torch.eye(n_sites, dtype=torch.bool, device=device).unsqueeze(0)
                scores = scores.masked_fill(eye, -1e9)
            max_k = n_sites if self.config.allow_self else n_sites - 1
            k_sel = max(0, min(k_eff, max_k))
            if k_sel == 0:
                return (
                    torch.empty((k_rows, n_sites, 0), dtype=torch.long, device=device),
                    torch.empty((k_rows, n_sites, 0), dtype=dtype, device=device),
                )
            top_vals, idx = scores.topk(k_sel, dim=-1)
            probs = top_vals.softmax(dim=-1)

        if intervention.permute_latent_edges and idx.shape[-1] > 0:
            # Causal edge-selection ablation: replace selected neighbors with
            # random distinct non-self neighbors of the same degree k_sel.
            g = torch.Generator(device="cpu")
            g.manual_seed(intervention.permute_seed + 1009 * step_idx)
            perm_list = []
            for _r in range(k_rows):
                row_nbrs = []
                for i in range(n_sites):
                    pool = [j for j in range(n_sites) if self.config.allow_self or j != i]
                    order = torch.randperm(len(pool), generator=g)[: idx.shape[-1]].tolist()
                    row_nbrs.append([pool[p] for p in order])
                perm_list.append(row_nbrs)
            idx = torch.tensor(perm_list, dtype=torch.long, device=device)
            # Recompute uniform weights for permuted edges to sever learned selection.
            probs = torch.full_like(probs, 1.0 / idx.shape[-1])

        return idx, probs

    def _run_sparse_latent_step(
        self,
        z: torch.Tensor,
        idx: torch.Tensor,
        probs: torch.Tensor,
        *,
        edge_active_mask: torch.Tensor | None,
        zero_weights: bool,
    ) -> tuple[torch.Tensor, int]:
        """Gather active edges ONLY and run edge + node kernels with zero dense compute."""
        k_rows, n_sites, d = z.shape
        k_sel = idx.shape[-1]
        if k_rows == 0 or k_sel == 0 or zero_weights:
            return z, 0

        r_idx = torch.arange(k_rows, device=z.device)[:, None, None].expand(k_rows, n_sites, k_sel)
        dst_idx = torch.arange(n_sites, device=z.device)[None, :, None].expand(k_rows, n_sites, k_sel)
        src_idx = idx

        if edge_active_mask is not None:
            mask = edge_active_mask.to(device=z.device, dtype=torch.bool)
            if mask.shape != (k_rows, n_sites, k_sel):
                raise ContractError("edge_active_mask must match (K_rows, N, k_sel)")
            r_e = r_idx[mask]
            dst_e = dst_idx[mask]
            src_e = src_idx[mask]
            w_e = probs[mask]
        else:
            r_e = r_idx.reshape(-1)
            dst_e = dst_idx.reshape(-1)
            src_e = src_idx.reshape(-1)
            w_e = probs.reshape(-1)

        e_active = int(r_e.numel())
        if e_active == 0:
            return z, 0

        # Physical gather of ONLY active (row, dst, src) endpoints.
        h_src = z[r_e, src_e]  # (e_active, d)
        if self.config.latent_mode == "self_attention":
            assert self.edge_val is not None
            m_e = self.edge_val(h_src)
        else:
            assert self.edge_msg is not None
            h_dst = z[r_e, dst_e]  # (e_active, d)
            m_e = self.edge_msg(torch.cat((h_dst, h_src), dim=-1))

        weighted = m_e * w_e.unsqueeze(-1)
        flat_dst = r_e * n_sites + dst_e
        agg_flat = torch.zeros((k_rows * n_sites, d), dtype=z.dtype, device=z.device)
        agg_flat.index_add_(0, flat_dst, weighted)

        # Node update MLP runs ONLY on active rows.
        assert self.node_update is not None
        z_flat = z.reshape(k_rows * n_sites, d)
        delta_flat = self.node_update(torch.cat((z_flat, agg_flat), dim=-1))
        z_next = (z_flat + delta_flat).reshape(k_rows, n_sites, d)
        return z_next, e_active

    def _pool_logits(self, h: torch.Tensor, gate_layer: nn.Linear, head: nn.Module) -> torch.Tensor:
        w = gate_layer(h).softmax(dim=1)
        pooled = (w * h).sum(dim=1)
        return head(pooled)

    def forward(
        self,
        x: torch.Tensor,
        *,
        intervention: InterventionSpec | None = None,
        return_stats: bool = False,
        record_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ExecutionStats]:
        x = self._check_input(x)
        iv = intervention or InterventionSpec()
        batch = x.shape[0]
        device = x.device
        active_rows = self._resolve_active_rows(batch, iv.row_mask, device)
        k_rows = int(active_rows.numel())

        # Local CNN/ResNet/linear encoding + direct path.
        h_all = self.encode_local(x, zero_encoder=iv.zero_local_encoder)
        direct_logits = self._pool_logits(h_all, self.direct_pool_gate, self.direct_head)

        iters = self.config.latent_iters if iv.latent_iters_override is None else iv.latent_iters_override
        if iters < 0:
            raise ContractError("latent_iters_override must be non-negative")
        rewire = self.config.rewire_each_step if iv.rewire_each_step_override is None else iv.rewire_each_step_override
        k_eff = self.config.top_k if iv.top_k_override is None else iv.top_k_override
        if self.config.latent_mode == "self_attention" and iv.top_k_override is None:
            k_eff = self.config.top_k
        if self.config.latent_mode == "none":
            iters_run = 0
        else:
            iters_run = iters

        per_row_possible = self.n_sites * (self.n_sites if self.config.allow_self else self.n_sites - 1)
        stats = ExecutionStats(
            edges_possible=iters_run * batch * per_row_possible,
            rows_possible=batch,
            node_mlp_rows_possible=iters_run * batch * self.n_sites,
            latent_iters_run=iters_run,
            active_row_indices=[int(i) for i in active_rows.detach().cpu().tolist()],
        )

        # If no rows are active, skip G_comp, G_latent, and relational readout completely.
        if k_rows == 0:
            stats.rows_executed = 0
            stats.dense_mask_bypass = False
            if return_stats:
                return direct_logits, stats
            return direct_logits

        stats.rows_executed = k_rows
        # Physical row gather: pruned rows DO NOT enter G_comp or G_latent kernels.
        h_act = h_all.index_select(0, active_rows)
        comp_spec = iv.comp_spec_override or self.comp_spec

        prev_stats = self._active_stats
        self._active_stats = stats
        expected_edges = 0
        try:
            z = self._run_comp_dag(
                h_act,
                comp_spec,
                stats,
                drop_edges=iv.drop_comp_edges,
                zero_weights=iv.zero_comp_weights,
                record_trace=record_trace,
            )

            cached_idx: torch.Tensor | None = None
            cached_probs: torch.Tensor | None = None
            for t in range(iters_run):
                if t == 0 or rewire or cached_idx is None or cached_probs is None:
                    idx, probs = self._select_latent_edges(
                        z, k_eff, stats, intervention=iv, step_idx=t
                    )
                    if not rewire:
                        cached_idx, cached_probs = idx, probs
                else:
                    idx, probs = cached_idx, cached_probs

                if record_trace:
                    stats.edge_trace_per_iter.append(idx[0].detach().cpu().tolist())

                z, e_step = self._run_sparse_latent_step(
                    z,
                    idx,
                    probs,
                    edge_active_mask=iv.edge_active_mask,
                    zero_weights=iv.zero_latent_weights,
                )
                expected_edges += e_step
        finally:
            self._active_stats = prev_stats

        z = self.rel_norm(z)
        rel_logits = self._pool_logits(z, self.rel_pool_gate, self.rel_head)
        corrected_act = direct_logits.index_select(0, active_rows) + self.rel_scale * rel_logits
        out = direct_logits.index_copy(0, active_rows, corrected_act)

        stats.dense_mask_bypass = detect_dense_mask_bypass(
            hook_edges_executed=stats.edges_executed,
            expected_selected_edges=expected_edges,
            edges_possible=stats.edges_possible,
            hook_rows_executed=stats.rows_executed,
            expected_active_rows=k_rows,
            rows_possible=stats.rows_possible,
        ) or (
            stats.node_mlp_rows_executed > iters_run * k_rows * self.n_sites
        ) or (
            stats.comp_rows_executed > k_rows * (comp_spec.n_nodes - 1) * self.n_sites
        )
        if return_stats:
            return out, stats
        return out
