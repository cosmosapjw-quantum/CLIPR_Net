"""Research-only CLIPR PyTorch GPU pattern-network worker for QUARTZ QZ173.

Speaks the ``QZ173`` ``bin_io_fast_unix`` protocol (``QZ173B01`` requests and
``QZ173R01`` responses) over a short ``AF_UNIX`` socket directly to a QUARTZ
production server binary (``mcts_demo --server``).

Design rules:
- Lazy ``torch`` import: importing ``clipr_net`` or ``clipr_net.quartz_gpu``
  never imports ``torch``.
- Never imports QUARTZ code and never loads external QUARTZ Gen2 checkpoints.
- Tracks real forward-hook counts (``live_rpc_calls``, ``live_gpu_forwards``,
  ``live_forward_hook_calls``) so actual GPU evaluations are distinguishable
  from warm QUARTZ server cache hits.
- Uses canonical timestamp-free weight files (``CLPRW01``) for deterministic
  SHA-256 identity verification across rebuilds.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import secrets
import selectors
import socket
import struct
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from .contract import ContractError
from .games import MNK
from .quartz import QuartzServer

__all__ = [
    "CLPRW_MAGIC",
    "DEFAULT_ARCH_CFG",
    "LANE_ID_TICTACTOE",
    "TICTACTOE_CHANNELS",
    "TICTACTOE_PLANE_FLOATS",
    "TICTACTOE_SIZE",
    "V13_HDR_SIZE",
    "V13_REQ_MAGIC",
    "V13_RESP_MAGIC",
    "QuartzGpuWorker",
    "build_clipr_quartz_net",
    "compute_input_order_hash",
    "configure_deterministic_runtime",
    "encode_mnk_tictactoe_planes",
    "encode_tictactoe_planes",
    "encode_v13_request",
    "encode_v13_response",
    "eval_reference_cpu",
    "load_canonical_weights",
    "make_short_sock_path",
    "paired_quartz_gpu_server",
    "parse_v13_request",
    "parse_v13_response",
    "qz173_roundtrip",
    "save_canonical_weights",
    "sha256_file",
    "train_clipr_quartz_weights",
    "weights_digest_from_sha256",
]

V13_REQ_MAGIC = b"QZ173B01"
V13_RESP_MAGIC = b"QZ173R01"
V13_HDR_FMT = "<8sIBBHQQQQ"
V13_RESP_HDR_FMT = "<8sIHHQQQQ"
V13_HDR_SIZE = 48
MAX_FRAME_BYTES = 32 * 1024 * 1024
MAX_TX_BUF_BYTES = 8 * 1024 * 1024
MAX_UNIX_PATH_BYTES = 107  # Linux sun_path holds 108 bytes including trailing NUL.

CLPRW_MAGIC = b"CLPRW01\n"
LANE_ID_TICTACTOE = 1
TICTACTOE_HISTORY_LEN = 8
TICTACTOE_CHANNELS = TICTACTOE_HISTORY_LEN * 2 + 1  # 17
TICTACTOE_SIZE = 9
TICTACTOE_PLANE_FLOATS = TICTACTOE_CHANNELS * TICTACTOE_SIZE  # 153

DEFAULT_ARCH_CFG: dict[str, Any] = {
    "arch": "clipr_quartz_relational_resnet_v1",
    "in_channels": TICTACTOE_CHANNELS,
    "board_size": 3,
    "n_actions": TICTACTOE_SIZE,
    "width": 32,
    "blocks": 2,
    "gn_groups": 4,
    "value_hidden": 32,
}


def sha256_file(path: str | os.PathLike[str]) -> str:
    """Return lowercase 64-char SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights_digest_from_sha256(sha_hex: str) -> int:
    """Derive non-zero unsigned 64-bit digest from a 64-char SHA-256 hex string."""
    if not isinstance(sha_hex, str) or len(sha_hex) != 64:
        raise ContractError("weights_sha256 must be a 64-char hex string")
    raw = bytes.fromhex(sha_hex)
    val = int.from_bytes(raw[:8], "little", signed=False)
    return val if val != 0 else 1


def validate_unix_sock_path(sock_path: str | os.PathLike[str]) -> str:
    """Validate AF_UNIX socket path byte length (< 108 bytes including NUL)."""
    s = os.fspath(sock_path)
    if not isinstance(s, str) or not s:
        raise ContractError("socket path must be a non-empty string")
    encoded_len = len(s.encode("utf-8"))
    if encoded_len > MAX_UNIX_PATH_BYTES:
        raise ContractError(
            f"AF_UNIX socket path too long ({encoded_len} bytes > {MAX_UNIX_PATH_BYTES}): {s!r}"
        )
    return s


def make_short_sock_path(prefix: str = "g03") -> str:
    """Return an unused short socket path under ``/tmp/clipr-<prefix>-<hex>.sock``."""
    safe = "".join(ch for ch in prefix.lower() if ch.isalnum() or ch == "-")[:10] or "g03"
    for _ in range(16):
        candidate = f"/tmp/clipr-{safe}-{os.getpid()}-{secrets.token_hex(4)}.sock"
        validate_unix_sock_path(candidate)
        if not os.path.exists(candidate):
            return candidate
    raise RuntimeError("failed to allocate unused AF_UNIX socket path")


def compute_input_order_hash(items: list[dict[str, Any]]) -> int:
    """FNV-1a 64-bit hash over item count and legal action ordering (matches QZ173)."""
    h = 0xCBF29CE484222325
    prime = 0x100000001B3
    mask = 0xFFFFFFFFFFFFFFFF
    h = ((h ^ len(items)) * prime) & mask
    for it in items:
        leg = it["legal"]
        h = ((h ^ len(leg)) * prime) & mask
        for act in leg:
            h = ((h ^ (int(act) & 0xFFFFFFFF)) * prime) & mask
    return h


def encode_tictactoe_planes(
    board: list[int] | tuple[int, ...],
    player: int,
    recent_moves: list[int] | tuple[int, ...] = (),
) -> np.ndarray:
    """Encode a 3x3 board into QUARTZ tictactoe ``[17, 3, 3]`` float32 planes.

    Matches QUARTZ ``tictactoe::encode_planes_into``:
    - ``board`` entries are ``1`` (first player), ``-1`` (second player), ``0`` (empty).
    - ``player`` is ``1`` or ``-1`` (current player to move).
    - planes ``0..1``: current board (my stones, opponent stones).
    - planes ``2..15``: up to 7 prior boards obtained by undoing ``recent_moves``.
    - plane ``16``: color plane (``1.0`` if ``player == 1`` else ``0.0``).
    """
    if len(board) != TICTACTOE_SIZE:
        raise ContractError(f"board must have {TICTACTOE_SIZE} cells")
    if player not in (-1, 1):
        raise ContractError("player must be 1 or -1")
    vals = [int(v) for v in board]
    if any(v not in (-1, 0, 1) for v in vals):
        raise ContractError("board cells must be in {-1, 0, 1}")
    out = np.zeros(TICTACTOE_PLANE_FLOATS, dtype="<f4")
    cp = int(player)
    n = TICTACTOE_SIZE
    for i, v in enumerate(vals):
        if v == cp:
            out[i] = 1.0
        elif v != 0:
            out[n + i] = 1.0
    hist = list(vals)
    trimmed = list(recent_moves)[-(TICTACTOE_HISTORY_LEN - 1) :]
    for k, mv in enumerate(reversed(trimmed)):
        idx = int(mv)
        if not 0 <= idx < n:
            raise ContractError(f"recent move out of range: {idx}")
        hist[idx] = 0
        base = (k + 1) * 2 * n
        for i, v in enumerate(hist):
            if v == cp:
                out[base + i] = 1.0
            elif v != 0:
                out[base + n + i] = 1.0
    if cp == 1:
        out[(TICTACTOE_CHANNELS - 1) * n :] = 1.0
    return out


def encode_mnk_tictactoe_planes(
    state: tuple[int, ...],
    recent_moves: list[int] | tuple[int, ...] = (),
) -> np.ndarray:
    """Convert ``clipr_net.games.MNK(3, 3, 3)`` state ``(0,1,2)`` to ``[17,3,3]`` planes."""
    if len(state) != TICTACTOE_SIZE or any(c not in (0, 1, 2) for c in state):
        raise ContractError("expected MNK(3, 3, 3) state with cells in {0, 1, 2}")
    board = [(0, 1, -1)[c] for c in state]
    player = 1 if state.count(1) == state.count(2) else -1
    return encode_tictactoe_planes(board, player, recent_moves=recent_moves)


def parse_v13_request(
    frame: bytes,
    expected_lane_id: int = LANE_ID_TICTACTOE,
    plane_floats: int = TICTACTOE_PLANE_FLOATS,
) -> tuple[int, int, int, int, int, list[dict[str, Any]]]:
    """Parse one ``QZ173B01`` binary request frame."""
    if len(frame) < V13_HDR_SIZE:
        raise ValueError("truncated QZ173B01 header")
    magic, total_bytes, cmd, lane_id, n_items, wdig, conn_epoch, call_seq, deadline_ns = (
        struct.unpack_from(V13_HDR_FMT, frame, 0)
    )
    if magic != V13_REQ_MAGIC or total_bytes != len(frame):
        raise ValueError("bad QZ173B01 header")
    if cmd == 2:
        return int(cmd), int(wdig), int(conn_epoch), int(call_seq), int(deadline_ns), []
    if lane_id != expected_lane_id:
        raise ValueError(f"lane_id mismatch: got {lane_id} expected {expected_lane_id}")
    off = V13_HDR_SIZE
    items: list[dict[str, Any]] = []
    for _ in range(n_items):
        if off + 16 > total_bytes:
            raise ValueError("truncated QZ173B01 item header")
        player, _pad, ply, n_actions, p_len, l_len = struct.unpack_from("<bBHIII", frame, off)
        off += 16
        if p_len != plane_floats:
            raise ValueError(f"planes length mismatch: {p_len} != {plane_floats}")
        l_bytes = 4 * l_len
        p_bytes = 4 * p_len
        if off + l_bytes + p_bytes > total_bytes:
            raise ValueError("truncated QZ173B01 item body")
        legal = list(struct.unpack_from(f"<{l_len}I", frame, off))
        off += l_bytes
        planes = np.frombuffer(frame, dtype="<f4", count=p_len, offset=off).copy()
        off += p_bytes
        items.append(
            {
                "player": int(player),
                "ply": int(ply),
                "n_actions": int(n_actions),
                "legal": legal,
                "planes": planes,
            }
        )
    if off != total_bytes:
        raise ValueError("trailing bytes in QZ173B01 request")
    return int(cmd), int(wdig), int(conn_epoch), int(call_seq), int(deadline_ns), items


def encode_v13_request(
    *,
    lane_id: int = LANE_ID_TICTACTOE,
    weights_digest: int,
    conn_epoch: int,
    call_seq: int,
    deadline_mono_ns: int = 0,
    items: list[dict[str, Any]] | None = None,
    cmd: int = 1,
) -> bytes:
    """Encode one ``QZ173B01`` binary request frame."""
    body = bytearray()
    seq_items = [] if cmd == 2 else (items or [])
    for it in seq_items:
        leg = [int(a) for a in it["legal"]]
        planes = np.ascontiguousarray(it["planes"], dtype="<f4")
        body.extend(
            struct.pack(
                "<bBHIII",
                int(it["player"]),
                0,
                int(it.get("ply", 0)),
                int(it.get("n_actions", TICTACTOE_SIZE)),
                int(planes.size),
                len(leg),
            )
        )
        if leg:
            body.extend(struct.pack(f"<{len(leg)}I", *leg))
        body.extend(planes.tobytes())
    total_bytes = V13_HDR_SIZE + len(body)
    hdr = struct.pack(
        V13_HDR_FMT,
        V13_REQ_MAGIC,
        total_bytes,
        int(cmd),
        int(lane_id),
        len(seq_items),
        int(weights_digest),
        int(conn_epoch),
        int(call_seq),
        int(deadline_mono_ns),
    )
    return hdr + bytes(body)


def encode_v13_response(
    weights_key: int,
    conn_epoch: int,
    call_seq: int,
    order_hash: int,
    items: list[dict[str, Any]],
    rows: list[tuple[float, np.ndarray]],
    timings_ns: list[int],
    *,
    skipped_expired: bool = False,
) -> bytes:
    """Encode one ``QZ173R01`` binary response frame with 5x u64 timing trailer."""
    body = bytearray()
    if not skipped_expired:
        it_rows = iter(rows)
        for it in items:
            n_leg = len(it["legal"])
            if n_leg == 0:
                body.extend(struct.pack("<If", 0, 0.0))
                continue
            val, probs = next(it_rows)
            arr = np.asarray(probs, dtype="<f4")
            if arr.size != n_leg:
                raise ValueError(f"policy length mismatch: {arr.size} != {n_leg}")
            body.extend(struct.pack("<If", n_leg, float(val)))
            body.extend(arr.tobytes())
    status = 1 | (2 if skipped_expired else 0)
    body.extend(struct.pack("<5Q", *(max(0, int(x)) for x in timings_ns[:5])))
    total_bytes = V13_HDR_SIZE + len(body)
    hdr = struct.pack(
        V13_RESP_HDR_FMT,
        V13_RESP_MAGIC,
        total_bytes,
        status,
        0 if skipped_expired else len(items),
        int(weights_key),
        int(conn_epoch),
        int(call_seq),
        int(order_hash),
    )
    return hdr + bytes(body)


def parse_v13_response(frame: bytes) -> dict[str, Any]:
    """Parse one ``QZ173R01`` binary response frame."""
    if len(frame) < V13_HDR_SIZE:
        raise ValueError("truncated QZ173R01 header")
    magic, total_bytes, status, n_items, wdig, conn_epoch, call_seq, order_hash = (
        struct.unpack_from(V13_RESP_HDR_FMT, frame, 0)
    )
    if magic != V13_RESP_MAGIC or total_bytes != len(frame):
        raise ValueError("bad QZ173R01 header")
    expired_skipped = bool(status & 2)
    has_timings = bool(status & 1)
    if expired_skipped and n_items != 0:
        raise ValueError("QZ173R01 expired_skipped with non-zero n_items")
    off = V13_HDR_SIZE
    items: list[tuple[float, np.ndarray]] = []
    for _ in range(n_items):
        if off + 8 > total_bytes:
            raise ValueError("truncated QZ173R01 item header")
        n_leg, val = struct.unpack_from("<If", frame, off)
        off += 8
        p_bytes = 4 * n_leg
        if off + p_bytes > total_bytes:
            raise ValueError("truncated QZ173R01 policy payload")
        probs = np.frombuffer(frame, dtype="<f4", count=n_leg, offset=off).copy()
        off += p_bytes
        items.append((float(val), probs))
    timings_ns = [0, 0, 0, 0, 0]
    if has_timings:
        if off + 40 != total_bytes:
            raise ValueError("QZ173R01 timing trailer mismatch")
        timings_ns = list(struct.unpack_from("<5Q", frame, off))
        off += 40
    if off != total_bytes:
        raise ValueError("trailing bytes in QZ173R01 response")
    return {
        "weights_digest": int(wdig),
        "conn_epoch": int(conn_epoch),
        "call_seq": int(call_seq),
        "input_order_hash": int(order_hash),
        "status": int(status),
        "expired_skipped": expired_skipped,
        "items": items,
        "timings_ns": timings_ns,
    }


def _require_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def configure_deterministic_runtime(seed: int, *, use_cuda: bool = False) -> None:
    """Configure deterministic PyTorch/NumPy execution with TF32 disabled."""
    torch, _, _ = _require_torch()
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if use_cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)


def build_clipr_quartz_net(cfg: dict[str, Any] | None = None):
    """Build a compact relational-pattern ResNet for QUARTZ 17x3x3 tictactoe planes."""
    torch, nn, F = _require_torch()
    spec = dict(DEFAULT_ARCH_CFG)
    if cfg:
        spec.update(cfg)
    in_ch = int(spec["in_channels"])
    width = int(spec["width"])
    blocks = int(spec["blocks"])
    gn_groups = int(spec["gn_groups"])
    n_actions = int(spec["n_actions"])
    val_hidden = int(spec["value_hidden"])

    class _RelationalLineBlock(nn.Module):
        def __init__(self, ch: int, groups: int):
            super().__init__()
            self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.gn1 = nn.GroupNorm(groups, ch)
            self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
            self.gn2 = nn.GroupNorm(groups, ch)
            self.rel_proj = nn.Conv2d(ch * 4, ch, kernel_size=1, bias=True)
            self.rel_gate = nn.Conv2d(ch, ch, kernel_size=1, bias=True)

            # Fixed binary masks for the two 3x3 diagonals (deterministic, zero scatter).
            main_d = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3)
            anti_d = torch.flip(torch.eye(3, dtype=torch.float32), dims=[1]).view(1, 1, 3, 3)
            self.register_buffer("main_diag", main_d, persistent=False)
            self.register_buffer("anti_diag", anti_d, persistent=False)

        def forward(self, x):
            h = F.gelu(self.gn1(self.conv1(x)))
            h = self.gn2(self.conv2(h))
            row_mean = h.mean(dim=3, keepdim=True).expand_as(h)
            col_mean = h.mean(dim=2, keepdim=True).expand_as(h)
            d1_mean = (h * self.main_diag).sum(dim=(2, 3), keepdim=True) / 3.0
            d2_mean = (h * self.anti_diag).sum(dim=(2, 3), keepdim=True) / 3.0
            d1_ctx = d1_mean * self.main_diag
            d2_ctx = d2_mean * self.anti_diag
            rel = self.rel_proj(torch.cat((row_mean, col_mean, d1_ctx, d2_ctx), dim=1))
            gate = torch.sigmoid(self.rel_gate(h))
            return F.gelu(x + h + gate * rel)

    class CliprQuartzPatternNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.arch_cfg = spec
            self.stem_conv = nn.Conv2d(in_ch, width, kernel_size=3, padding=1, bias=False)
            self.stem_gn = nn.GroupNorm(gn_groups, width)
            self.blocks = nn.ModuleList(
                [_RelationalLineBlock(width, gn_groups) for _ in range(blocks)]
            )
            self.pol_conv = nn.Conv2d(width, 4, kernel_size=1, bias=True)
            self.pol_fc = nn.Linear(4 * n_actions, n_actions)
            self.val_conv = nn.Conv2d(width, 4, kernel_size=1, bias=True)
            self.val_fc1 = nn.Linear(4 * n_actions, val_hidden)
            self.val_fc2 = nn.Linear(val_hidden, 1)

        def forward(self, x):
            h = F.gelu(self.stem_gn(self.stem_conv(x)))
            for blk in self.blocks:
                h = blk(h)
            p = F.gelu(self.pol_conv(h)).flatten(1)
            logits = self.pol_fc(p)
            v = F.gelu(self.val_conv(h)).flatten(1)
            v = F.gelu(self.val_fc1(v))
            value = torch.tanh(self.val_fc2(v)).squeeze(-1)
            return logits, value

    return CliprQuartzPatternNet()


def save_canonical_weights(
    path: str | os.PathLike[str],
    state_dict: dict[str, Any],
    metadata: dict[str, Any],
) -> tuple[str, int]:
    """Save float32 tensors in canonical timestamp-free ``CLPRW01`` binary format.

    Returns ``(weights_sha256, weights_digest)``.
    """
    ordered_names = sorted(state_dict.keys())
    manifest_tensors = []
    chunks = []
    offset = 0
    for name in ordered_names:
        t = state_dict[name]
        arr = np.ascontiguousarray(t.detach().to("cpu").numpy(), dtype="<f4")
        raw = arr.tobytes()
        manifest_tensors.append(
            {
                "name": str(name),
                "shape": [int(s) for s in arr.shape],
                "dtype": "float32",
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        chunks.append(raw)
        offset += len(raw)
    manifest = {
        "format": "CLPRW01",
        "metadata": metadata,
        "tensors": manifest_tensors,
        "total_bytes": offset,
    }
    hdr = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as fh:
        fh.write(CLPRW_MAGIC)
        fh.write(hdr)
        for chunk in chunks:
            fh.write(chunk)
    os.replace(tmp_path, out_path)
    sha = sha256_file(out_path)
    return sha, weights_digest_from_sha256(sha)


def load_canonical_weights(path: str | os.PathLike[str]) -> tuple[dict[str, Any], dict[str, Any], str, int]:
    """Load canonical ``CLPRW01`` weights and return ``(state_dict, metadata, sha256, digest)``."""
    torch, _, _ = _require_torch()
    p = Path(path)
    data = p.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if not data.startswith(CLPRW_MAGIC):
        raise ContractError(f"not a CLPRW01 weight file: {p}")
    rest = data[len(CLPRW_MAGIC) :]
    nl = rest.find(b"\n")
    if nl <= 0:
        raise ContractError(f"corrupt CLPRW01 header: {p}")
    manifest = json.loads(rest[:nl].decode("utf-8"))
    payload = rest[nl + 1 :]
    if len(payload) != int(manifest["total_bytes"]):
        raise ContractError(f"CLPRW01 payload length mismatch: {p}")
    state_dict: dict[str, Any] = {}
    for entry in manifest["tensors"]:
        off = int(entry["offset"])
        nbytes = int(entry["nbytes"])
        shape = tuple(int(s) for s in entry["shape"])
        arr = np.frombuffer(payload, dtype="<f4", count=nbytes // 4, offset=off).reshape(shape).copy()
        state_dict[str(entry["name"])] = torch.from_numpy(arr)
    return state_dict, dict(manifest["metadata"]), sha, weights_digest_from_sha256(sha)


def generate_legal_selfplay_targets(
    *,
    seed: int,
    n_games: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate legal tictactoe self-play diagnostic targets (never minimax oracle).

    Uses seeded uniform-legal random play trajectories with one-hot played action
    targets (policy) and delayed terminal game outcomes from the mover's view (value).
    """
    game = MNK(3, 3, 3)
    rng = np.random.default_rng(int(seed))
    planes_list: list[np.ndarray] = []
    legal_list: list[np.ndarray] = []
    policy_list: list[np.ndarray] = []
    value_list: list[float] = []
    for _ in range(int(n_games)):
        state = game.initial()
        recent: list[int] = []
        traj: list[tuple[np.ndarray, np.ndarray, int, int]] = []
        while True:
            out = game.outcome(state)
            if out is not None:
                # out is outcome for player to move at terminal state.
                term_mover = game.mover(state)
                for pl, leg, act, mv_player in traj:
                    z = float(out) if mv_player == term_mover else -float(out)
                    target_p = np.zeros(TICTACTOE_SIZE, dtype="<f4")
                    target_p[act] = 1.0
                    planes_list.append(pl)
                    legal_list.append(leg)
                    policy_list.append(target_p)
                    value_list.append(z)
                break
            leg = game.legal(state).astype(bool)
            idxs = np.flatnonzero(leg)
            act = int(idxs[int(rng.integers(0, len(idxs)))])
            pl = encode_mnk_tictactoe_planes(state, recent_moves=recent)
            traj.append((pl, leg, act, game.mover(state)))
            recent.append(act)
            state = game.play(state, act)
    return (
        np.stack(planes_list, axis=0).astype("<f4"),
        np.stack(legal_list, axis=0).astype(bool),
        np.stack(policy_list, axis=0).astype("<f4"),
        np.asarray(value_list, dtype="<f4"),
    )


def train_clipr_quartz_weights(
    out_path: str | os.PathLike[str],
    *,
    seed: int = 26030101,
    n_games: int = 64,
    epochs: int = 4,
    batch_size: int = 64,
    lr: float = 2e-3,
    train_device: str = "cpu",
    arch_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministically train ``CliprQuartzPatternNet`` on legal self-play targets.

    Training defaults to deterministic CPU FP32 so the canonical ``CLPRW01`` file
    is byte-reproducible across rebuilds in under 3 seconds. The exact saved
    weights are then loaded onto both the CPU reference and the CUDA GPU worker.
    """
    torch, _, F = _require_torch()
    t0 = time.monotonic_ns()
    use_cuda = train_device.startswith("cuda")
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for training but unavailable")
    configure_deterministic_runtime(seed, use_cuda=use_cuda)
    device = torch.device(train_device)
    cfg = dict(DEFAULT_ARCH_CFG)
    if arch_cfg:
        cfg.update(arch_cfg)
    planes, legal, pol_tgt, val_tgt = generate_legal_selfplay_targets(seed=seed, n_games=n_games)
    n_samples = int(planes.shape[0])
    x_all = torch.from_numpy(planes.reshape(n_samples, TICTACTOE_CHANNELS, 3, 3)).to(device)
    l_all = torch.from_numpy(legal).to(device)
    p_all = torch.from_numpy(pol_tgt).to(device)
    v_all = torch.from_numpy(val_tgt).to(device)

    model = build_clipr_quartz_net(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=1e-4)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
    epoch_losses: list[float] = []
    model.train()
    for _ in range(int(epochs)):
        perm = torch.randperm(n_samples, generator=gen).to(device)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            xb, lb, pb, vb = x_all[idx], l_all[idx], p_all[idx], v_all[idx]
            logits, val = model(xb)
            masked_logits = logits.masked_fill(~lb, -1e9)
            log_p = F.log_softmax(masked_logits, dim=-1)
            pol_loss = -(pb * log_p).sum(dim=-1).mean()
            val_loss = F.mse_loss(val, vb)
            loss = pol_loss + val_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu().item())
            n_batches += 1
        epoch_losses.append(round(total_loss / max(1, n_batches), 6))
    if use_cuda:
        torch.cuda.synchronize()
    elapsed_ms = (time.monotonic_ns() - t0) / 1e6
    param_count = int(sum(p.numel() for p in model.parameters()))
    recipe = {
        "seed": int(seed),
        "n_games": int(n_games),
        "n_positions": n_samples,
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "optimizer": "AdamW(weight_decay=1e-4)",
        "train_device": str(train_device),
        "target_source": "legal_selfplay_rollout_diagnostic_targets",
        "minimax_used": False,
        "quartz_gen2_used": False,
        "arch_cfg": cfg,
        "param_count": param_count,
    }
    sha, wdig = save_canonical_weights(out_path, model.state_dict(), recipe)
    return {
        **recipe,
        "weights_sha256": sha,
        "weights_digest": int(wdig),
        "weight_file_bytes": int(Path(out_path).stat().st_size),
        "tensor_count": len(model.state_dict()),
        "epoch_losses": epoch_losses,
        "final_loss": epoch_losses[-1] if epoch_losses else None,
        "train_elapsed_ms": round(elapsed_ms, 3),
    }


def _masked_probs_np_rows(
    logits_row: np.ndarray,
    legal_indices: list[int],
) -> np.ndarray:
    """Stable float32 masked softmax over the listed legal indices."""
    arr = np.asarray([logits_row[int(a)] for a in legal_indices], dtype=np.float64)
    arr = arr - np.max(arr)
    ex = np.exp(arr)
    probs = ex / np.sum(ex)
    return probs.astype("<f4")


def eval_reference_cpu(
    weights_path: str | os.PathLike[str],
    items: list[dict[str, Any]],
) -> tuple[list[tuple[float, np.ndarray]], dict[str, Any]]:
    """Evaluate legal tictactoe items on deterministic CPU FP32 reference model."""
    torch, _, F = _require_torch()
    configure_deterministic_runtime(26030199, use_cuda=False)
    state_dict, meta, sha, wdig = load_canonical_weights(weights_path)
    model = build_clipr_quartz_net(meta.get("arch_cfg"))
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    hook_calls = 0

    def _hook(_mod, _inp, _out):
        nonlocal hook_calls
        hook_calls += 1

    handle = model.register_forward_hook(_hook)
    try:
        rows: list[tuple[float, np.ndarray]] = []
        nonempty = [it for it in items if len(it["legal"]) > 0]
        if nonempty:
            x_np = np.stack(
                [np.asarray(it["planes"], dtype="<f4").reshape(TICTACTOE_CHANNELS, 3, 3) for it in nonempty],
                axis=0,
            )
            leg_mask = np.zeros((len(nonempty), TICTACTOE_SIZE), dtype=bool)
            for i, it in enumerate(nonempty):
                for a in it["legal"]:
                    leg_mask[i, int(a)] = True
            with torch.inference_mode():
                x_t = torch.from_numpy(x_np)
                m_t = torch.from_numpy(leg_mask)
                logits, values = model(x_t)
                masked = logits.masked_fill(~m_t, -1e9)
                probs = F.softmax(masked, dim=-1).numpy()
                vals = values.numpy()
            for i, it in enumerate(nonempty):
                p_leg = np.asarray([probs[i, int(a)] for a in it["legal"]], dtype="<f4")
                rows.append((float(vals[i]), p_leg))
    finally:
        handle.remove()
    return rows, {
        "weights_sha256": sha,
        "weights_digest": int(wdig),
        "hook_calls": hook_calls,
        "device": "cpu",
    }


class QuartzGpuWorker:
    """Persistent non-blocking AF_UNIX QZ173 worker backed by a CLIPR PyTorch model."""

    def __init__(
        self,
        weights_path: str | os.PathLike[str],
        *,
        sock_path: str | os.PathLike[str] | None = None,
        device: str = "cuda:0",
        fast_forward: bool = False,
        allow_hot_swap: bool = False,
        inject_delay_ms: float = 0.0,
        record_timings: bool = True,
        timings_cap: int = 2048,
        seed: int = 26030111,
    ):
        torch, _, F = _require_torch()
        self._torch = torch
        self._F = F
        self.device_str = str(device)
        use_cuda = self.device_str.startswith("cuda")
        if use_cuda and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for QuartzGpuWorker but unavailable")
        configure_deterministic_runtime(seed, use_cuda=use_cuda)
        self.device = torch.device(self.device_str)
        self.use_cuda = use_cuda
        self.fast_forward = bool(fast_forward)
        self.allow_hot_swap = bool(allow_hot_swap)
        self.inject_delay_ms = float(inject_delay_ms)
        self.record_timings = bool(record_timings)

        self.sock_path = (
            make_short_sock_path("g03")
            if sock_path is None
            else validate_unix_sock_path(sock_path)
        )
        self.weights_path = str(Path(weights_path))
        state_dict, meta, sha, wdig = load_canonical_weights(self.weights_path)
        self._arch_cfg = dict(meta.get("arch_cfg") or DEFAULT_ARCH_CFG)
        self.weights_sha256 = sha
        self.weights_digest = int(wdig)
        self.swap_generation = 0

        self._state_lock = threading.Lock()
        self._model = build_clipr_quartz_net(self._arch_cfg).to(self.device)
        self._model.load_state_dict(state_dict, strict=True)
        self._model.eval()
        # Warm up CUDA kernels before attaching the live RPC forward hook so
        # lazy cuDNN initialization does not stall the first timed request or
        # inflate live_forward_hook_calls.
        if self.use_cuda:
            with torch.inference_mode():
                for _wb in (1, 4, 8, 10, 16):
                    _wx = torch.zeros((_wb, TICTACTOE_CHANNELS, 3, 3), dtype=torch.float32, device=self.device)
                    _wm = torch.ones((_wb, TICTACTOE_SIZE), dtype=torch.bool, device=self.device)
                    _wl, _wv = self._model(_wx)
                    _wp = F.softmax(_wl.masked_fill(~_wm, -1e9), dim=-1)
                    _wk = torch.cat((_wv.unsqueeze(1), _wp), dim=1)
                    if not self.fast_forward:
                        _ = bool(torch.isfinite(_wv).all().item())
                        _ = bool(torch.isfinite(_wp).all().item())
                        _ = bool(((_wp.sum(dim=1) - 1.0).abs() <= 1e-2).all().item())
                    _ = _wk.to("cpu").numpy()
            torch.cuda.synchronize()
        self._hook_handle = self._model.register_forward_hook(self._on_forward_hook)

        # Live RPC & forward-hook telemetry (distinguishes GPU work from server cache hits).
        self.live_rpc_calls = 0
        self.live_gpu_forwards = 0
        self.live_forward_hook_calls = 0
        self.live_items_evaluated = 0
        self.expired_skips = 0
        self.sync_calls_total = 0
        self.batch_sizes: list[int] = []
        self.timings: deque[dict[str, Any]] = deque(maxlen=int(timings_cap))

        # Bind Unix socket cleanly before starting loop.
        if os.path.exists(self.sock_path):
            raise FileExistsError(f"socket path already exists: {self.sock_path}")
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.sock_path)
        self._server.listen(16)
        self._server.setblocking(False)
        self._mux = selectors.DefaultSelector()
        self._mux.register(self._server, selectors.EVENT_READ, "listen")
        self._wake_r, self._wake_w = os.pipe()
        os.set_blocking(self._wake_r, False)
        os.set_blocking(self._wake_w, False)
        self._mux.register(self._wake_r, selectors.EVENT_READ, "wake")
        self._peers: dict[socket.socket, dict[str, Any]] = {}
        self._conn_epoch_seq = 0
        self._stop = threading.Event()
        self._drop_all_peers = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _on_forward_hook(self, _mod, _inp, _out) -> None:
        self.live_forward_hook_calls += 1

    def __enter__(self) -> QuartzGpuWorker:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        """Return a snapshot of live RPC counters and forward-hook telemetry."""
        with self._state_lock:
            return {
                "weights_sha256": self.weights_sha256,
                "weights_digest": int(self.weights_digest),
                "device": self.device_str,
                "fast_forward": self.fast_forward,
                "swap_generation": self.swap_generation,
                "live_rpc_calls": self.live_rpc_calls,
                "live_gpu_forwards": self.live_gpu_forwards,
                "live_forward_hook_calls": self.live_forward_hook_calls,
                "live_items_evaluated": self.live_items_evaluated,
                "expired_skips": self.expired_skips,
                "sync_calls_total": self.sync_calls_total,
                "batch_sizes_count": len(self.batch_sizes),
                "batch_sizes_sample": list(self.batch_sizes[-32:]),
                "timings_count": len(self.timings),
            }

    def attempt_hot_swap(self, new_weights_path: str | os.PathLike[str]) -> dict[str, Any]:
        """Attempt an unsolicited live weight swap; refused unless ``allow_hot_swap=True``."""
        if not self.allow_hot_swap:
            raise RuntimeError("hot weight swap refused without explicit reconfigure")
        return self.reconfigure_weights(new_weights_path)

    def reconfigure_weights(self, new_weights_path: str | os.PathLike[str]) -> dict[str, Any]:
        """Atomically swap weights, bump generation, and disconnect stale peers."""
        new_path = str(Path(new_weights_path))
        state_dict, meta, sha, wdig = load_canonical_weights(new_path)
        new_cfg = dict(meta.get("arch_cfg") or DEFAULT_ARCH_CFG)
        if new_cfg != self._arch_cfg:
            raise ContractError("reconfigure_weights architecture mismatch")
        with self._state_lock:
            self._model.load_state_dict(state_dict, strict=True)
            self._model.eval()
            self.weights_path = new_path
            self.weights_sha256 = sha
            self.weights_digest = int(wdig)
            self.swap_generation += 1
            self._drop_all_peers = True
            gen = self.swap_generation
        self._wake()
        # Give event loop a brief turn to close stale peer sockets.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            with self._state_lock:
                if not self._drop_all_peers:
                    break
            time.sleep(0.002)
        return {
            "weights_sha256": sha,
            "weights_digest": int(wdig),
            "swap_generation": gen,
        }

    def set_inject_delay_ms(self, delay_ms: float) -> None:
        with self._state_lock:
            self.inject_delay_ms = max(0.0, float(delay_ms))

    def _wake(self) -> None:
        try:
            os.write(self._wake_w, b"x")
        except OSError:
            pass

    def _drop_peer(self, peer: socket.socket) -> None:
        self._peers.pop(peer, None)
        try:
            self._mux.unregister(peer)
        except Exception:
            pass
        try:
            peer.close()
        except OSError:
            pass

    def _flush_tx(self, peer: socket.socket) -> None:
        st = self._peers.get(peer)
        if st is None:
            return
        while st["tx"]:
            try:
                n = peer.send(st["tx"])
            except BlockingIOError:
                break
            except OSError:
                self._drop_peer(peer)
                return
            if n <= 0:
                self._drop_peer(peer)
                return
            del st["tx"][:n]
        want = selectors.EVENT_READ | (selectors.EVENT_WRITE if st["tx"] else 0)
        if st["events"] != want:
            st["events"] = want
            try:
                self._mux.modify(peer, want, st)
            except Exception:
                self._drop_peer(peer)

    def _queue_send(self, peer: socket.socket, data: bytes) -> None:
        st = self._peers.get(peer)
        if st is None:
            return
        if len(st["tx"]) + len(data) > MAX_TX_BUF_BYTES:
            self._drop_peer(peer)
            return
        st["tx"].extend(data)
        self._flush_tx(peer)

    def _try_extract(self, st: dict[str, Any]) -> bytes | None:
        buf = st["buf"]
        if len(buf) < 12:
            return None
        magic = bytes(buf[:8])
        if magic != V13_REQ_MAGIC:
            raise ValueError(f"unsupported frame magic {magic!r}")
        total = struct.unpack_from("<I", buf, 8)[0]
        if total < V13_HDR_SIZE or total > MAX_FRAME_BYTES:
            raise ValueError(f"invalid QZ173B01 length {total}")
        if len(buf) < total:
            return None
        frame = bytes(buf[:total])
        del buf[:total]
        return frame

    def _run_batch(
        self,
        rows: list[dict[str, Any]],
    ) -> tuple[list[tuple[float, np.ndarray]], int, int, float, float, float, int]:
        """Run one micro-batch forward pass on the configured device.

        Returns ``(outputs, pack_ns, gpu_ns, h2d_ms, fwd_ms, d2h_ms, sync_calls)``.
        """
        if not rows:
            return [], 0, 0, 0.0, 0.0, 0.0, 0
        torch = self._torch
        F = self._F
        t_pack0 = time.monotonic_ns()
        b = len(rows)
        x_np = np.empty((b, TICTACTOE_CHANNELS, 3, 3), dtype="<f4")
        leg_mask = np.zeros((b, TICTACTOE_SIZE), dtype=bool)
        for i, it in enumerate(rows):
            x_np[i] = np.asarray(it["planes"], dtype="<f4").reshape(TICTACTOE_CHANNELS, 3, 3)
            for a in it["legal"]:
                leg_mask[i, int(a)] = True
        t_pack1 = time.monotonic_ns()

        sync_calls = 0
        h2d_ms = 0.0
        fwd_ms = 0.0
        d2h_ms = 0.0
        t_gpu0 = time.monotonic_ns()
        use_events = self.use_cuda and self.record_timings

        with self._state_lock:
            model = self._model
            with torch.inference_mode():
                if use_events:
                    ev_h0 = torch.cuda.Event(enable_timing=True)
                    ev_h1 = torch.cuda.Event(enable_timing=True)
                    ev_f1 = torch.cuda.Event(enable_timing=True)
                    ev_d1 = torch.cuda.Event(enable_timing=True)
                    ev_h0.record()
                x_t = torch.from_numpy(x_np).to(self.device)
                m_t = torch.from_numpy(leg_mask).to(self.device)
                if use_events:
                    ev_h1.record()
                logits, values = model(x_t)
                masked = logits.masked_fill(~m_t, -1e9)
                probs = F.softmax(masked, dim=-1)
                packed = torch.cat((values.unsqueeze(1), probs), dim=1)
                if use_events:
                    ev_f1.record()
                if not self.fast_forward:
                    # Strict path performs explicit device-side checks (extra GPU->CPU syncs).
                    if not bool(torch.isfinite(values).all().item()):
                        raise ValueError("non-finite value output")
                    sync_calls += 1
                    if not bool(torch.isfinite(probs).all().item()):
                        raise ValueError("non-finite policy output")
                    sync_calls += 1
                    if not bool(((probs.sum(dim=1) - 1.0).abs() <= 1e-2).all().item()):
                        raise ValueError("policy probabilities do not sum to 1")
                    sync_calls += 1
                out_cpu = packed.to("cpu").numpy()
                sync_calls += 1  # single packed D2H transfer
                if use_events:
                    ev_d1.record()
                    torch.cuda.synchronize()
                    h2d_ms = float(ev_h0.elapsed_time(ev_h1))
                    fwd_ms = float(ev_h1.elapsed_time(ev_f1))
                    d2h_ms = float(ev_f1.elapsed_time(ev_d1))
            self.live_gpu_forwards += 1
            self.live_items_evaluated += b
            self.sync_calls_total += sync_calls
        t_gpu1 = time.monotonic_ns()

        if self.fast_forward:
            # Host-side cheap check after the single packed D2H copy (zero extra GPU syncs).
            if not np.all(np.isfinite(out_cpu)):
                raise ValueError("non-finite packed GPU output")

        outputs: list[tuple[float, np.ndarray]] = []
        for i, it in enumerate(rows):
            val = float(out_cpu[i, 0])
            p_row = out_cpu[i, 1:]
            p_leg = np.asarray([p_row[int(a)] for a in it["legal"]], dtype="<f4")
            outputs.append((val, p_leg))
        return outputs, t_pack1 - t_pack0, t_gpu1 - t_gpu0, h2d_ms, fwd_ms, d2h_ms, sync_calls

    def _loop(self) -> None:
        pending: list[tuple[socket.socket, bytes, int, int, int]] = []
        while not self._stop.is_set():
            with self._state_lock:
                drop_now = self._drop_all_peers
                if drop_now:
                    self._drop_all_peers = False
            if drop_now:
                for p in list(self._peers):
                    self._drop_peer(p)
                pending.clear()

            timeout = 0.25 if not pending else 0.0
            for key, mask in self._mux.select(timeout):
                tag = key.data
                if tag == "wake":
                    try:
                        os.read(self._wake_r, 64)
                    except OSError:
                        pass
                    continue
                if tag == "listen":
                    try:
                        conn, _ = self._server.accept()
                        conn.setblocking(False)
                        with self._state_lock:
                            self._conn_epoch_seq += 1
                            epoch = self._conn_epoch_seq
                            wdig = self.weights_digest
                            wsha = self.weights_sha256
                        hello = (
                            json.dumps(
                                {
                                    "weights_digest": wdig,
                                    "weights_sha256": wsha,
                                    "protocol": "QZ173",
                                    "conn_epoch": epoch,
                                },
                                separators=(",", ":"),
                            )
                            + "\n"
                        ).encode("utf-8")
                        st = {
                            "buf": bytearray(),
                            "tx": bytearray(),
                            "t0": None,
                            "epoch": epoch,
                            "events": selectors.EVENT_READ,
                        }
                        self._peers[conn] = st
                        self._mux.register(conn, selectors.EVENT_READ, st)
                        self._queue_send(conn, hello)
                    except OSError:
                        pass
                    continue
                peer = key.fileobj
                st = tag
                if mask & selectors.EVENT_WRITE:
                    self._flush_tx(peer)
                    if peer not in self._peers:
                        continue
                if mask & selectors.EVENT_READ:
                    t_read = time.monotonic_ns()
                    try:
                        chunk = peer.recv(524288)
                    except BlockingIOError:
                        continue
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self._drop_peer(peer)
                        continue
                    if st["t0"] is None:
                        st["t0"] = t_read
                    st["buf"].extend(chunk)
                    try:
                        while True:
                            frame = self._try_extract(st)
                            if frame is None:
                                break
                            t_done = time.monotonic_ns()
                            pending.append((peer, frame, st["t0"], t_done, st["epoch"]))
                            st["t0"] = None if not st["buf"] else t_done
                    except ValueError:
                        self._drop_peer(peer)

            if not pending:
                continue

            with self._state_lock:
                delay_ms = self.inject_delay_ms
                cur_wdig = self.weights_digest
                cur_wsha = self.weights_sha256
            if delay_ms > 0.0:
                time.sleep(delay_ms / 1000.0)

            t_dispatch = time.monotonic_ns()
            batch_reqs = []
            all_rows: list[dict[str, Any]] = []
            for peer, frame, t0_ns, t_recv_ns, epoch in pending:
                if peer not in self._peers:
                    continue
                t_p0 = time.monotonic_ns()
                try:
                    cmd, req_wdig, req_ep, call_seq, deadline_ns, items = parse_v13_request(
                        frame, LANE_ID_TICTACTOE, TICTACTOE_PLANE_FLOATS
                    )
                    if req_ep != epoch:
                        self._drop_peer(peer)
                        continue
                except Exception:
                    self._drop_peer(peer)
                    continue
                t_p1 = time.monotonic_ns()
                if cmd == 2:
                    self._drop_peer(peer)
                    continue
                if req_wdig != cur_wdig:
                    # Stale weights_digest must fail closed.
                    self._drop_peer(peer)
                    continue
                if deadline_ns > 0:
                    min_exec_ns = 650_000 if len(items) > 1 else 350_000
                    if time.monotonic_ns() + min_exec_ns > deadline_ns:
                        with self._state_lock:
                            self.expired_skips += 1
                        order_hash = compute_input_order_hash(items)
                        payload = encode_v13_response(
                            cur_wdig,
                            epoch,
                            call_seq,
                            order_hash,
                            items,
                            [],
                            [t_recv_ns - t0_ns, t_p1 - t_p0, 0, 0, t_dispatch - t_recv_ns],
                            skipped_expired=True,
                        )
                        self._queue_send(peer, payload)
                        continue
                rows = [it for it in items if len(it["legal"]) > 0]
                batch_reqs.append(
                    (peer, items, len(rows), epoch, call_seq, t0_ns, t_recv_ns, t_p1 - t_p0)
                )
                all_rows.extend(rows)
            pending.clear()
            if not batch_reqs:
                continue

            with self._state_lock:
                self.batch_sizes.append(len(all_rows))
                self.live_rpc_calls += len(batch_reqs)
            try:
                vals, pack_ns, gpu_ns, h2d_ms, fwd_ms, d2h_ms, syncs = self._run_batch(all_rows)
            except Exception:
                for peer, *_ in batch_reqs:
                    self._drop_peer(peer)
                continue

            offset = 0
            for peer, items, n_rows, epoch, call_seq, t0_ns, t_recv_ns, parse_ns in batch_reqs:
                if peer not in self._peers:
                    offset += n_rows
                    continue
                t_enc0 = time.monotonic_ns()
                sub = vals[offset : offset + n_rows]
                offset += n_rows
                recv_ns = t_recv_ns - t0_ns
                queue_ns = t_dispatch - t_recv_ns
                pack_total = parse_ns + pack_ns
                order_hash = compute_input_order_hash(items)
                payload = encode_v13_response(
                    cur_wdig,
                    epoch,
                    call_seq,
                    order_hash,
                    items,
                    sub,
                    [recv_ns, pack_total, gpu_ns, 0, queue_ns],
                    skipped_expired=False,
                )
                t_enc1 = time.monotonic_ns()
                payload = payload[:-16] + struct.pack("<Q", max(0, t_enc1 - t_enc0)) + payload[-8:]
                self._queue_send(peer, payload)
                if self.record_timings:
                    with self._state_lock:
                        self.timings.append(
                            {
                                "conn_epoch": epoch,
                                "call_seq": call_seq,
                                "n_items": len(items),
                                "n_rows": n_rows,
                                "batch_total_rows": len(all_rows),
                                "pack_ns": int(pack_total),
                                "gpu_ns": int(gpu_ns),
                                "encode_ns": int(t_enc1 - t_enc0),
                                "queue_ns": int(queue_ns),
                                "h2d_ms": round(h2d_ms, 4),
                                "fwd_ms": round(fwd_ms, 4),
                                "d2h_ms": round(d2h_ms, 4),
                                "sync_calls": int(syncs),
                                "weights_sha256": cur_wsha,
                            }
                        )

    def close(self) -> None:
        self._stop.set()
        self._wake()
        self._thread.join(timeout=3.0)
        for peer in list(self._peers):
            self._drop_peer(peer)
        try:
            self._mux.unregister(self._wake_r)
        except Exception:
            pass
        for fd in (self._wake_r, self._wake_w):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self._mux.unregister(self._server)
        except Exception:
            pass
        try:
            self._server.close()
        except OSError:
            pass
        self._mux.close()
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass
        if self._hook_handle is not None:
            self._hook_handle.remove()
            self._hook_handle = None
        gc.collect()
        if self.use_cuda and self._torch.cuda.is_initialized():
            self._torch.cuda.synchronize()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on AF_UNIX socket")
        buf.extend(chunk)
    return bytes(buf)


def qz173_roundtrip(
    sock_path: str | os.PathLike[str],
    batches: list[list[dict[str, Any]]],
    *,
    timeout_s: float = 5.0,
    deadline_offset_ns: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Send one or more ``QZ173B01`` micro-batches over an AF_UNIX socket.

    Returns ``(hello_obj, responses)`` where each response includes ``rtt_ns``.
    """
    path = validate_unix_sock_path(sock_path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(float(timeout_s))
    try:
        sock.connect(path)
        hello_buf = bytearray()
        while b"\n" not in hello_buf:
            chunk = sock.recv(4096)
            if not chunk:
                raise EOFError("missing QZ173 hello")
            hello_buf.extend(chunk)
        line, _, tail = hello_buf.partition(b"\n")
        hello = json.loads(line.decode("utf-8"))
        wdig = int(hello["weights_digest"])
        epoch = int(hello["conn_epoch"])
        leftover = bytearray(tail)

        def _read_n(n: int) -> bytes:
            while len(leftover) < n:
                ch = sock.recv(65536)
                if not ch:
                    raise EOFError("unexpected EOF reading QZ173R01")
                leftover.extend(ch)
            out = bytes(leftover[:n])
            del leftover[:n]
            return out

        results: list[dict[str, Any]] = []
        for seq, items in enumerate(batches, start=1):
            dl_ns = 0 if deadline_offset_ns is None else time.monotonic_ns() + int(deadline_offset_ns)
            req = encode_v13_request(
                weights_digest=wdig,
                conn_epoch=epoch,
                call_seq=seq,
                deadline_mono_ns=dl_ns,
                items=items,
            )
            t0 = time.monotonic_ns()
            sock.sendall(req)
            hdr = _read_n(V13_HDR_SIZE)
            total = struct.unpack_from("<I", hdr, 8)[0]
            frame = hdr + _read_n(total - V13_HDR_SIZE)
            t1 = time.monotonic_ns()
            parsed = parse_v13_response(frame)
            parsed["rtt_ns"] = t1 - t0
            results.append(parsed)
        # Clean quit frame.
        sock.sendall(
            encode_v13_request(
                weights_digest=wdig,
                conn_epoch=epoch,
                call_seq=len(batches) + 1,
                cmd=2,
            )
        )
        return hello, results
    finally:
        try:
            sock.close()
        except OSError:
            pass


@contextmanager
def paired_quartz_gpu_server(
    binary: str | os.PathLike[str],
    weights_path: str | os.PathLike[str],
    *,
    device: str = "cuda:0",
    fast_forward: bool = False,
    allow_hot_swap: bool = False,
    inject_delay_ms: float = 0.0,
    record_timings: bool = True,
    cwd: str | os.PathLike[str] | None = None,
    timeout: float = 15.0,
):
    """Context manager pairing a live ``QuartzGpuWorker`` and ``QuartzServer``.

    Guarantees both child PID termination and socket cleanup in ``finally``.
    """
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("RAYON_NUM_THREADS", "1")
    env["Q170_CACHE_FAST"] = "1"
    env["QUARTZ173_PROD"] = "1"
    worker = QuartzGpuWorker(
        weights_path,
        device=device,
        fast_forward=fast_forward,
        allow_hot_swap=allow_hot_swap,
        inject_delay_ms=inject_delay_ms,
        record_timings=record_timings,
    )
    server: QuartzServer | None = None
    try:
        server = QuartzServer(binary, env=env, cwd=cwd, timeout=timeout)
        conf = server.configure(
            "tictactoe",
            gpu_spec=f"bin_io_fast_unix:{worker.sock_path}",
            evaluator_path=str(Path(weights_path)),
            require_evaluator=True,
            clear_cache=True,
        )
        yield worker, server, conf
    finally:
        if server is not None:
            server.close()
        worker.close()
