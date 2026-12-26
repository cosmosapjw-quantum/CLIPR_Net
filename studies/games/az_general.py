"""G02 research-only general policy/value self-play study across rules and board sizes.

Uses clipr_net.game_contract (G01 SelfPlayContract, GameMemoKey,
PartitionedGameCache, GuardedGameEvaluator) and clipr_net.games / search.
Leaves default policies.DEFAULT='direct' and DEFAULT_STYLE='mlp' unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as scipy_stats

from clipr_net.cost import EventMeter
from clipr_net.game_contract import (
    ContractRegistry,
    GuardedGameEvaluator,
    PartitionedGameCache,
    SelfPlayContract,
    SelfPlayStepSignal,
    canonical_rng_key,
    weights_digest,
)
from clipr_net.games import MNK, Ring, play_game, solve
from clipr_net.search import Search

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_DIR = REPO_ROOT / "production" / "evidence" / "G02"
LOCK_PATH = EVIDENCE_DIR / "selfplay_lock.json"
ARENA_PATH = EVIDENCE_DIR / "arena.json"
GAMES_XZ_PATH = EVIDENCE_DIR / "games.xz"
CUDA_SLICE_TMP = EVIDENCE_DIR / "_cuda_slice.json"

LOCK_SCHEMA = "clipr-g02-selfplay-lock/1"
ARENA_SCHEMA = "clipr-g02-arena/1"
GAMES_SCHEMA = "clipr-g02-games/1"

TRAIN_SEEDS = (33020101, 33020102, 33020103)
EVAL_SEEDS = (33021101, 33021102, 33021103)
DIAG_SEED = 33029001
EQ_WALL_SEED = 33020101

MODEL_CHANNELS = 24
SELFPLAY_GENERATIONS = 4
SELFPLAY_GAMES_PER_GEN = 20
SELFPLAY_SIMS = 24
SELFPLAY_TEMP_PLIES = 4
SELFPLAY_DIRICHLET_EPS = 0.25
SELFPLAY_DIRICHLET_ALPHA_MNK = 0.30
SELFPLAY_DIRICHLET_ALPHA_RING = 0.40
REPLAY_BUFFER_GENS = 3
TRAIN_EPOCHS_PER_GEN = 8
TRAIN_BATCH_SIZE = 32
TRAIN_LR = 3e-3
TRAIN_WEIGHT_DECAY = 1e-4
C_PUCT = 1.5

FIXED_SIMS_MAIN = 32
FIXED_SIMS_HIGH = 64
PAIRS_MAIN_PER_SEED = 8
PAIRS_HIGH_PER_SEED = 4
PAIRS_DIAG_PER_SEED = 6

EQ_WALL_MOVE_CAP_S = 0.008
EQ_WALL_EST_MOVES_PER_GAME = 10.0
EQ_WALL_CPU_PAIRS = 6
EQ_WALL_CUDA_PAIRS = 4


class BlockedMNK(MNK):
    """MNK board with permanently blocked cells (state value 3)."""

    def __init__(self, rows: int, cols: int, k: int, blocked: tuple[int, ...]) -> None:
        super().__init__(rows, cols, k)
        uniq = tuple(sorted(set(blocked)))
        if any(not (0 <= idx < self.actions) for idx in uniq):
            raise ValueError(f"blocked index out of range for {rows}x{cols}")
        self.blocked = uniq
        blocked_set = set(uniq)
        self._lines = [ln for ln in self._lines if not (set(ln) & blocked_set)]
        if not self._lines:
            raise ValueError("blocked cells remove all winning lines")

    def initial(self) -> tuple[int, ...]:
        cells = [0] * self.actions
        for idx in self.blocked:
            cells[idx] = 3
        return tuple(cells)


@dataclass(frozen=True)
class GameSpec:
    name: str
    rule_id: str
    contract_id: str
    family: str  # "mnk" or "ring"
    split: str  # "in_distribution", "held_out", or "diagnostic_only"
    actions: int
    obs_shape: tuple[int, int, int]
    description: str
    diagnostic_only: bool = False
    promoted_as_strategic_learning: bool = False


GAME_SPECS: tuple[GameSpec, ...] = (
    GameSpec(
        name="mnk_4x4_3",
        rule_id="mnk-4x4-3",
        contract_id="self_play/mnk_4x4_3_v1",
        family="mnk",
        split="in_distribution",
        actions=16,
        obs_shape=(3, 4, 4),
        description="4x4 connect-3 base training board",
    ),
    GameSpec(
        name="ring_6",
        rule_id="ring-6",
        contract_id="self_play/ring_6_v1",
        family="ring",
        split="in_distribution",
        actions=6,
        obs_shape=(3, 1, 6),
        description="6-site piece ring base training rule",
    ),
    GameSpec(
        name="mnk_5x5_4",
        rule_id="mnk-5x5-4",
        contract_id="self_play/mnk_5x5_4_v1",
        family="mnk",
        split="held_out",
        actions=25,
        obs_shape=(3, 5, 5),
        description="5x5 connect-4 held-out board size and k=4 rule",
    ),
    GameSpec(
        name="mnk_4x4_3_blocked",
        rule_id="mnk-4x4-3-blocked",
        contract_id="self_play/mnk_4x4_3_blocked_v1",
        family="mnk",
        split="held_out",
        actions=16,
        obs_shape=(3, 4, 4),
        description="4x4 connect-3 with blocked center cells (5, 10)",
    ),
    GameSpec(
        name="ring_8",
        rule_id="ring-8",
        contract_id="self_play/ring_8_v1",
        family="ring",
        split="held_out",
        actions=8,
        obs_shape=(3, 1, 8),
        description="8-site piece ring held-out board size",
    ),
    GameSpec(
        name="mnk_3x3_3_diagnostic",
        rule_id="mnk-3x3-3",
        contract_id="self_play/mnk_3x3_3_diag_v1",
        family="mnk",
        split="diagnostic_only",
        actions=9,
        obs_shape=(3, 3, 3),
        description="3x3 exact minimax control strictly for diagnostics",
        diagnostic_only=True,
        promoted_as_strategic_learning=False,
    ),
)
SPEC_BY_NAME = {s.name: s for s in GAME_SPECS}
TRAIN_GAME_NAMES = ("mnk_4x4_3", "ring_6")
EVAL_NON_DIAG_NAMES = ("mnk_4x4_3", "ring_6", "mnk_5x5_4", "mnk_4x4_3_blocked", "ring_8")
EQ_WALL_GAME_NAMES = ("mnk_4x4_3", "ring_6", "mnk_5x5_4", "mnk_4x4_3_blocked", "ring_8")


def make_game(name: str) -> MNK | Ring:
    if name == "mnk_4x4_3":
        return MNK(4, 4, 3)
    if name == "ring_6":
        return Ring(6)
    if name == "mnk_5x5_4":
        return MNK(5, 5, 4)
    if name == "mnk_4x4_3_blocked":
        return BlockedMNK(4, 4, 3, blocked=(5, 10))
    if name == "ring_8":
        return Ring(8)
    if name == "mnk_3x3_3_diagnostic":
        return MNK(3, 3, 3)
    raise ValueError(f"unknown game {name!r}")


def build_registry() -> ContractRegistry:
    reg = ContractRegistry()
    for spec in GAME_SPECS:
        reg.register(
            SelfPlayContract(
                contract_id=spec.contract_id,
                rule_id=spec.rule_id,
                actions=spec.actions,
                obs_shape=spec.obs_shape,
                obs_dtype="float32",
                outcome_delay=0,
                value_range=(-1.0, 1.0),
                policy_sum_tol=1e-5,
                history_dependent=False,
            )
        )
    return reg


def _canonical_json_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _collect_seed_ints(obj: Any, key_hit: bool, out: set[int]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            hit = key_hit or ("seed" in kl) or ("pool" in kl)
            _collect_seed_ints(v, hit, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_seed_ints(item, key_hit, out)
    elif key_hit and isinstance(obj, int) and not isinstance(obj, bool):
        out.add(obj)


def audit_seed_disjointness(candidate_seeds: list[int]) -> dict[str, Any]:
    """Scan all prior node records and evidence JSONs for seed collisions."""
    prior_seeds: set[int] = set()
    checked_files: list[str] = []
    scan_paths: list[Path] = []
    scan_paths.extend(sorted((REPO_ROOT / "production" / "nodes").glob("*.json")))
    scan_paths.extend(sorted((REPO_ROOT / "production" / "evidence").glob("*/*.json")))
    for rel in (
        "studies/production/design.json",
        "studies/azlock/summary.json",
        "studies/azreuse/summary.json",
        "studies/azvalue/summary.json",
    ):
        p = REPO_ROOT / rel
        if p.is_file():
            scan_paths.append(p)
    for path in scan_paths:
        rel_str = path.relative_to(REPO_ROOT).as_posix()
        if any(
            rel_str.startswith(f"production/evidence/G0{i}/") or rel_str == f"production/nodes/G0{i}.json"
            for i in range(2, 10)
        ):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        checked_files.append(rel_str)
        _collect_seed_ints(data, False, prior_seeds)

    v1_confirm_range = set(range(9001, 9129))
    g01_known = {1301001, 1301002, 1302016}
    cand_set = set(candidate_seeds)
    collisions = sorted(cand_set & prior_seeds)
    v1_overlap = sorted(cand_set & v1_confirm_range)
    g01_overlap = sorted(cand_set & g01_known)
    if collisions or v1_overlap or g01_overlap:
        raise RuntimeError(
            f"seed collision detected: prior={collisions}, v1={v1_overlap}, g01={g01_overlap}"
        )
    return {
        "ok": True,
        "candidate_seed_count": len(candidate_seeds),
        "unique_candidate_seeds": len(cand_set),
        "all_prior_seed_int_count": len(prior_seeds),
        "checked_file_count": len(checked_files),
        "prior_collisions": collisions,
        "v1_confirm_range_overlap": v1_overlap,
        "g01_overlap": g01_overlap,
        "g02_seed_block": "33020000..33029999",
    }


def build_lock_payload() -> dict[str, Any]:
    all_seeds = sorted(set(TRAIN_SEEDS) | set(EVAL_SEEDS) | {DIAG_SEED})
    disjoint = audit_seed_disjointness(all_seeds)
    registry = build_registry()
    return {
        "schema": LOCK_SCHEMA,
        "node": "G02",
        "default_policy": "direct",
        "default_style": "mlp",
        "research_only": True,
        "seeds": {
            "train_seeds": list(TRAIN_SEEDS),
            "eval_seeds": list(EVAL_SEEDS),
            "diagnostic_seed": DIAG_SEED,
            "equal_wall_seed": EQ_WALL_SEED,
            "all_g02_seeds": all_seeds,
        },
        "seed_disjointness": disjoint,
        "games": [
            {
                "name": s.name,
                "rule_id": s.rule_id,
                "contract_id": s.contract_id,
                "family": s.family,
                "split": s.split,
                "actions": s.actions,
                "obs_shape": list(s.obs_shape),
                "description": s.description,
                "diagnostic_only": s.diagnostic_only,
                "promoted_as_strategic_learning": s.promoted_as_strategic_learning,
            }
            for s in GAME_SPECS
        ],
        "train_games": list(TRAIN_GAME_NAMES),
        "eval_non_diagnostic_games": list(EVAL_NON_DIAG_NAMES),
        "contract_registry": registry.to_dict(),
        "model": {
            "arch": "GeneralAZNet",
            "input_channels": 4,
            "input_channel_meaning": ["plane0", "plane1", "plane2", "rule_family_flag"],
            "channels": MODEL_CHANNELS,
            "residual_blocks": 1,
            "batch_norm": False,
            "policy_head": "conv1x1(C->8)->relu->conv1x1(8->1)->flatten",
            "value_head": "conv1x1(C->8)->relu->[mean,max](16)->fc(16->16)->relu->fc(16->1)->tanh",
            "symmetries": {
                "mnk": "dihedral_d4_8x",
                "ring": "cyclic_shift_6x_no_reflection",
            },
        },
        "selfplay_training": {
            "generations": SELFPLAY_GENERATIONS,
            "games_per_gen_per_rule": SELFPLAY_GAMES_PER_GEN,
            "selfplay_sims": SELFPLAY_SIMS,
            "temp_one_plies": SELFPLAY_TEMP_PLIES,
            "dirichlet_eps": SELFPLAY_DIRICHLET_EPS,
            "dirichlet_alpha_mnk": SELFPLAY_DIRICHLET_ALPHA_MNK,
            "dirichlet_alpha_ring": SELFPLAY_DIRICHLET_ALPHA_RING,
            "replay_buffer_generations": REPLAY_BUFFER_GENS,
            "epochs_per_gen": TRAIN_EPOCHS_PER_GEN,
            "batch_size": TRAIN_BATCH_SIZE,
            "lr": TRAIN_LR,
            "weight_decay": TRAIN_WEIGHT_DECAY,
            "c_puct": C_PUCT,
            "loss_formula": "masked_soft_ce(policy_logits, pi_visits) + mse(tanh(value_logit), z_outcome)",
        },
        "evaluation_separation": {
            "fixed_sims": {
                "device": "cpu",
                "sims_main": FIXED_SIMS_MAIN,
                "sims_high": FIXED_SIMS_HIGH,
                "pairs_main_per_seed": PAIRS_MAIN_PER_SEED,
                "pairs_high_per_seed": PAIRS_HIGH_PER_SEED,
                "pairs_diag_per_seed": PAIRS_DIAG_PER_SEED,
                "pairing": "RQ-24 color-alternating game pairs on identical opening state; unit=pair_score",
                "ci_method": "two-sided 95% Student-t interval over pair scores",
                "opponents": ["random", "heuristic_ab", "uniform_puct"],
                "diagnostic_opponent": "minimax_exact (3x3 diagnostic_only, never promoted)",
                "raw_net_ablation": "az_net_greedy (0 search sims)",
                "calibration_metrics": ["brier", "brier_const_half", "brier_skill", "value_mse", "ece_10bin"],
            },
            "equal_wall_time": {
                "includes_training_cost": True,
                "devices": ["cpu", "cuda_event_meter"],
                "seed": EQ_WALL_SEED,
                "move_cap_az_s": EQ_WALL_MOVE_CAP_S,
                "est_moves_per_game": EQ_WALL_EST_MOVES_PER_GAME,
                "horizon_formula": "t_move_base = t_move_az + T_train_wall_s / (horizon_games * est_moves_per_game)",
                "cpu_pairs_per_game": EQ_WALL_CPU_PAIRS,
                "cuda_pairs_per_game": EQ_WALL_CUDA_PAIRS,
                "games": list(EQ_WALL_GAME_NAMES),
                "cuda_meter": "clipr_net.cost.EventMeter(sync_top_level_entry=True)",
            },
        },
        "honesty_rules": [
            "3x3 exact minimax tic-tac-toe is strictly diagnostic_only and never promoted as strategic learning.",
            "Report memo-on vs memo-off call counts separately from strategic performance.",
            "Report held-out rule/size regressions and equal-wall-time lags verbatim.",
            "Separate fixed-simulation counts from equal-wall-time evaluations including training cost.",
        ],
    }


def write_lock() -> tuple[dict[str, Any], str]:
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_lock_payload()
    raw = _canonical_json_bytes(payload)
    LOCK_PATH.write_bytes(raw)
    return payload, _sha256_bytes(raw)


def load_lock() -> tuple[dict[str, Any], str]:
    raw = LOCK_PATH.read_bytes()
    return json.loads(raw.decode("utf-8")), _sha256_bytes(raw)


def encode_input(game: MNK | Ring, spec: GameSpec, state: tuple[int, ...]) -> np.ndarray:
    enc = game.encode(state)
    flag_val = 0.0 if spec.family == "mnk" else 1.0
    flag = np.full((1, enc.shape[1], enc.shape[2]), flag_val, dtype=np.float32)
    return np.concatenate((enc, flag), axis=0)


def _augment_mnk_d4(x: np.ndarray, pi: np.ndarray, z: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    h, w = x.shape[1], x.shape[2]
    assert h == w
    pi_grid = pi.reshape(h, w)
    out: list[tuple[np.ndarray, np.ndarray, float]] = []
    for k in range(4):
        xk = np.rot90(x, k=k, axes=(1, 2))
        pk = np.rot90(pi_grid, k=k, axes=(0, 1))
        out.append((xk.copy(), pk.reshape(-1).copy(), z))
        out.append((xk[:, :, ::-1].copy(), pk[:, ::-1].reshape(-1).copy(), z))
    return out


def _augment_ring_cyclic(x: np.ndarray, pi: np.ndarray, z: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
    sites = x.shape[2]
    return [
        (np.roll(x, shift=sh, axis=2).copy(), np.roll(pi, shift=sh).copy(), z)
        for sh in range(sites)
    ]


def _make_net(torch_mod: Any, channels: int = MODEL_CHANNELS) -> Any:
    nn = torch_mod.nn

    class GeneralAZNet(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.stem = nn.Conv2d(4, ch, kernel_size=3, padding=1)
            self.res_a = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.res_b = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
            self.pol_a = nn.Conv2d(ch, 8, kernel_size=1)
            self.pol_b = nn.Conv2d(8, 1, kernel_size=1)
            self.val_conv = nn.Conv2d(ch, 8, kernel_size=1)
            self.val_fc1 = nn.Linear(16, 16)
            self.val_fc2 = nn.Linear(16, 1)

        def forward(self, x: Any) -> tuple[Any, Any]:
            h = torch_mod.relu(self.stem(x))
            r = torch_mod.relu(self.res_a(h))
            h = torch_mod.relu(h + self.res_b(r))
            p = self.pol_b(torch_mod.relu(self.pol_a(h))).flatten(1)
            vh = torch_mod.relu(self.val_conv(h))
            vp = torch_mod.cat((vh.mean(dim=(2, 3)), vh.amax(dim=(2, 3))), dim=1)
            v = self.val_fc2(torch_mod.relu(self.val_fc1(vp))).squeeze(1)
            return p, v

    return GeneralAZNet(channels)


def _net_weights_sha(net: Any) -> str:
    return weights_digest({k: v.detach().cpu().numpy() for k, v in net.state_dict().items()})


def _make_raw_net_fn(
    torch_mod: Any,
    game: MNK | Ring,
    spec: GameSpec,
    net: Any,
    device: Any,
    meter: Any | None = None,
    capture_stats: list[tuple[float, float]] | None = None,
    raw_legal_mass_sink: list[float] | None = None,
) -> Any:
    def _eval(state: tuple[int, ...]) -> tuple[np.ndarray, float]:
        legal = game.legal(state)
        arr = encode_input(game, spec, state)
        if meter is not None and device.type == "cuda":
            with meter.phase("infer_h2d", 1, kind="transfer_h2d"):
                x = torch_mod.from_numpy(arr).unsqueeze(0).to(device)
            with meter.phase("infer_net", 1, kind="compute"), torch_mod.no_grad():
                logits_t, val_t = net(x)
            with meter.phase("infer_d2h", 1, kind="transfer_d2h"):
                logits = logits_t[0].double().cpu().numpy()
                val_raw = float(val_t[0].item())
        else:
            x = torch_mod.from_numpy(arr).unsqueeze(0).to(device)
            with torch_mod.no_grad():
                logits_t, val_t = net(x)
            logits = logits_t[0].double().cpu().numpy()
            val_raw = float(val_t[0].item())

        if not np.isfinite(logits).all() or not math.isfinite(val_raw):
            prior = legal.astype(np.float64) / float(legal.sum())
            return prior, 0.0

        if raw_legal_mass_sink is not None:
            shifted = logits - logits.max()
            ex = np.exp(shifted)
            probs_all = ex / ex.sum()
            raw_legal_mass_sink.append(float(probs_all[legal].sum()))

        masked = np.where(legal, logits, -np.inf)
        ex_m = np.exp(masked - masked.max())
        prior = ex_m / ex_m.sum()
        val = math.tanh(val_raw)
        if capture_stats is not None:
            capture_stats.append((float(prior.max()), val))
        return prior, val

    return _eval


def _mnk_heuristic(game: MNK, state: tuple[int, ...]) -> float:
    me = game.mover(state)
    opp = 3 - me
    score = 0.0
    for line in game._lines:
        c_me = 0
        c_opp = 0
        for idx in line:
            cell = state[idx]
            if cell == me:
                c_me += 1
            elif cell == opp:
                c_opp += 1
        if c_me and c_opp:
            continue
        if c_me == game.k - 1:
            score += 6.0
        elif c_opp == game.k - 1:
            score -= 7.0
        elif c_me > 0:
            score += float(c_me * c_me) * 0.4
        elif c_opp > 0:
            score -= float(c_opp * c_opp) * 0.45
    return math.tanh(score / 12.0)


def _ring_heuristic(game: Ring, state: tuple[int, ...]) -> float:
    total = sum(state)
    if total == 0:
        return -1.0
    non_empty = sum(1 for c in state if c > 0)
    # Odd remaining single-piece count loosely correlates with tempo; slight mobility bias.
    return math.tanh(0.25 * (1 if (total % 2 == 1) else -1) + 0.05 * non_empty)


def _alphabeta(game: MNK | Ring, state: tuple[int, ...], depth: int, alpha: float, beta: float, is_mnk: bool) -> float:
    out = game.outcome(state)
    if out is not None:
        return float(out) * (10.0 + float(depth))
    if depth == 0:
        return _mnk_heuristic(game, state) if is_mnk else _ring_heuristic(game, state)
    legal = np.flatnonzero(game.legal(state))
    best = -1e9
    for a_np in legal:
        nxt = game.play(state, int(a_np))
        val = -_alphabeta(game, nxt, depth - 1, -beta, -alpha, is_mnk)
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


def heuristic_ab_action(game: MNK | Ring, state: tuple[int, ...]) -> int:
    is_mnk = isinstance(game, MNK)
    if is_mnk:
        depth = 1 if game.actions >= 25 else 2
    else:
        depth = 3 if game.actions <= 6 else 2
    legal = [int(a) for a in np.flatnonzero(game.legal(state))]
    # Immediate winning move check first (independent tactical rule).
    for a in legal:
        if game.outcome(game.play(state, a)) == -1.0:
            return a
    best_a = legal[0]
    best_v = -1e9
    for a in legal:
        nxt = game.play(state, a)
        val = -_alphabeta(game, nxt, depth - 1, -1e9, 1e9, is_mnk)
        if val > best_v:
            best_v = val
            best_a = a
    return best_a


def uniform_eval_factory(game: MNK | Ring) -> Any:
    def _eval(state: tuple[int, ...]) -> tuple[np.ndarray, float]:
        leg = game.legal(state)
        return leg.astype(np.float64) / float(leg.sum()), 0.0

    return _eval


def minimax_action(game: MNK, table: dict[bytes, float], state: tuple[int, ...]) -> int:
    legal = [int(a) for a in np.flatnonzero(game.legal(state))]
    best_a = legal[0]
    best_v = -1e9
    for a in legal:
        nxt = game.play(state, a)
        val = -table[game.key(nxt)]
        if val > best_v:
            best_v = val
            best_a = a
    return best_a


def sample_paired_openings(game: MNK | Ring, rng: np.random.Generator, n_pairs: int) -> list[tuple[int, ...]]:
    openings: list[tuple[int, ...]] = [game.initial()]
    attempts = 0
    while len(openings) < n_pairs:
        attempts += 1
        if attempts > 500:
            openings.append(game.initial())
            continue
        s = game.initial()
        ok = True
        for _ in range(2):
            leg = np.flatnonzero(game.legal(s))
            if len(leg) == 0 or game.outcome(s) is not None:
                ok = False
                break
            a = int(rng.choice(leg))
            s = game.play(s, a)
        if ok and game.outcome(s) is None:
            openings.append(s)
    return openings


def paired_stats(pair_scores: list[float]) -> dict[str, Any]:
    n = len(pair_scores)
    arr = np.asarray(pair_scores, dtype=np.float64)
    mean_s = float(arr.mean())
    if n >= 2:
        sd = float(arr.std(ddof=1))
        se = sd / math.sqrt(n)
        t_crit = float(scipy_stats.t.ppf(0.975, df=n - 1))
        lo = mean_s - t_crit * se
        hi = mean_s + t_crit * se
    else:
        sd = se = 0.0
        lo = hi = mean_s
    return {
        "n_pairs": n,
        "total_games": 2 * n,
        "mean_score": round(mean_s, 6),
        "win_rate_half_draw": round((mean_s + 1.0) / 2.0, 6),
        "sd_pair": round(sd, 6),
        "se_pair": round(se, 6),
        "ci95_low": round(lo, 6),
        "ci95_high": round(hi, 6),
        "ci95_wr_low": round((lo + 1.0) / 2.0, 6),
        "ci95_wr_high": round((hi + 1.0) / 2.0, 6),
    }


def calibration_metrics(v_preds: list[float], z_targets: list[float], n_bins: int = 10) -> dict[str, Any]:
    if not v_preds:
        return {"n": 0, "brier": None, "brier_const_half": None, "brier_skill": None, "value_mse": None, "ece": None, "bins": []}
    v = np.asarray(v_preds, dtype=np.float64)
    z = np.asarray(z_targets, dtype=np.float64)
    p = np.clip((v + 1.0) * 0.5, 0.0, 1.0)
    y = np.clip((z + 1.0) * 0.5, 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    brier_half = float(np.mean((0.5 - y) ** 2))
    skill = float(1.0 - brier / brier_half) if brier_half > 0.0 else 0.0
    mse = float(np.mean((v - z) ** 2))
    ece = 0.0
    bins_out = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_tot = len(p)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mp = float(p[mask].mean())
            my = float(y[mask].mean())
            gap = abs(mp - my)
            ece += (cnt / n_tot) * gap
            bins_out.append({
                "lo": round(lo, 2),
                "hi": round(hi, 2),
                "count": cnt,
                "mean_p": round(mp, 4),
                "mean_y": round(my, 4),
                "gap": round(gap, 4),
            })
    return {
        "n": n_tot,
        "brier": round(brier, 6),
        "brier_const_half": round(brier_half, 6),
        "brier_skill": round(skill, 6),
        "value_mse": round(mse, 6),
        "ece": round(float(ece), 6),
        "bins": bins_out,
    }


def _train_one_seed(
    seed: int,
    device_str: str,
    registry: ContractRegistry,
    meter: EventMeter | None = None,
    record_games: bool = False,
) -> dict[str, Any]:
    import torch

    if device_str == "cuda":
        torch.use_deterministic_algorithms(True)
    else:
        torch.set_num_threads(1)
    device = torch.device(device_str)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    net = _make_net(torch, MODEL_CHANNELS).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=TRAIN_LR, weight_decay=TRAIN_WEIGHT_DECAY)
    np_rng = np.random.default_rng(seed)

    games = {name: make_game(name) for name in TRAIN_GAME_NAMES}
    buffers: dict[str, deque[list[tuple[np.ndarray, np.ndarray, float]]]] = {
        name: deque(maxlen=REPLAY_BUFFER_GENS) for name in TRAIN_GAME_NAMES
    }
    gen_logs: list[dict[str, Any]] = []
    selfplay_records: list[dict[str, Any]] = []
    contract_steps = 0
    contract_violations = 0
    total_memo_hits = 0
    total_memo_misses = 0
    pure_checks_ok = 0
    pure_checks_total = 0

    t_train_start = time.perf_counter()
    for gen in range(SELFPLAY_GENERATIONS):
        net.eval()
        wd = _net_weights_sha(net)
        gen_outcomes: dict[str, list[float]] = {}
        gen_positions: dict[str, int] = {}

        for name in TRAIN_GAME_NAMES:
            game = games[name]
            spec = SPEC_BY_NAME[name]
            contract = registry.get_self_play(spec.contract_id)
            raw_fn = _make_raw_net_fn(torch, game, spec, net, device, meter=meter)
            cache = PartitionedGameCache(
                capacity=32768,
                enabled=True,
                history_dependent=False,
                expected_rule_id=spec.rule_id,
                expected_weights_sha256=wd,
                expected_generation=gen,
                expected_evaluator_id="az_selfplay",
            )
            rk = canonical_rng_key(seed, f"sp_{name}", gen)
            gev = GuardedGameEvaluator(
                game,
                raw_fn,
                contract=contract,
                evaluator_id="az_selfplay",
                weights_sha256=wd,
                generation=gen,
                rng_key=rk,
                cache=cache,
                pure_evaluator=raw_fn,
            )
            srch = Search(game, gev, c_puct=C_PUCT)
            gen_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
            outcomes_list: list[float] = []
            alpha = SELFPLAY_DIRICHLET_ALPHA_MNK if spec.family == "mnk" else SELFPLAY_DIRICHLET_ALPHA_RING

            for g_idx in range(SELFPLAY_GAMES_PER_GEN):
                state = game.initial()
                traj: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, tuple[int, ...]]] = []
                moves: list[int] = []
                while True:
                    out = game.outcome(state)
                    if out is not None:
                        term_ply = len(moves)
                        # out is from side-to-move perspective at terminal state
                        first_result = float(out) if term_ply % 2 == 0 else -float(out)
                        outcomes_list.append(first_result)
                        for ply, (enc3, enc4, leg, pi, _act, obs_acts) in enumerate(traj):
                            z = first_result if ply % 2 == 0 else -first_result
                            sig = SelfPlayStepSignal(
                                game_id=f"s{seed}_g{gen}_{name}_{g_idx}",
                                ply=ply,
                                observation=enc3,
                                legal_mask=leg,
                                policy_target=pi,
                                outcome=z,
                                terminal_ply=term_ply,
                                observed_at_ply=term_ply,
                                observed_actions=obs_acts,
                            )
                            try:
                                contract.validate_step(sig)
                                contract_steps += 1
                            except Exception:
                                contract_violations += 1
                                raise
                            if spec.family == "mnk":
                                gen_samples.extend(_augment_mnk_d4(enc4, pi, z))
                            else:
                                gen_samples.extend(_augment_ring_cyclic(enc4, pi, z))
                        if record_games:
                            selfplay_records.append({
                                "phase": "selfplay",
                                "seed": seed,
                                "gen": gen,
                                "game": name,
                                "game_idx": g_idx,
                                "first_result": first_result,
                                "plies": term_ply,
                                "moves": moves,
                            })
                        break

                    prior_det, _ = gev(state)
                    leg = game.legal(state)
                    legal_idx = np.flatnonzero(leg)
                    noise = np_rng.dirichlet([alpha] * len(legal_idx))
                    noised = np.zeros_like(prior_det)
                    for pos_i, act_i in enumerate(legal_idx):
                        noised[act_i] = (1.0 - SELFPLAY_DIRICHLET_EPS) * prior_det[act_i] + SELFPLAY_DIRICHLET_EPS * noise[pos_i]
                    noised = noised / noised.sum()

                    res = srch.run(state, simulations=SELFPLAY_SIMS, prior=noised)
                    visits = np.asarray(res.visits, dtype=np.float64)
                    pi = visits / visits.sum()
                    if len(moves) < SELFPLAY_TEMP_PLIES:
                        action = int(np_rng.choice(game.actions, p=pi))
                    else:
                        action = int(res.action)
                    if not leg[action]:
                        raise RuntimeError(f"illegal self-play action {action} in {name}")
                    enc3 = game.encode(state)
                    enc4 = encode_input(game, spec, state)
                    traj.append((enc3, enc4, leg.copy(), pi.copy(), action, tuple(moves)))
                    moves.append(action)
                    state = game.play(state, action)

            # Pure-evaluator cross-check on initial state once per generation & rule.
            chk = gev.cross_check_with_pure(game.initial())
            pure_checks_total += 1
            if chk["match"]:
                pure_checks_ok += 1
            total_memo_hits += int(cache.stats["hits"])
            total_memo_misses += int(cache.stats["misses"])

            buffers[name].append(gen_samples)
            gen_outcomes[name] = outcomes_list
            gen_positions[name] = len(gen_samples)

        # Retrain shared GeneralAZNet across both base rule families.
        net.train()
        loss_p_acc: list[float] = []
        loss_v_acc: list[float] = []
        for _epoch in range(TRAIN_EPOCHS_PER_GEN):
            for name in TRAIN_GAME_NAMES:
                flat: list[tuple[np.ndarray, np.ndarray, float]] = []
                for chunk in buffers[name]:
                    flat.extend(chunk)
                perm = np_rng.permutation(len(flat))
                for start in range(0, len(flat), TRAIN_BATCH_SIZE):
                    idx = perm[start : start + TRAIN_BATCH_SIZE]
                    if len(idx) == 0:
                        continue
                    xs_np = np.stack([flat[int(i)][0] for i in idx], axis=0)
                    ps_np = np.stack([flat[int(i)][1] for i in idx], axis=0).astype(np.float32)
                    zs_np = np.asarray([flat[int(i)][2] for i in idx], dtype=np.float32)
                    if meter is not None and device.type == "cuda":
                        with meter.phase("train_h2d", len(idx), kind="transfer_h2d"):
                            xb = torch.from_numpy(xs_np).to(device)
                            pb = torch.from_numpy(ps_np).to(device)
                            zb = torch.from_numpy(zs_np).to(device)
                        with meter.phase("train_net", len(idx), kind="compute"):
                            opt.zero_grad(set_to_none=True)
                            pol_logits, val_logits = net(xb)
                            log_p = torch.log_softmax(pol_logits, dim=1)
                            lp = -(pb * log_p).sum(dim=1).mean()
                            lv = torch.mean((torch.tanh(val_logits) - zb) ** 2)
                            loss = lp + lv
                            loss.backward()
                            opt.step()
                        with meter.phase("train_d2h", len(idx), kind="transfer_d2h"):
                            loss_p_acc.append(float(lp.item()))
                            loss_v_acc.append(float(lv.item()))
                    else:
                        xb = torch.from_numpy(xs_np).to(device)
                        pb = torch.from_numpy(ps_np).to(device)
                        zb = torch.from_numpy(zs_np).to(device)
                        opt.zero_grad(set_to_none=True)
                        pol_logits, val_logits = net(xb)
                        log_p = torch.log_softmax(pol_logits, dim=1)
                        lp = -(pb * log_p).sum(dim=1).mean()
                        lv = torch.mean((torch.tanh(val_logits) - zb) ** 2)
                        loss = lp + lv
                        loss.backward()
                        opt.step()
                        loss_p_acc.append(float(lp.item()))
                        loss_v_acc.append(float(lv.item()))

        gen_logs.append({
            "gen": gen,
            "weights_sha256_before": wd,
            "augmented_samples": gen_positions,
            "mean_policy_ce": round(float(np.mean(loss_p_acc)), 6),
            "mean_value_mse": round(float(np.mean(loss_v_acc)), 6),
            "mean_total_loss": round(float(np.mean(loss_p_acc) + np.mean(loss_v_acc)), 6),
            "mean_first_outcome": {
                k: round(float(np.mean(v)), 4) for k, v in gen_outcomes.items()
            },
        })

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_train_s = time.perf_counter() - t_train_start
    net.eval()
    final_wd = _net_weights_sha(net)
    return {
        "seed": seed,
        "device": device_str,
        "net": net,
        "param_count": int(sum(p.numel() for p in net.parameters())),
        "final_generation": SELFPLAY_GENERATIONS,
        "final_weights_sha256": final_wd,
        "train_wall_s": t_train_s,
        "gen_logs": gen_logs,
        "selfplay_records": selfplay_records,
        "contract_steps_validated": contract_steps,
        "contract_violations": contract_violations,
        "memo_hits": total_memo_hits,
        "memo_misses": total_memo_misses,
        "pure_checks_ok": pure_checks_ok,
        "pure_checks_total": pure_checks_total,
    }


def _play_paired_matchup(
    *,
    game_name: str,
    game: MNK | Ring,
    openings: list[tuple[int, ...]],
    make_contender: Any,
    make_opponent: Any,
    contender_name: str,
    opponent_name: str,
    eval_mode: str,
    seed: int,
    eval_seed: int,
    budget_label: str,
    record_sink: list[dict[str, Any]] | None = None,
    capture_v_sink: list[float] | None = None,
    capture_z_sink: list[float] | None = None,
    value_probe_fn: Any | None = None,
) -> dict[str, Any]:
    pair_scores: list[float] = []
    wins = draws = losses = 0
    legal_moves = total_moves = 0
    contender_wall_s = 0.0
    opponent_wall_s = 0.0
    contender_moves = 0
    opponent_moves = 0

    for p_idx, opening in enumerate(openings):
        game_scores: list[float] = []
        for color_idx, contender_first in enumerate((True, False)):
            state = opening
            moves: list[int] = []
            c_fn = make_contender(p_idx, color_idx)
            o_fn = make_opponent(p_idx, color_idx)
            ply_v_preds: list[tuple[int, float]] = []

            while True:
                out = game.outcome(state)
                if out is not None:
                    term_ply = len(moves)
                    mover_first_result = float(out) if term_ply % 2 == 0 else -float(out)
                    score_c = mover_first_result if contender_first else -mover_first_result
                    if score_c > 0:
                        wins += 1
                    elif score_c < 0:
                        losses += 1
                    else:
                        draws += 1
                    game_scores.append(score_c)
                    if capture_v_sink is not None and capture_z_sink is not None:
                        for ply_i, v_p in ply_v_preds:
                            z_i = mover_first_result if ply_i % 2 == 0 else -mover_first_result
                            capture_v_sink.append(v_p)
                            capture_z_sink.append(z_i)
                    if record_sink is not None:
                        record_sink.append({
                            "phase": eval_mode,
                            "budget": budget_label,
                            "game": game_name,
                            "seed": seed,
                            "eval_seed": eval_seed,
                            "pair_idx": p_idx,
                            "contender_first": contender_first,
                            "contender": contender_name,
                            "opponent": opponent_name,
                            "score_contender": score_c,
                            "opening": list(opening),
                            "moves": moves,
                        })
                    break

                is_c_turn = (len(moves) % 2 == 0) == contender_first
                leg = game.legal(state)
                if is_c_turn and value_probe_fn is not None:
                    _, v_pred = value_probe_fn(state)
                    ply_v_preds.append((len(moves), float(v_pred)))

                t0 = time.perf_counter()
                action = int((c_fn if is_c_turn else o_fn)(state))
                dt = time.perf_counter() - t0
                if is_c_turn:
                    contender_wall_s += dt
                    contender_moves += 1
                else:
                    opponent_wall_s += dt
                    opponent_moves += 1

                total_moves += 1
                if 0 <= action < game.actions and bool(leg[action]):
                    legal_moves += 1
                else:
                    raise RuntimeError(f"illegal move {action} by {contender_name if is_c_turn else opponent_name} in {game_name}")
                moves.append(action)
                state = game.play(state, action)

        pair_scores.append(0.5 * (game_scores[0] + game_scores[1]))

    return {
        "pair_scores": pair_scores,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "legal_moves": legal_moves,
        "total_moves": total_moves,
        "contender_wall_s": contender_wall_s,
        "opponent_wall_s": opponent_wall_s,
        "contender_moves": contender_moves,
        "opponent_moves": opponent_moves,
    }


def _build_guarded_eval(
    torch_mod: Any,
    game: MNK | Ring,
    spec: GameSpec,
    registry: ContractRegistry,
    net: Any,
    wd: str,
    generation: int,
    seed: int,
    evaluator_id: str,
    device: Any,
    cache_enabled: bool = True,
    meter: EventMeter | None = None,
    raw_legal_mass_sink: list[float] | None = None,
) -> tuple[GuardedGameEvaluator, PartitionedGameCache]:
    contract = registry.get_self_play(spec.contract_id)
    raw_fn = _make_raw_net_fn(
        torch_mod,
        game,
        spec,
        net,
        device,
        meter=meter,
        raw_legal_mass_sink=raw_legal_mass_sink,
    )
    cache = PartitionedGameCache(
        capacity=65536,
        enabled=cache_enabled,
        history_dependent=False,
        expected_rule_id=spec.rule_id,
        expected_weights_sha256=wd,
        expected_generation=generation,
        expected_evaluator_id=evaluator_id,
    )
    rk = canonical_rng_key(seed, f"eval_{spec.name}", generation)
    gev = GuardedGameEvaluator(
        game,
        raw_fn,
        contract=contract,
        evaluator_id=evaluator_id,
        weights_sha256=wd,
        generation=generation,
        rng_key=rk,
        cache=cache,
        pure_evaluator=raw_fn,
    )
    return gev, cache


def _run_memo_diagnostic_3x3(
    torch_mod: Any,
    registry: ContractRegistry,
    trained: dict[str, Any],
    solve_table: dict[bytes, float],
) -> dict[str, Any]:
    """Strictly diagnostic-only memo-on vs memo-off check on 3x3 exact minimax."""
    name = "mnk_3x3_3_diagnostic"
    game = make_game(name)
    spec = SPEC_BY_NAME[name]
    device = torch_mod.device("cpu")
    net = trained["net"]
    wd = trained["final_weights_sha256"]
    gen = trained["final_generation"]
    seed = trained["seed"]

    results = {}
    move_lists = {}
    for enabled in (True, False):
        key_label = "memo_on" if enabled else "memo_off"
        gev, cache = _build_guarded_eval(
            torch_mod,
            game,
            spec,
            registry,
            net,
            wd,
            gen,
            seed,
            "az_diag_memo_check",
            device,
            cache_enabled=enabled,
        )
        srch = Search(game, gev, c_puct=C_PUCT)
        t0 = time.perf_counter()
        score, moves = play_game(
            game,
            srch.player(simulations=FIXED_SIMS_MAIN),
            lambda s: minimax_action(game, solve_table, s),
        )
        dt = time.perf_counter() - t0
        results[key_label] = {
            "score_vs_minimax": float(score),
            "moves": moves,
            "direct_net_calls": int(gev.direct_calls),
            "pure_net_calls": int(gev.pure_calls),
            "cache_hits": int(cache.stats["hits"]),
            "cache_misses": int(cache.stats["misses"]),
            "cache_bypasses": int(cache.stats["bypasses"]),
            "cache_entries": int(len(cache)),
            "wall_s": round(dt, 6),
        }
        move_lists[key_label] = moves

    # Verify exact value calibration against true minimax table on reachable 3x3 states (sample up to 256).
    raw_fn = _make_raw_net_fn(torch_mod, game, spec, net, device)
    v_preds = []
    v_exact = []
    visited = {game.initial()}
    queue = deque([game.initial()])
    while queue and len(visited) < 256:
        s = queue.popleft()
        if game.outcome(s) is not None:
            continue
        _, vp = raw_fn(s)
        v_preds.append(vp)
        v_exact.append(float(solve_table[game.key(s)]))
        for a in np.flatnonzero(game.legal(s)):
            ns = game.play(s, int(a))
            if ns not in visited:
                visited.add(ns)
                queue.append(ns)

    return {
        "diagnostic_only": True,
        "promoted_as_strategic_learning": False,
        "note": "Exact 3x3 tic-tac-toe minimax and memo hit counts are strictly diagnostic controls.",
        "exact_move_sequence_match": move_lists["memo_on"] == move_lists["memo_off"],
        "memo_on": results["memo_on"],
        "memo_off": results["memo_off"],
        "exact_minimax_value_calibration": calibration_metrics(v_preds, v_exact),
    }


def _aggregate_matchup_summary(acc: dict[str, Any]) -> dict[str, Any]:
    ps = paired_stats(acc["pair_scores"])
    per_seed = {
        str(sd): paired_stats(scores) for sd, scores in sorted(acc["per_seed_pairs"].items())
    }
    tot_moves = acc["total_moves"]
    return {
        **ps,
        "wins": acc["wins"],
        "draws": acc["draws"],
        "losses": acc["losses"],
        "legal_moves": acc["legal_moves"],
        "total_moves": tot_moves,
        "legal_move_rate": round(acc["legal_moves"] / tot_moves, 6) if tot_moves else 1.0,
        "per_seed": per_seed,
    }


def _merge_acc(dst: dict[str, Any], seed: int, res: dict[str, Any]) -> None:
    dst["pair_scores"].extend(res["pair_scores"])
    dst["per_seed_pairs"].setdefault(seed, []).extend(res["pair_scores"])
    dst["wins"] += res["wins"]
    dst["draws"] += res["draws"]
    dst["losses"] += res["losses"]
    dst["legal_moves"] += res["legal_moves"]
    dst["total_moves"] += res["total_moves"]


def _new_acc() -> dict[str, Any]:
    return {
        "pair_scores": [],
        "per_seed_pairs": {},
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "legal_moves": 0,
        "total_moves": 0,
    }


def run_cpu_study() -> dict[str, Any]:
    import torch

    lock, lock_sha = load_lock()
    registry = build_registry()
    device = torch.device("cpu")
    torch.set_num_threads(1)

    t0_all = time.perf_counter()
    trained_list: list[dict[str, Any]] = []
    games_records: list[dict[str, Any]] = []

    for seed in TRAIN_SEEDS:
        tr = _train_one_seed(seed, "cpu", registry, record_games=True)
        trained_list.append(tr)
        games_records.extend(tr["selfplay_records"])

    # Prepare diagnostic 3x3 exact minimax table (never used in training).
    g3 = make_game("mnk_3x3_3_diagnostic")
    _, solve_table = solve(g3)

    # Fixed-simulation arena.
    fixed_main: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in EVAL_NON_DIAG_NAMES}
    fixed_high: dict[str, dict[str, dict[str, Any]]] = {g: {} for g in EVAL_NON_DIAG_NAMES}
    diag_arena: dict[str, dict[str, Any]] = {}
    cal_by_game: dict[str, dict[str, dict[str, list[float]]]] = {
        g: {opp: {"v": [], "z": []} for opp in ("random", "heuristic_ab")}
        for g in EVAL_NON_DIAG_NAMES
    }
    cal_diag: dict[str, dict[str, list[float]]] = {
        opp: {"v": [], "z": []} for opp in ("minimax_exact", "random", "heuristic_ab")
    }
    raw_legal_mass_by_game: dict[str, list[float]] = {s.name: [] for s in GAME_SPECS}
    arena_pure_checks_ok = 0
    arena_pure_checks_total = 0
    arena_memo_hits = 0
    arena_memo_misses = 0

    for s_idx, tr in enumerate(trained_list):
        seed = tr["seed"]
        eval_seed = EVAL_SEEDS[s_idx]
        net = tr["net"]
        wd = tr["final_weights_sha256"]
        gen = tr["final_generation"]

        for name in EVAL_NON_DIAG_NAMES:
            game = make_game(name)
            spec = SPEC_BY_NAME[name]
            rng_open = np.random.default_rng(eval_seed + sum(ord(c) for c in name))
            openings_main = sample_paired_openings(game, rng_open, PAIRS_MAIN_PER_SEED)
            openings_high = openings_main[:PAIRS_HIGH_PER_SEED]

            gev, cache = _build_guarded_eval(
                torch, game, spec, registry, net, wd, gen, seed,
                "az_arena_cpu", device, cache_enabled=True,
                raw_legal_mass_sink=raw_legal_mass_by_game[name],
            )
            chk = gev.cross_check_with_pure(game.initial())
            arena_pure_checks_total += 1
            if chk["match"]:
                arena_pure_checks_ok += 1

            unif_fn = uniform_eval_factory(game)
            matchups_main = [
                ("az_net_puct_vs_random", "az_net_puct", "random",
                 lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 lambda p, c: (lambda s, r=np.random.default_rng(eval_seed * 100 + p * 2 + c): int(r.choice(np.flatnonzero(game.legal(s))))),
                 "random"),
                ("az_net_puct_vs_heuristic_ab", "az_net_puct", "heuristic_ab",
                 lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 lambda p, c: (lambda s: heuristic_ab_action(game, s)),
                 "heuristic_ab"),
                ("az_net_puct_vs_uniform_puct", "az_net_puct", "uniform_puct",
                 lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 None),
                ("uniform_puct_vs_random", "uniform_puct", "random",
                 lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 lambda p, c: (lambda s, r=np.random.default_rng(eval_seed * 100 + 50 + p * 2 + c): int(r.choice(np.flatnonzero(game.legal(s))))),
                 None),
                ("uniform_puct_vs_heuristic_ab", "uniform_puct", "heuristic_ab",
                 lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
                 lambda p, c: (lambda s: heuristic_ab_action(game, s)),
                 None),
                ("az_net_greedy_vs_random", "az_net_greedy", "random",
                 lambda p, c: (lambda s: int(np.argmax(gev(s)[0]))),
                 lambda p, c: (lambda s, r=np.random.default_rng(eval_seed * 100 + 90 + p * 2 + c): int(r.choice(np.flatnonzero(game.legal(s))))),
                 None),
                ("az_net_greedy_vs_heuristic_ab", "az_net_greedy", "heuristic_ab",
                 lambda p, c: (lambda s: int(np.argmax(gev(s)[0]))),
                 lambda p, c: (lambda s: heuristic_ab_action(game, s)),
                 None),
            ]
            for mkey, c_lbl, o_lbl, c_mk, o_mk, cal_key in matchups_main:
                acc = fixed_main[name].setdefault(mkey, _new_acc())
                res = _play_paired_matchup(
                    game_name=name,
                    game=game,
                    openings=openings_main,
                    make_contender=c_mk,
                    make_opponent=o_mk,
                    contender_name=c_lbl,
                    opponent_name=o_lbl,
                    eval_mode="fixed_sims",
                    seed=seed,
                    eval_seed=eval_seed,
                    budget_label=f"sims_{FIXED_SIMS_MAIN}",
                    record_sink=games_records,
                    capture_v_sink=cal_by_game[name][cal_key]["v"] if cal_key else None,
                    capture_z_sink=cal_by_game[name][cal_key]["z"] if cal_key else None,
                    value_probe_fn=gev if cal_key else None,
                )
                _merge_acc(acc, seed, res)

            matchups_high = [
                ("az_net_puct_vs_uniform_puct", "az_net_puct", "uniform_puct",
                 lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_HIGH),
                 lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(simulations=FIXED_SIMS_HIGH)),
                ("az_net_puct_vs_heuristic_ab", "az_net_puct", "heuristic_ab",
                 lambda p, c: Search(game, gev, c_puct=C_PUCT).player(simulations=FIXED_SIMS_HIGH),
                 lambda p, c: (lambda s: heuristic_ab_action(game, s))),
            ]
            for mkey, c_lbl, o_lbl, c_mk, o_mk in matchups_high:
                acc = fixed_high[name].setdefault(mkey, _new_acc())
                res = _play_paired_matchup(
                    game_name=name,
                    game=game,
                    openings=openings_high,
                    make_contender=c_mk,
                    make_opponent=o_mk,
                    contender_name=c_lbl,
                    opponent_name=o_lbl,
                    eval_mode="fixed_sims",
                    seed=seed,
                    eval_seed=eval_seed,
                    budget_label=f"sims_{FIXED_SIMS_HIGH}",
                    record_sink=games_records,
                )
                _merge_acc(acc, seed, res)

            arena_memo_hits += int(cache.stats["hits"])
            arena_memo_misses += int(cache.stats["misses"])

        # Diagnostic 3x3 control (never promoted as strategic learning).
        spec3 = SPEC_BY_NAME["mnk_3x3_3_diagnostic"]
        openings_3 = sample_paired_openings(g3, np.random.default_rng(DIAG_SEED + s_idx), PAIRS_DIAG_PER_SEED)
        gev3, cache3 = _build_guarded_eval(
            torch, g3, spec3, registry, net, wd, gen, seed,
            "az_diag_cpu", device, cache_enabled=True,
            raw_legal_mass_sink=raw_legal_mass_by_game["mnk_3x3_3_diagnostic"],
        )
        diag_matchups = [
            ("az_net_puct_vs_minimax_exact", "az_net_puct", "minimax_exact",
             lambda p, c: Search(g3, gev3, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
             lambda p, c: (lambda s: minimax_action(g3, solve_table, s)),
             "minimax_exact"),
            ("az_net_puct_vs_random", "az_net_puct", "random",
             lambda p, c: Search(g3, gev3, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
             lambda p, c: (lambda s, r=np.random.default_rng(DIAG_SEED * 10 + s_idx * 20 + p * 2 + c): int(r.choice(np.flatnonzero(g3.legal(s))))),
             "random"),
            ("az_net_puct_vs_heuristic_ab", "az_net_puct", "heuristic_ab",
             lambda p, c: Search(g3, gev3, c_puct=C_PUCT).player(simulations=FIXED_SIMS_MAIN),
             lambda p, c: (lambda s: heuristic_ab_action(g3, s)),
             "heuristic_ab"),
        ]
        for mkey, c_lbl, o_lbl, c_mk, o_mk, cal_key in diag_matchups:
            acc = diag_arena.setdefault(mkey, _new_acc())
            res = _play_paired_matchup(
                game_name="mnk_3x3_3_diagnostic",
                game=g3,
                openings=openings_3,
                make_contender=c_mk,
                make_opponent=o_mk,
                contender_name=c_lbl,
                opponent_name=o_lbl,
                eval_mode="diagnostic_only",
                seed=seed,
                eval_seed=DIAG_SEED + s_idx,
                budget_label=f"sims_{FIXED_SIMS_MAIN}",
                record_sink=games_records,
                capture_v_sink=cal_diag[cal_key]["v"],
                capture_z_sink=cal_diag[cal_key]["z"],
                value_probe_fn=gev3,
            )
            _merge_acc(acc, seed, res)
        arena_memo_hits += int(cache3.stats["hits"])
        arena_memo_misses += int(cache3.stats["misses"])

    memo_diag = _run_memo_diagnostic_3x3(torch, registry, trained_list[0], solve_table)

    # Equal wall-time CPU evaluation (includes training cost!).
    eq_tr = next(t for t in trained_list if t["seed"] == EQ_WALL_SEED)
    t_train_cpu_s = float(eq_tr["train_wall_s"])
    horizon_games_cpu = len(EQ_WALL_GAME_NAMES) * 2 * EQ_WALL_CPU_PAIRS
    t_move_az_cpu = EQ_WALL_MOVE_CAP_S
    t_move_base_cpu = EQ_WALL_MOVE_CAP_S + t_train_cpu_s / (horizon_games_cpu * EQ_WALL_EST_MOVES_PER_GAME)
    eq_cpu_games: dict[str, Any] = {}
    total_az_eval_wall = 0.0
    total_base_eval_wall = 0.0
    for name in EQ_WALL_GAME_NAMES:
        game = make_game(name)
        spec = SPEC_BY_NAME[name]
        openings_eq = sample_paired_openings(
            game, np.random.default_rng(EQ_WALL_SEED + 700 + sum(ord(c) for c in name)), EQ_WALL_CPU_PAIRS
        )
        gev_eq, _ = _build_guarded_eval(
            torch, game, spec, registry, eq_tr["net"], eq_tr["final_weights_sha256"],
            eq_tr["final_generation"], EQ_WALL_SEED, "az_eq_wall_cpu", device, cache_enabled=True,
        )
        unif_fn = uniform_eval_factory(game)
        res = _play_paired_matchup(
            game_name=name,
            game=game,
            openings=openings_eq,
            make_contender=lambda p, c: Search(game, gev_eq, c_puct=C_PUCT).player(seconds=t_move_az_cpu),
            make_opponent=lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(seconds=t_move_base_cpu),
            contender_name="az_net_puct_eq_wall",
            opponent_name="uniform_puct_eq_wall",
            eval_mode="equal_wall_time_cpu",
            seed=EQ_WALL_SEED,
            eval_seed=EQ_WALL_SEED + 700,
            budget_label=f"az_{t_move_az_cpu*1000:.1f}ms_vs_base_{t_move_base_cpu*1000:.1f}ms",
            record_sink=games_records,
        )
        total_az_eval_wall += res["contender_wall_s"]
        total_base_eval_wall += res["opponent_wall_s"]
        ps = paired_stats(res["pair_scores"])
        eq_cpu_games[name] = {
            **ps,
            "wins": res["wins"],
            "draws": res["draws"],
            "losses": res["losses"],
            "legal_move_rate": round(res["legal_moves"] / res["total_moves"], 6),
            "az_eval_wall_s": round(res["contender_wall_s"], 4),
            "base_eval_wall_s": round(res["opponent_wall_s"], 4),
            "az_ms_per_move": round(1000.0 * res["contender_wall_s"] / max(1, res["contender_moves"]), 3),
            "base_ms_per_move": round(1000.0 * res["opponent_wall_s"] / max(1, res["opponent_moves"]), 3),
        }

    # Summarize G01 contract & training logs.
    train_summary = []
    tot_contract_steps = 0
    tot_contract_violations = 0
    tot_sp_hits = 0
    tot_sp_misses = 0
    tot_sp_pure_ok = 0
    tot_sp_pure = 0
    for tr in trained_list:
        tot_contract_steps += tr["contract_steps_validated"]
        tot_contract_violations += tr["contract_violations"]
        tot_sp_hits += tr["memo_hits"]
        tot_sp_misses += tr["memo_misses"]
        tot_sp_pure_ok += tr["pure_checks_ok"]
        tot_sp_pure += tr["pure_checks_total"]
        train_summary.append({
            "seed": tr["seed"],
            "param_count": tr["param_count"],
            "final_generation": tr["final_generation"],
            "final_weights_sha256": tr["final_weights_sha256"],
            "train_wall_s": round(tr["train_wall_s"], 4),
            "contract_steps_validated": tr["contract_steps_validated"],
            "gen_logs": tr["gen_logs"],
        })

    # Write compact games.xz.
    games_payload = {
        "schema": GAMES_SCHEMA,
        "node": "G02",
        "selfplay_lock_sha256": lock_sha,
        "record_count": len(games_records),
        "records": games_records,
    }
    raw_games_json = json.dumps(games_payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    compressed_games = lzma.compress(raw_games_json, preset=6)
    GAMES_XZ_PATH.write_bytes(compressed_games)

    cal_summary = {
        name: {opp: calibration_metrics(d["v"], d["z"]) for opp, d in opps.items()}
        for name, opps in cal_by_game.items()
    }
    cal_diag_summary = {
        opp: calibration_metrics(d["v"], d["z"]) for opp, d in cal_diag.items()
    }
    legal_mass_summary = {
        name: {
            "count": len(vals),
            "mean_raw_legal_prob_mass": round(float(np.mean(vals)), 6) if vals else None,
            "min_raw_legal_prob_mass": round(float(np.min(vals)), 6) if vals else None,
            "post_mask_legal_prob_mass": 1.0,
        }
        for name, vals in raw_legal_mass_by_game.items()
    }

    # Global legal-move check across all recorded arena games.
    all_arena_legal_rates = [
        _aggregate_matchup_summary(m)["legal_move_rate"]
        for gd in (fixed_main, fixed_high)
        for matchups in gd.values()
        for m in matchups.values()
    ] + [_aggregate_matchup_summary(m)["legal_move_rate"] for m in diag_arena.values()]

    arena = {
        "schema": ARENA_SCHEMA,
        "node": "G02",
        "default_policy": "direct",
        "default_style": "mlp",
        "research_only": True,
        "selfplay_lock_sha256": lock_sha,
        "games_xz_sha256": _sha256_bytes(compressed_games),
        "games_xz_bytes": len(compressed_games),
        "games_json_bytes": len(raw_games_json),
        "games_record_count": len(games_records),
        "contract_audit": {
            "selfplay_steps_validated": tot_contract_steps,
            "selfplay_contract_violations": tot_contract_violations,
            "selfplay_memo_hits": tot_sp_hits,
            "selfplay_memo_misses": tot_sp_misses,
            "selfplay_pure_checks_ok": tot_sp_pure_ok,
            "selfplay_pure_checks_total": tot_sp_pure,
            "arena_memo_hits": arena_memo_hits,
            "arena_memo_misses": arena_memo_misses,
            "arena_pure_checks_ok": arena_pure_checks_ok,
            "arena_pure_checks_total": arena_pure_checks_total,
            "all_legal_move_rate_100pct": all(r == 1.0 for r in all_arena_legal_rates),
        },
        "training_cpu": train_summary,
        "fixed_sims": {
            "device": "cpu",
            "sims_main": {
                "simulations": FIXED_SIMS_MAIN,
                "games": {
                    g: {
                        "split": SPEC_BY_NAME[g].split,
                        "matchups": {k: _aggregate_matchup_summary(v) for k, v in ms.items()},
                    }
                    for g, ms in fixed_main.items()
                },
            },
            "sims_high": {
                "simulations": FIXED_SIMS_HIGH,
                "games": {
                    g: {
                        "split": SPEC_BY_NAME[g].split,
                        "matchups": {k: _aggregate_matchup_summary(v) for k, v in ms.items()},
                    }
                    for g, ms in fixed_high.items()
                },
            },
        },
        "diagnostic_3x3_control": {
            "diagnostic_only": True,
            "promoted_as_strategic_learning": False,
            "matchups": {k: _aggregate_matchup_summary(v) for k, v in diag_arena.items()},
            "value_calibration_vs_opponents": cal_diag_summary,
            "memo_comparison": memo_diag,
        },
        "value_calibration_fixed_sims_32": cal_summary,
        "policy_raw_legal_mass": legal_mass_summary,
        "equal_wall_time": {
            "cpu": {
                "seed": EQ_WALL_SEED,
                "train_wall_s": round(t_train_cpu_s, 4),
                "horizon_games": horizon_games_cpu,
                "move_cap_az_s": t_move_az_cpu,
                "move_cap_base_s": round(t_move_base_cpu, 6),
                "az_total_wall_s": round(t_train_cpu_s + total_az_eval_wall, 4),
                "base_total_wall_s": round(total_base_eval_wall, 4),
                "az_eval_wall_s": round(total_az_eval_wall, 4),
                "games": eq_cpu_games,
            },
            "cuda": None,
        },
        "cpu_study_wall_s": round(time.perf_counter() - t0_all, 3),
    }
    ARENA_PATH.write_bytes(_canonical_json_bytes(arena))
    return arena


def run_cuda_slice() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available; run with CUDA_VISIBLE_DEVICES=0")
    lock, lock_sha = load_lock()
    registry = build_registry()
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    meter = EventMeter(device=device, sync_top_level_entry=True)

    tr = _train_one_seed(EQ_WALL_SEED, "cuda", registry, meter=meter, record_games=False)
    t_train_cuda_s = float(tr["train_wall_s"])
    horizon_games_cuda = len(EQ_WALL_GAME_NAMES) * 2 * EQ_WALL_CUDA_PAIRS
    t_move_az = EQ_WALL_MOVE_CAP_S
    t_move_base = EQ_WALL_MOVE_CAP_S + t_train_cuda_s / (horizon_games_cuda * EQ_WALL_EST_MOVES_PER_GAME)

    eq_cuda_games: dict[str, Any] = {}
    total_az_eval_wall = 0.0
    total_base_eval_wall = 0.0
    for name in EQ_WALL_GAME_NAMES:
        game = make_game(name)
        spec = SPEC_BY_NAME[name]
        openings = sample_paired_openings(
            game, np.random.default_rng(EQ_WALL_SEED + 900 + sum(ord(c) for c in name)), EQ_WALL_CUDA_PAIRS
        )
        gev, _ = _build_guarded_eval(
            torch, game, spec, registry, tr["net"], tr["final_weights_sha256"],
            tr["final_generation"], EQ_WALL_SEED, "az_eq_wall_cuda", device,
            cache_enabled=True, meter=meter,
        )
        unif_fn = uniform_eval_factory(game)
        res = _play_paired_matchup(
            game_name=name,
            game=game,
            openings=openings,
            make_contender=lambda p, c: Search(game, gev, c_puct=C_PUCT).player(seconds=t_move_az),
            make_opponent=lambda p, c: Search(game, unif_fn, c_puct=C_PUCT).player(seconds=t_move_base),
            contender_name="az_net_puct_eq_wall_cuda",
            opponent_name="uniform_puct_eq_wall_cuda",
            eval_mode="equal_wall_time_cuda",
            seed=EQ_WALL_SEED,
            eval_seed=EQ_WALL_SEED + 900,
            budget_label=f"cuda_az_{t_move_az*1000:.1f}ms_vs_base_{t_move_base*1000:.1f}ms",
        )
        total_az_eval_wall += res["contender_wall_s"]
        total_base_eval_wall += res["opponent_wall_s"]
        ps = paired_stats(res["pair_scores"])
        eq_cuda_games[name] = {
            **ps,
            "wins": res["wins"],
            "draws": res["draws"],
            "losses": res["losses"],
            "legal_move_rate": round(res["legal_moves"] / res["total_moves"], 6),
            "az_eval_wall_s": round(res["contender_wall_s"], 4),
            "base_eval_wall_s": round(res["opponent_wall_s"], 4),
        }

    torch.cuda.synchronize(device)
    totals = meter.equal_compute_totals()
    summary = meter.summary()
    compact_phases = {
        k: {
            "kind": v["kind"],
            "calls": v["calls"],
            "rows": v["rows"],
            "wall_ms": round(v["wall_ms"], 3),
            "excl_wall_ms": round(v["excl_wall_ms"], 3),
            "cpu_submit_ms": round(v["cpu_submit_ms"], 3),
            "cpu_sync_ms": round(v["cpu_sync_ms"], 3),
            "gpu_event_ms": round(v["gpu_event_ms"], 3),
            "overlap_ms": round(v["overlap_ms"], 3),
            "sync_exit_ms": round(v["sync_exit_ms"], 3),
        }
        for k, v in summary.items()
    }
    cuda_block = {
        "selfplay_lock_sha256": lock_sha,
        "device_name": torch.cuda.get_device_name(0),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "seed": EQ_WALL_SEED,
        "final_weights_sha256": tr["final_weights_sha256"],
        "train_wall_s": round(t_train_cuda_s, 4),
        "horizon_games": horizon_games_cuda,
        "move_cap_az_s": t_move_az,
        "move_cap_base_s": round(t_move_base, 6),
        "az_total_wall_s": round(t_train_cuda_s + total_az_eval_wall, 4),
        "base_total_wall_s": round(total_base_eval_wall, 4),
        "event_meter_totals": {k: round(float(v), 3) for k, v in totals.items()},
        "event_meter_phases": compact_phases,
        "contract_steps_validated": tr["contract_steps_validated"],
        "contract_violations": tr["contract_violations"],
        "pure_checks_ok": tr["pure_checks_ok"],
        "pure_checks_total": tr["pure_checks_total"],
        "games": eq_cuda_games,
    }
    CUDA_SLICE_TMP.write_bytes(_canonical_json_bytes(cuda_block))

    # Merge cleanly into arena.json if already present.
    if ARENA_PATH.is_file():
        arena = json.loads(ARENA_PATH.read_text(encoding="utf-8"))
        arena["equal_wall_time"]["cuda"] = cuda_block
        ARENA_PATH.write_bytes(_canonical_json_bytes(arena))
        CUDA_SLICE_TMP.unlink(missing_ok=True)
    return cuda_block


def main() -> None:
    parser = argparse.ArgumentParser(description="G02 general self-play policy/value research study")
    parser.add_argument("--lock-only", action="store_true", help="Write deterministic selfplay_lock.json only")
    parser.add_argument("--run-cpu", action="store_true", help="Run CPU self-play training, fixed-sims, diag, and CPU equal-wall-time")
    parser.add_argument("--run-cuda", action="store_true", help="Run CUDA EventMeter equal-wall-time slice and merge into arena.json")
    args = parser.parse_args()
    if args.lock_only:
        payload, sha = write_lock()
        print(json.dumps({"lock_sha256": sha, "bytes": len(_canonical_json_bytes(payload)), "ok": payload["seed_disjointness"]["ok"]}))
    elif args.run_cpu:
        arena = run_cpu_study()
        print(json.dumps({
            "arena_bytes": ARENA_PATH.stat().st_size,
            "games_xz_bytes": arena["games_xz_bytes"],
            "games_record_count": arena["games_record_count"],
            "cpu_study_wall_s": arena["cpu_study_wall_s"],
            "all_legal_100pct": arena["contract_audit"]["all_legal_move_rate_100pct"],
            "contract_violations": arena["contract_audit"]["selfplay_contract_violations"],
        }))
    elif args.run_cuda:
        cuda_block = run_cuda_slice()
        print(json.dumps({
            "device": cuda_block["device_name"],
            "train_wall_s": cuda_block["train_wall_s"],
            "arena_bytes": ARENA_PATH.stat().st_size if ARENA_PATH.is_file() else 0,
            "totals": cuda_block["event_meter_totals"],
        }))
    else:
        parser.error("choose one of --lock-only, --run-cpu, --run-cuda")


if __name__ == "__main__":
    main()
