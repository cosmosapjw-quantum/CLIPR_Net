"""G02. Tests for studies/games/az_general.py and production/evidence/G02 artifacts."""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.contract import ContractError
from clipr_net.games import Ring

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "studies" / "games"))
import az_general as az  # noqa: E402

EVIDENCE_DIR = ROOT / "production" / "evidence" / "G02"
LOCK_FILE = EVIDENCE_DIR / "selfplay_lock.json"
ARENA_FILE = EVIDENCE_DIR / "arena.json"
GAMES_FILE = EVIDENCE_DIR / "games.xz"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_default_policy_and_torch_free_clipr_net():
    assert policies.DEFAULT == "direct"
    assert policies.DEFAULT_STYLE == "mlp"
    proc = subprocess.run(
        [sys.executable, "-B", "-c", "import sys, clipr_net; print('torch' in sys.modules, 'clipr_net.game_contract' in sys.modules)"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "False False"


def test_lock_is_deterministic_and_disjoint():
    assert LOCK_FILE.is_file()
    stored = LOCK_FILE.read_bytes()
    rebuilt = az._canonical_json_bytes(az.build_lock_payload())
    assert stored == rebuilt
    lock = json.loads(stored.decode("utf-8"))
    assert lock["node"] == "G02"
    assert lock["default_policy"] == "direct"
    assert lock["default_style"] == "mlp"
    assert lock["research_only"] is True
    disjoint = lock["seed_disjointness"]
    assert disjoint["ok"] is True
    assert disjoint["prior_collisions"] == []
    assert disjoint["v1_confirm_range_overlap"] == []
    assert disjoint["g01_overlap"] == []
    diag_games = [g for g in lock["games"] if g["name"] == "mnk_3x3_3_diagnostic"]
    assert len(diag_games) == 1
    assert diag_games[0]["diagnostic_only"] is True
    assert diag_games[0]["promoted_as_strategic_learning"] is False
    assert set(lock["train_games"]).isdisjoint({"mnk_5x5_4", "mnk_4x4_3_blocked", "ring_8", "mnk_3x3_3_diagnostic"})


def test_blocked_mnk_enforces_blocked_cells():
    g = az.BlockedMNK(4, 4, 3, blocked=(5, 10))
    init = g.initial()
    assert init[5] == 3 and init[10] == 3
    leg = g.legal(init)
    assert not leg[5] and not leg[10] and int(leg.sum()) == 14
    enc = g.encode(init)
    assert (enc[:, 1, 1] == 0.0).all()
    assert (enc[:, 2, 2] == 0.0).all()
    assert (enc[2, 0, 0] == 1.0)
    with pytest.raises(ContractError):
        g.play(init, 5)
    with pytest.raises(ContractError):
        g.play(init, 10)
    assert all(5 not in ln and 10 not in ln for ln in g._lines)
    assert len(g._lines) == 12
    # Distinct key from unblocked empty 4x4 state.
    assert g.key(init) != az.MNK(4, 4, 3).key(az.MNK(4, 4, 3).initial())


def test_ring_cyclic_symmetry_valid_and_reflection_distinct():
    r = Ring(6)
    # Asymmetric state where reflection changes the transition result.
    s = (2, 1, 1, 0, 1, 2)
    nxt_shift = r.play(tuple(np.roll(s, 1).tolist()), 1)
    nxt_orig = r.play(s, 0)
    assert nxt_shift == tuple(np.roll(nxt_orig, 1).tolist())
    # Reflection reverses neighbour removal direction when site count is 2.
    s_ref = tuple(reversed(s))
    a_ref = 5 - 0
    assert r.play(s_ref, a_ref) != tuple(reversed(nxt_orig))

    enc = az.encode_input(r, az.SPEC_BY_NAME["ring_6"], s)
    pi = np.array([0.5, 0.2, 0.1, 0.0, 0.1, 0.1], dtype=np.float64)
    augs = az._augment_ring_cyclic(enc, pi, 1.0)
    assert len(augs) == 6
    for ax, ap, az_v in augs:
        assert ax.shape == (4, 1, 6) and ap.shape == (6,) and az_v == 1.0
        assert math.isclose(float(ap.sum()), 1.0, abs_tol=1e-12)


def test_general_az_net_variable_board_shapes():
    torch = pytest.importorskip("torch")
    net = az._make_net(torch).eval()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())
    for name in ("mnk_3x3_3_diagnostic", "mnk_4x4_3", "mnk_5x5_4", "ring_6", "ring_8"):
        spec = az.SPEC_BY_NAME[name]
        _, h, w = spec.obs_shape
        x = torch.zeros((2, 4, h, w), dtype=torch.float32)
        with torch.no_grad():
            p, v = net(x)
        assert tuple(p.shape) == (2, spec.actions)
        assert tuple(v.shape) == (2,)
        assert torch.isfinite(p).all() and torch.isfinite(v).all()


def test_paired_stats_and_calibration_exact():
    ps = az.paired_stats([1.0, 0.0, 0.5, 0.5])
    assert ps["n_pairs"] == 4 and ps["total_games"] == 8
    assert math.isclose(ps["mean_score"], 0.5, abs_tol=1e-6)
    assert math.isclose(ps["win_rate_half_draw"], 0.75, abs_tol=1e-6)
    assert ps["ci95_low"] < ps["mean_score"] < ps["ci95_high"]

    cal = az.calibration_metrics([1.0, -1.0], [1.0, -1.0])
    assert cal["n"] == 2
    assert cal["brier"] == 0.0 and cal["ece"] == 0.0 and cal["value_mse"] == 0.0
    assert math.isclose(cal["brier_const_half"], 0.25, abs_tol=1e-6)
    assert math.isclose(cal["brier_skill"], 1.0, abs_tol=1e-6)


def test_arena_and_games_xz_integrity_and_replay():
    if not (ARENA_FILE.is_file() and GAMES_FILE.is_file()):
        pytest.skip("G02 arena.json / games.xz not generated yet")

    assert GAMES_FILE.stat().st_size < 2 * 1024 * 1024
    assert ARENA_FILE.stat().st_size < 300 * 1024
    total_ev = sum(p.stat().st_size for p in EVIDENCE_DIR.iterdir() if p.is_file())
    assert total_ev < 5 * 1024 * 1024

    arena = json.loads(ARENA_FILE.read_text(encoding="utf-8"))
    assert arena["selfplay_lock_sha256"] == _sha256(LOCK_FILE)
    assert arena["games_xz_sha256"] == _sha256(GAMES_FILE)
    assert arena["default_policy"] == "direct"
    assert arena["default_style"] == "mlp"

    audit = arena["contract_audit"]
    assert audit["selfplay_contract_violations"] == 0
    assert audit["selfplay_steps_validated"] > 0
    assert audit["all_legal_move_rate_100pct"] is True
    assert audit["selfplay_pure_checks_ok"] == audit["selfplay_pure_checks_total"] > 0
    assert audit["arena_pure_checks_ok"] == audit["arena_pure_checks_total"] > 0

    diag = arena["diagnostic_3x3_control"]
    assert diag["diagnostic_only"] is True
    assert diag["promoted_as_strategic_learning"] is False
    memo = diag["memo_comparison"]
    assert memo["diagnostic_only"] is True
    assert memo["promoted_as_strategic_learning"] is False
    assert memo["exact_move_sequence_match"] is True
    assert memo["memo_off"]["cache_entries"] == 0
    assert memo["memo_on"]["cache_hits"] > 0

    # Verify both fixed-sims and equal-wall-time sections are present and separate.
    assert arena["fixed_sims"]["sims_main"]["simulations"] == az.FIXED_SIMS_MAIN
    assert arena["fixed_sims"]["sims_high"]["simulations"] == az.FIXED_SIMS_HIGH
    eq_cpu = arena["equal_wall_time"]["cpu"]
    assert eq_cpu["az_total_wall_s"] >= eq_cpu["train_wall_s"] > 0.0
    assert eq_cpu["move_cap_base_s"] > eq_cpu["move_cap_az_s"]
    eq_cuda = arena["equal_wall_time"]["cuda"]
    assert eq_cuda is not None
    assert eq_cuda["az_total_wall_s"] >= eq_cuda["train_wall_s"] > 0.0
    assert eq_cuda["move_cap_base_s"] > eq_cuda["move_cap_az_s"]
    assert eq_cuda["contract_violations"] == 0

    # Replay 100% of games stored in games.xz to verify legal moves and terminal outcomes.
    raw = lzma.decompress(GAMES_FILE.read_bytes())
    payload = json.loads(raw.decode("utf-8"))
    assert payload["selfplay_lock_sha256"] == _sha256(LOCK_FILE)
    assert payload["record_count"] == len(payload["records"]) == arena["games_record_count"]
    games_cache = {s.name: az.make_game(s.name) for s in az.GAME_SPECS}
    for rec in payload["records"]:
        g = games_cache[rec["game"]]
        state = tuple(rec["opening"]) if "opening" in rec else g.initial()
        for act in rec["moves"]:
            leg = g.legal(state)
            assert 0 <= act < g.actions and bool(leg[act])
            state = g.play(state, act)
        out = g.outcome(state)
        assert out is not None
        first_res = float(out) if len(rec["moves"]) % 2 == 0 else -float(out)
        if rec["phase"] == "selfplay":
            assert first_res == rec["first_result"]
        else:
            expected = first_res if rec["contender_first"] else -first_res
            assert expected == rec["score_contender"]
