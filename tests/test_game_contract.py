"""G01. Observation contracts, 7-identifier memo partitioning, and isolation tests."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net.cache import CacheCorrupt
from clipr_net.contract import ContractError
from clipr_net.game_contract import (
    FORBIDDEN_SIGNAL_FIELDS,
    KEY_FIELDS,
    CachePartitionError,
    ContractRegistry,
    GameMemoKey,
    GuardedGameEvaluator,
    PartitionedGameCache,
    SelfPlayContract,
    SelfPlayStepSignal,
    SiblingBranchGuard,
    SingleReadoutContract,
    SingleReadoutSignal,
    UnobservedBranchError,
    build_contract_evidence,
    build_game_memo_key,
    canonical_path_key,
    canonical_rng_key,
    default_game_contract_registry,
    weights_digest,
)
from clipr_net.games import MNK, Ring, solve

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "production" / "evidence" / "G01" / "game_contract.json"


def _mnk_transposition():
    game = MNK(3, 3, 3)
    path_a, path_b = (0, 4, 1), (1, 4, 0)
    sa = sb = game.initial()
    for a in path_a:
        sa = game.play(sa, a)
    for b in path_b:
        sb = game.play(sb, b)
    assert sa == sb and game.key(sa) == game.key(sb)
    return game, sa, path_a, path_b


def _sample_weights(val=1.0):
    return weights_digest({"w": np.array([val, 2.0, 3.0], dtype=np.float32)})


def test_registry_separates_single_readout_and_self_play():
    reg = default_game_contract_registry()
    sr = reg.get_single_readout("single_readout/sixbit_v1")
    sp_mnk = reg.get_self_play("self_play/mnk_3x3_3_v1")
    sp_ring = reg.get_self_play("self_play/ring_8_v1")
    assert sr.contract_kind == "single_readout"
    assert sp_mnk.contract_kind == sp_ring.contract_kind == "self_play"
    assert sr.to_dict()["learning_signal_type"] != sp_mnk.to_dict()["learning_signal_type"]

    with pytest.raises(ContractError):
        reg.get_self_play("single_readout/sixbit_v1")
    with pytest.raises(ContractError):
        reg.get_single_readout("self_play/mnk_3x3_3_v1")
    with pytest.raises(ContractError):
        reg.register(sr)
    with pytest.raises(ContractError):
        reg.register(object())  # type: ignore[arg-type]

    custom = ContractRegistry()
    custom.register(sr)
    with pytest.raises(ContractError):
        custom.register(
            SelfPlayContract(
                contract_id=sr.contract_id,
                rule_id="dup",
                actions=2,
                obs_shape=(2,),
            )
        )


def test_contract_validation_and_cross_contract_rejection():
    reg = default_game_contract_registry()
    sr = reg.get_single_readout("single_readout/sixbit_v1")
    sp = reg.get_self_play("self_play/mnk_3x3_3_v1")
    game = MNK(3, 3, 3)
    s0 = game.initial()
    legal = game.legal(s0)
    uniform = legal.astype(np.float64) / float(legal.sum())

    good_sr = sr.validate_signal_dict(
        {
            "tick": 2,
            "context": np.zeros(6, dtype=np.float32),
            "legal_mask": np.array([True, True], dtype=bool),
            "chosen_action": 1,
            "propensity": 0.5,
            "reward_bit": 1,
            "release_tick": 3,
            "observed_at_tick": 3,
        }
    )
    assert good_sr.context.flags.writeable is False
    assert good_sr.legal_mask.flags.writeable is False

    good_sp = sp.validate_step_dict(
        {
            "game_id": "ep-0",
            "ply": 0,
            "observation": game.encode(s0),
            "legal_mask": legal,
            "policy_target": uniform,
            "outcome": 0.0,
            "terminal_ply": 9,
            "observed_at_ply": 9,
        }
    )
    assert good_sp.policy_target.flags.writeable is False

    # Cross-contract rejection.
    with pytest.raises(ContractError):
        sp.validate_step(good_sr)  # type: ignore[arg-type]
    with pytest.raises(ContractError):
        sr.validate_signal(good_sp)  # type: ignore[arg-type]

    # SingleReadoutContract fail-closed cases.
    base_sr = dict(
        tick=0,
        context=np.zeros(6, dtype=np.float32),
        legal_mask=np.array([True, False], dtype=bool),
        chosen_action=0,
        propensity=0.5,
    )
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "chosen_action": 1})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "propensity": 0.0})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "propensity": 1e-9})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "reward_bit": True, "release_tick": 1})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "reward_bit": 1, "release_tick": 0})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "reward_bit": 1, "release_tick": 1, "observed_at_tick": 0})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "unread_outcomes": [0, 1]})
    with pytest.raises(ContractError):
        sr.validate_signal_dict({**base_sr, "policy_target": [0.5, 0.5]})
    with pytest.raises(ContractError):
        SingleReadoutContract(
            contract_id="bad", actions=2, delay=0, input_shape=(6,), allows_unread_outcomes=True
        )
    with pytest.raises(ContractError):
        SingleReadoutContract(
            contract_id="bad", actions=2, delay=0, input_shape=(6,), feedback_cardinality=2
        )

    # SelfPlayContract fail-closed cases.
    played = game.play(s0, 0)
    legal_1 = game.legal(played)
    bad_pol = legal_1.astype(np.float64)
    bad_pol[0] = 0.25
    bad_pol[1] = 0.75
    bad_pol[2:] = 0.0
    base_sp = dict(game_id="ep-1", ply=1, observation=game.encode(played), legal_mask=legal_1, policy_target=legal_1 / legal_1.sum())
    with pytest.raises(ContractError):
        sp.validate_step_dict({**base_sp, "policy_target": bad_pol})
    with pytest.raises(ContractError):
        sp.validate_step_dict({**base_sp, "policy_target": legal_1 / (2.0 * legal_1.sum())})
    with pytest.raises(UnobservedBranchError):
        sp.validate_step_dict({**base_sp, "outcome": [0.0, 1.0], "terminal_ply": 5, "observed_at_ply": 5})
    with pytest.raises(ContractError):
        sp.validate_step_dict({**base_sp, "outcome": 2.0, "terminal_ply": 5, "observed_at_ply": 5})
    with pytest.raises(ContractError):
        sp.validate_step_dict({**base_sp, "outcome": 0.0, "terminal_ply": 5, "observed_at_ply": 4})
    with pytest.raises(UnobservedBranchError):
        sp.validate_step_dict({**base_sp, "sibling_rewards": {2: 1.0}})
    with pytest.raises(ContractError):
        sp.validate_step_dict({**base_sp, "reward_bit": 1})
    with pytest.raises(ContractError):
        SelfPlayContract(
            contract_id="bad", rule_id="r", actions=2, obs_shape=(2,), allows_sibling_branch_rewards=True
        )
    with pytest.raises(ContractError):
        SelfPlayContract(
            contract_id="bad", rule_id="r", actions=2, obs_shape=(2,), requires_legal_mask=False
        )

    # History-dependent contracts require history_path.
    sp_hist = SelfPlayContract(
        contract_id="self_play/hist", rule_id="mnk-3x3-3", actions=9, obs_shape=(3, 3, 3), history_dependent=True
    )
    with pytest.raises(CachePartitionError):
        sp_hist.validate_step(
            SelfPlayStepSignal(game_id="h1", ply=0, observation=game.encode(s0), legal_mask=legal, policy_target=uniform)
        )
    sr_hist = SingleReadoutContract(
        contract_id="sr/hist", actions=2, delay=1, input_shape=(6,), history_dependent=True
    )
    with pytest.raises(CachePartitionError):
        sr_hist.validate_signal(
            SingleReadoutSignal(
                tick=0, context=np.zeros(6, dtype=np.float32), legal_mask=np.array([True, True]), chosen_action=0, propensity=0.5
            )
        )


def test_game_memo_key_requires_and_partitions_all_seven_identifiers():
    w0 = _sample_weights(1.0)
    w1 = _sample_weights(2.0)
    r0 = canonical_rng_key(10, "sp", 0)
    r1 = canonical_rng_key(11, "sp", 0)
    p0 = canonical_path_key((0, 4, 1))
    p1 = canonical_path_key((1, 4, 0))
    ref = GameMemoKey(
        state_key=b"\x01\x02",
        path_key=p0,
        rng_key=r0,
        rule_id="mnk-3x3-3",
        weights_sha256=w0,
        generation=0,
        evaluator_id="eval/v1",
    )
    assert len(KEY_FIELDS) == 7 and len(ref.as_tuple()) == 7

    mutated = [
        GameMemoKey(b"\x01\x03", p0, r0, "mnk-3x3-3", w0, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", p1, r0, "mnk-3x3-3", w0, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", None, r0, "mnk-3x3-3", w0, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", p0, r1, "mnk-3x3-3", w0, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", p0, r0, "ring-8", w0, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", p0, r0, "mnk-3x3-3", w1, 0, "eval/v1"),
        GameMemoKey(b"\x01\x02", p0, r0, "mnk-3x3-3", w0, 1, "eval/v1"),
        GameMemoKey(b"\x01\x02", p0, r0, "mnk-3x3-3", w0, 0, "eval/v2"),
    ]
    digests = {ref.digest()} | {k.digest() for k in mutated}
    assert len(digests) == 1 + len(mutated)

    # Injectivity against concatenation boundaries.
    k_a = GameMemoKey(b"s", p0, r0, "ab", w0, 0, "c")
    k_b = GameMemoKey(b"s", p0, r0, "a", w0, 0, "bc")
    assert k_a.canonical_bytes() != k_b.canonical_bytes() and k_a.digest() != k_b.digest()

    # Fail closed on missing or invalid identifiers.
    bad_kwargs = [
        dict(state_key=b""),
        dict(state_key=None),
        dict(path_key=b""),
        dict(rng_key=b""),
        dict(rng_key=None),
        dict(rule_id=""),
        dict(rule_id=" mnk"),
        dict(rule_id="a\x1fb"),
        dict(weights_sha256=""),
        dict(weights_sha256="deadbeef"),
        dict(weights_sha256=w0.upper()),
        dict(weights_sha256="g" * 64),
        dict(generation=-1),
        dict(generation=True),
        dict(evaluator_id=""),
        dict(evaluator_id="e\x00v"),
    ]
    base = dict(state_key=b"s", path_key=p0, rng_key=r0, rule_id="mnk-3x3-3", weights_sha256=w0, generation=0, evaluator_id="eval/v1")
    for patch in bad_kwargs:
        with pytest.raises(CachePartitionError):
            GameMemoKey(**{**base, **patch})

    with pytest.raises(CachePartitionError):
        build_game_memo_key(
            state_key=b"s",
            rng_key=r0,
            rule_id="mnk-3x3-3",
            weights_sha256=w0,
            generation=0,
            evaluator_id="eval/v1",
            history_dependent=True,
        )


def test_cross_rule_weight_generation_and_evaluator_collisions_fail_closed():
    w0, w1 = _sample_weights(1.0), _sample_weights(2.0)
    r0 = canonical_rng_key(42, "sp", 0)
    cache = PartitionedGameCache(
        expected_rule_id="mnk-3x3-3",
        expected_weights_sha256=w0,
        expected_generation=3,
        expected_evaluator_id="net/fp32",
    )
    good = GameMemoKey(b"state", None, r0, "mnk-3x3-3", w0, 3, "net/fp32")
    assert cache.evaluate(good, lambda: {"v": 0.25}) == {"v": 0.25}

    for bad in (
        GameMemoKey(b"state", None, r0, "ring-8", w0, 3, "net/fp32"),
        GameMemoKey(b"state", None, r0, "mnk-3x3-3", w1, 3, "net/fp32"),
        GameMemoKey(b"state", None, r0, "mnk-3x3-3", w0, 4, "net/fp32"),
        GameMemoKey(b"state", None, r0, "mnk-3x3-3", w0, 3, "net/fp64"),
    ):
        with pytest.raises(CachePartitionError):
            cache.evaluate(bad, lambda: {"v": 0.9})
    assert cache.stats["rejected_collisions"] == 4

    # Simulated hash/slot collision with differing stored key fails closed.
    spoof = GameMemoKey(b"state", None, r0, "ring-8", w0, 3, "net/fp32")
    cache.inject_raw_for_audit(good.canonical_bytes(), spoof, {"v": -1.0})
    with pytest.raises(CachePartitionError):
        cache.evaluate(good, lambda: {"v": 0.25})

    # Unbound cache partitions cleanly across rule/weight/generation/evaluator.
    shared = PartitionedGameCache()
    k_mnk_g0 = GameMemoKey(b"s", None, r0, "mnk-3x3-3", w0, 0, "e1")
    k_ring_g0 = GameMemoKey(b"s", None, r0, "ring-8", w0, 0, "e1")
    k_mnk_w1 = GameMemoKey(b"s", None, r0, "mnk-3x3-3", w1, 0, "e1")
    k_mnk_g1 = GameMemoKey(b"s", None, r0, "mnk-3x3-3", w0, 1, "e1")
    k_mnk_e2 = GameMemoKey(b"s", None, r0, "mnk-3x3-3", w0, 0, "e2")
    for idx, k in enumerate((k_mnk_g0, k_ring_g0, k_mnk_w1, k_mnk_g1, k_mnk_e2)):
        assert shared.evaluate(k, lambda idx=idx: idx) == idx
    assert len(shared) == 5
    assert shared.drop_rule("ring-8") == 1
    assert shared.drop_weights(w1) == 1
    assert shared.drop_generation(1) == 1
    assert shared.drop_evaluator("e2") == 1
    assert len(shared) == 1 and shared.evaluate(k_mnk_g0, lambda: 999) == 0


def test_zero_same_state_path_contamination_and_auto_separation():
    game, state, path_a, path_b = _mnk_transposition()
    sp = default_game_contract_registry().get_self_play("self_play/mnk_3x3_3_v1")
    w0 = _sample_weights(1.0)
    r0 = canonical_rng_key(7, "ctrl", 0)
    calls = []

    def path_dependent_controller(s, path):
        calls.append(tuple(path))
        return {"arr": np.array([1.0 if path[0] == 0 else -1.0], dtype=np.float32)}

    path_dependent_controller.history_dependent = True  # type: ignore[attr-defined]
    cache = PartitionedGameCache(history_dependent=False)
    ev = GuardedGameEvaluator(
        game,
        path_dependent_controller,
        contract=sp,
        evaluator_id="ctrl/path-dep",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=cache,
    )
    # Automatically inferred history_dependent=True from controller attribute.
    assert ev.history_dependent is True

    # Missing path must fail closed.
    with pytest.raises(CachePartitionError):
        ev(state)

    out_a = ev(state, path=path_a)
    out_b = ev(state, path=path_b)
    assert out_a["arr"].flags.writeable is False
    assert float(out_a["arr"][0]) == 1.0 and float(out_b["arr"][0]) == -1.0
    assert len(cache) == 2 and calls == [path_a, path_b]

    # Repeat calls hit separate cached entries with zero cross-path contamination.
    assert float(ev(state, path=path_a)["arr"][0]) == 1.0
    assert float(ev(state, path=path_b)["arr"][0]) == -1.0
    assert calls == [path_a, path_b] and cache.stats["hits"] == 2

    # Same-state path aliasing without path_key fails closed.
    alias_cache = PartitionedGameCache(history_dependent=False)
    k_pathless = GameMemoKey(game.key(state), None, r0, "mnk-3x3-3", w0, 0, "m1")
    alias_cache.evaluate(k_pathless, lambda: 1.0, observed_path=path_a)
    with pytest.raises(CachePartitionError):
        alias_cache.evaluate(k_pathless, lambda: -1.0, observed_path=path_b)
    with pytest.raises(CachePartitionError):
        alias_cache.evaluate(k_pathless, lambda: 1.0, observed_path=None)
    # Mixing path-keyed and pathless on the same base key fails closed.
    k_pathful = GameMemoKey(game.key(state), canonical_path_key(path_a), r0, "mnk-3x3-3", w0, 0, "m1")
    with pytest.raises(CachePartitionError):
        alias_cache.evaluate(k_pathful, lambda: 1.0)
    assert alias_cache.stats["rejected_aliases"] == 3


def test_ring_transposition_path_separation():
    ring = Ring(8)
    s0 = ring.initial()
    path_a, path_b = (0, 2), (2, 0)
    sa = ring.play(ring.play(s0, path_a[0]), path_a[1])
    sb = ring.play(ring.play(s0, path_b[0]), path_b[1])
    assert sa == sb and ring.key(sa) == ring.key(sb)
    sp_ring = default_game_contract_registry().get_self_play("self_play/ring_8_v1")
    cache = PartitionedGameCache(history_dependent=True)
    ev = GuardedGameEvaluator(
        ring,
        lambda s, p: float(p[0] - p[1]),
        contract=sp_ring,
        evaluator_id="ring_hist/v1",
        weights_sha256=_sample_weights(3.0),
        generation=2,
        rng_key=canonical_rng_key(99, "ring", 0),
        cache=cache,
        history_dependent=True,
    )
    assert ev(sa, path=path_a) == -2.0
    assert ev(sb, path=path_b) == 2.0
    assert len(cache) == 2


def test_zero_unobserved_sibling_branch_reward_leakage():
    game = MNK(3, 3, 3)
    s0 = game.initial()
    legal0 = game.legal(s0)
    guard = SiblingBranchGuard()
    guard.record_branch(episode_id="ep", ply=0, legal_mask=legal0, chosen_action=3, rewards_by_action={3: 0.0})
    assert guard.read_reward("ep", 0, 3) == 0.0
    for sibling in range(game.actions):
        if sibling == 3:
            continue
        with pytest.raises(UnobservedBranchError):
            guard.read_reward("ep", 0, sibling)
    assert guard.blocked_reads == game.actions - 1

    # Rejects multi-branch write, wrong branch write, overwrite, and missing record.
    with pytest.raises(UnobservedBranchError):
        guard.record_branch(episode_id="ep", ply=1, legal_mask=game.legal(game.play(s0, 3)), chosen_action=0, rewards_by_action={0: 0.0, 1: 1.0})
    with pytest.raises(UnobservedBranchError):
        guard.record_branch(episode_id="ep", ply=2, legal_mask=legal0, chosen_action=0, rewards_by_action={1: 1.0})
    with pytest.raises(UnobservedBranchError):
        guard.record_branch(episode_id="ep", ply=0, legal_mask=legal0, chosen_action=4, observed_reward=0.0)
    with pytest.raises(UnobservedBranchError):
        guard.record_branch(episode_id="ep", ply=0, legal_mask=legal0, chosen_action=3, observed_reward=1.0)
    with pytest.raises(UnobservedBranchError):
        guard.read_reward("ep", 99, 0)

    # Cache refuses forbidden nested keys and sibling branch_rewards both enabled and disabled.
    w0 = _sample_weights(1.0)
    r0 = canonical_rng_key(1, "s", 0)
    key = GameMemoKey(game.key(s0), None, r0, "mnk-3x3-3", w0, 0, "e")
    leak_cases = [
        ({"branch_rewards": {0: 0.0, 1: 1.0}}, 0),
        ({"meta": {"branch_rewards": {0: 0.0, 1: 1.0}}}, 0),
        ([{"branch_rewards": {0: 0.0, 1: 1.0}}], 0),
        ({"items": ({"branch_rewards": {1: 1.0}},)}, 0),
        ({"branch_rewards": {0: 0.0, 1: 1.0}}, None),
        ({"meta": {"branch_rewards": {0: 0.0, 1: 1.0}}}, None),
        ([{"branch_rewards": {0: 0.0, 1: 1.0}}], None),
        ({"branch_rewards": {0: 0.0}}, None),
        ({"branch_rewards": [0.0, 1.0]}, 0),
        ({"branch_rewards": []}, None),
        ({"branch_rewards": {False: 0.0}}, 0),
        ({"branch_rewards": {"0": 0.0}}, 0),
        ({"branch_rewards": {0: {"branch_rewards": {1: 1.0}}}}, 0),
        (np.array([{"branch_rewards": {0: 0.0, 1: 1.0}}], dtype=object), 0),
        (np.array([({"branch_rewards": {0: 0.0, 1: 1.0}},)], dtype=[("x", object)]), 0),
        (np.array([({"branch_rewards": {0: 0.0, 1: 1.0}},)], dtype=[("x", object)]), None),
    ]
    from collections import deque

    leak_cases.append((deque([{"branch_rewards": {0: 0.0, 1: 1.0}}]), 0))
    cyclic_leak: dict[str, object] = {}
    cyclic_leak["self"] = cyclic_leak
    cyclic_leak["nested"] = [{"branch_rewards": {0: 0.0, 1: 1.0}}]
    leak_cases.append((cyclic_leak, 0))

    for enabled in (True, False):
        cache = PartitionedGameCache(enabled=enabled)
        for bad_field in sorted(FORBIDDEN_SIGNAL_FIELDS)[:4]:
            with pytest.raises(UnobservedBranchError):
                cache.evaluate(key, lambda f=bad_field: {"meta": {f: 1.0}})
        with pytest.raises(UnobservedBranchError):
            cache.evaluate(key, lambda: np.array([({"sibling_rewards": {1: 1.0}},)], dtype=[("x", object)]), observed_action=0)
        for payload, obs_action in leak_cases:
            with pytest.raises(UnobservedBranchError):
                cache.evaluate(key, lambda p=payload: p, observed_action=obs_action)
        assert cache.stats["rejected_branch_leaks"] == len(leak_cases)
        with pytest.raises(CachePartitionError):
            cache.evaluate(key, lambda: {"branch_rewards": {0: 0.0}}, observed_action=False)
        with pytest.raises(CachePartitionError):
            cache.evaluate(key, lambda: {"branch_rewards": {0: 0.0}}, observed_action=-1)
        assert len(cache) == 0
        # Single matching observed action (nested or top-level) and empty unscoped mapping remain allowed.
        assert cache.evaluate(key, lambda: {"branch_rewards": {0: 0.25}}, observed_action=0) == {
            "branch_rewards": {0: 0.25}
        }
        if enabled:
            with pytest.raises(UnobservedBranchError):
                cache.evaluate(key, lambda: {"branch_rewards": {0: 0.25}}, observed_action=1)
            with pytest.raises(UnobservedBranchError):
                cache.evaluate(key, lambda: {"branch_rewards": {0: 0.25}}, observed_action=None)
            assert cache.stats["rejected_branch_leaks"] == len(leak_cases) + 2
            assert cache.stats["hits"] == 0
            cache.drop_all()
        assert cache.evaluate(key, lambda: {"meta": [{"branch_rewards": {0: 0.5}}]}, observed_action=0) == {
            "meta": [{"branch_rewards": {0: 0.5}}]
        }
        if enabled:
            cache.drop_all()
        assert cache.evaluate(key, lambda: {"branch_rewards": {}}, observed_action=None) == {"branch_rewards": {}}
        if enabled:
            cache.drop_all()
        cyclic_clean: dict[str, object] = {"value": 0.0}
        cyclic_clean["self"] = cyclic_clean
        assert cache.evaluate(key, lambda: cyclic_clean, observed_action=None)["value"] == 0.0
        if enabled:
            cache.drop_all()
        # Structured object-dtype ndarray inner arrays must be frozen read-only.
        struct_val = np.array([(np.array([1.0, 2.0], dtype=np.float32),)], dtype=[("x", object)])
        frozen_struct = cache.evaluate(key, lambda: struct_val, observed_action=0)
        assert frozen_struct["x"][0].flags.writeable is False
        if enabled:
            cache.drop_all()


def test_pure_evaluator_fallback_when_exact_memo_disabled():
    game, state, _, _ = _mnk_transposition()
    sp = default_game_contract_registry().get_self_play("self_play/mnk_3x3_3_v1")
    w0 = weights_digest(b"exact-negamax-mnk-3x3-3")
    r0 = canonical_rng_key(123, "eval", 0)
    truth = float(solve(game, state, table={})[0])
    pure_calls = 0

    def pure_fn(s):
        nonlocal pure_calls
        pure_calls += 1
        return float(solve(game, s, table={})[0])

    memo_off = PartitionedGameCache(enabled=False)
    ev_off = GuardedGameEvaluator(
        game,
        lambda s: 999.0,  # would be visibly wrong if memo path ran
        pure_evaluator=pure_fn,
        contract=sp,
        evaluator_id="negamax/v1",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=memo_off,
    )
    assert ev_off(state) == truth
    assert ev_off(state) == truth
    assert pure_calls == 2 and len(memo_off) == 0
    assert memo_off.stats["bypasses"] == 2 and memo_off.stats["pure_evals"] == 2

    # cache=None also falls back directly to pure_evaluator.
    ev_none = GuardedGameEvaluator(
        game,
        lambda s: 999.0,
        pure_evaluator=pure_fn,
        contract=sp,
        evaluator_id="negamax/v1",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=None,
    )
    assert ev_none(state) == truth and pure_calls == 3

    # cache=None must still enforce forbidden-field and branch_rewards cleanliness checks.
    ev_none_leak = GuardedGameEvaluator(
        game,
        lambda s: {"v": 0.0},
        pure_evaluator=lambda s: {"v": 0.0, "branch_rewards": {0: 0.0, 1: 1.0}},
        contract=sp,
        evaluator_id="negamax/v1",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=None,
    )
    with pytest.raises(UnobservedBranchError):
        ev_none_leak(state, observed_action=0)
    with pytest.raises(UnobservedBranchError):
        ev_none_leak(state, observed_action=None)
    with pytest.raises(CachePartitionError):
        ev_none_leak(state, observed_action=False)
    ev_none_forbid = GuardedGameEvaluator(
        game,
        lambda s: {"v": 0.0},
        pure_evaluator=lambda s: np.array([({"sibling_rewards": {1: 1.0}},)], dtype=[("x", object)]),
        contract=sp,
        evaluator_id="negamax/v1",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=None,
    )
    with pytest.raises(UnobservedBranchError):
        ev_none_forbid(state, observed_action=0)

    # cross_check_with_pure catches poisoned memo entry and drops cache.
    memo_on = PartitionedGameCache(enabled=True)
    ev_bad = GuardedGameEvaluator(
        game,
        lambda s: -truth if truth != 0.0 else 0.5,
        pure_evaluator=pure_fn,
        contract=sp,
        evaluator_id="negamax/v1",
        weights_sha256=w0,
        generation=0,
        rng_key=r0,
        cache=memo_on,
    )
    with pytest.raises(CacheCorrupt):
        ev_bad.cross_check_with_pure(state)
    assert len(memo_on) == 0


def test_import_hygiene_and_defaults():
    assert policies.DEFAULT == "direct" and policies.DEFAULT_STYLE == "mlp"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, clipr_net; print('torch' in sys.modules, 'clipr_net.game_contract' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "False False", probe.stderr
    probe2 = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, clipr_net.game_contract; print('torch' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe2.stdout.strip() == "False", probe2.stderr


def test_evidence_json_matches_deterministic_generator():
    assert EVIDENCE.is_file(), "run python -B -m clipr_net.game_contract --out production/evidence/G01/game_contract.json"
    raw = EVIDENCE.read_bytes()
    assert len(raw) < 200 * 1024
    expected = (json.dumps(build_contract_evidence(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    assert raw == expected
    data = json.loads(raw.decode("utf-8"))
    assert data["transposition_check"]["same_state_path_contamination"] == 0
    assert data["transposition_check"]["pathless_aliasing_blocked"] is True
    assert data["sibling_branch_check"]["unobserved_sibling_reward_leaks"] == 0
    assert data["identifier_partitioning"]["all_seven_fields_partition"] is True
    assert data["pure_evaluator_fallback"]["memo_off_matches_pure"] is True
    assert data["pure_evaluator_fallback"]["memo_off_entries"] == 0
