"""Regression examples for the independent review of QUARTZ decisions and receipts."""
from itertools import groupby
import importlib.util
from pathlib import Path

import pytest

from clipr_net.contract import ContractError
from clipr_net.quartz_cpu import DelayedAuditLedger, TelemetryRecord, build_prefix_training_samples


def _study():
    path = Path(__file__).resolve().parents[1] / "studies/games/quartz_2x2.py"
    spec = importlib.util.spec_from_file_location("rc2_quartz_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FirstLegal:
    def configure(self, *args, **kwargs):
        pass

    def move(self, _, *, moves, **kwargs):
        return {"move": min(set(range(9)) - set(moves)), "root_value": 0.4, "sims_total": 64}


def test_rollout_credit_and_outcome_frame():
    study = _study().g04_study
    rows, _, ticks = study._collect_quartz_games(_FirstLegal())
    assert ticks == len(rows) == 210
    total = [0, 0, 0]
    for _, records in groupby(rows, key=lambda x: x["game_id"]):
        records = list(records)
        moves = tuple(records[-1]["move_path"]) + (records[-1]["chosen_move"],)
        # Compute winners from occupied cells independently of MNK.outcome.
        lines = ("012", "345", "678", "036", "147", "258", "048", "246")
        victors = [i for i in (0, 1) if any(set(map(int, line)) <= set(moves[i::2]) for line in lines)]
        assert len(victors) <= 1
        total[victors[0] if victors else 2] += 1
        for ply, row in enumerate(records, start=1):
            assert row["move_path"] == moves[:ply]
            assert row["chosen_move"] == moves[ply]
            assert row["proposed_move"] == min(set(range(9)) - set(moves[:ply]))
            assert row["propensity"] == 1.0 / (9 - ply)
            z = 0 if not victors else (1 if ply % 2 in victors else -1)
            assert row["released_outcome"] == z
            assert row["audit_error_bit"] == int(abs(z - 0.4) > 0.9)
            assert row["audit_withdraw_label"] == int(abs(z - 0.4) > 1.05)
            assert row["release_tick"] > row["game_end_tick"] > row["issued_tick"]
    assert total == [27, 4, 1]
    assert sum(r["chosen_move"] != r["proposed_move"] for r in rows) == 155
    assert study._run_delayed_censoring(rows, 147)["passed"]


def _receipt(**updates):
    r = dict(game_id="g", issued_tick=1, ply=1, legal_count=8, root_value=0.,
             sims_total=64, early_stopped=False, block0_overrun=False,
             deadline_miss=False, wall_ms=1., move_path=(0,), game_end_tick=8,
             release_tick=9, audit_error_bit=0, chosen_move=1, propensity=0.125)
    return {**r, **updates}


@pytest.mark.parametrize("invalid", [
    dict(chosen_move=0), dict(chosen_move=9), dict(proposed_move=0),
    dict(legal_count=9), dict(move_path=()), dict(rule_id="unknown"),
    dict(move_path=(0, 0), ply=2, legal_count=7),
    dict(move_path=(0, 3, 1, 4, 2), ply=5, legal_count=4, chosen_move=5),
])
def test_illegal_telemetry_rejected_before_credit(invalid):
    ledger = DelayedAuditLedger()
    bad = TelemetryRecord.from_mapping(_receipt(**invalid))
    with pytest.raises(ContractError):
        ledger.record_issued(bad)
    assert ledger.stats(now_tick=9)["issued_count"] == 0
    assert ledger.released_history == [] and ledger.audit_err_ema == 0
    with pytest.raises(ContractError):
        build_prefix_training_samples([bad], cutoff_tick=9)
    ledger.record_issued(_receipt())
    assert not ledger.read_outcome_at(1, now_tick=8)["released"]
    assert [rec.chosen_move for rec in ledger.release_ready(9)] == [1]
    assert ledger.release_ready(10) == []


def test_matching_requires_exact_board_and_checks_coverage():
    q = _study()
    row = dict(board_key="100000000:p2", move=4, rv=0.3, way="gpu", iters=64)
    a = {"move_trace": {"x": row}}
    for key in ("010000000:p2", "100000000:p1", ""):
        b = {"move_trace": {"x": dict(row, board_key=key)}}
        m = q._trace_agreement(a, b)
        assert m["common_states"] == 0 and m["move_match_rate"] is None
        assert not m["full_state_coverage"]
    b = {"move_trace": {"x": dict(row, rv=None), "y": row}}
    m = q._trace_agreement(a, b)
    assert m["common_states"] == 1 and m["move_match_rate"] == 1
    assert not m["full_state_coverage"] and m["unmatched_slots"] == 1
    assert m["rv_pairs"] == 0 and m["max_rv_diff"] is None
    assert q._trace_agreement(a, a)["full_state_coverage"]


def test_game_pairs_reject_duplicates_and_align_by_slot():
    q = _study()
    r = dict(opponent="o", opening_idx=0, arm_color=1, score=1.0)
    s = dict(r, arm_color=2, score=0.0)
    a = {"slot_records": [r, s]}
    assert q._slot_deltas(a, {"slot_records": [s, r]}) == [0, 0]
    for vals in ([r], [r, r], [dict(r, opponent="x"), s]):
        with pytest.raises(ValueError):
            q._slot_deltas(a, {"slot_records": vals})
