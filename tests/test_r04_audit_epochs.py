"""R04 audit-epoch evidence: separating guard withdrawal from randomized re-entry.

This file is a pytest module and a command line tool. It replays the
deterministic R04 guard/re-entry scenario (three withdrawal cycles, five audit
epochs with injected protocol errors, 200-owner null false-reset check, and
MismatchMonitor licence bound) and writes or verifies
``production/evidence/R04/audit_epochs.json`` (schema
``clipr-net/r04-audit-epochs/1``)::

    python tests/test_r04_audit_epochs.py --write production/evidence/R04/audit_epochs.json
    python tests/test_r04_audit_epochs.py --check production/evidence/R04/audit_epochs.json

``--check`` exits 0 only if the file holds exactly ``render(build())``;
otherwise it prints the first differing key path and exits 1. The output
contains no timestamps, paths, host names, versions or OS messages.

Conventions:

* floats are rounded to 12 decimal places via ``round(float(x), 12)``, and
  NumPy scalars are converted to plain Python ``int``, ``float`` or ``bool``;
* ``reconstructions`` counts executions of ``clipr_net.reuse.conditional``
  via a temporary spy restored in ``finally``;
* the censored epoch (``missing_bit``) records ``gain``, ``radius`` and
  ``lower_net`` from ``evidence()`` right before ``abort()``, with
  ``next_scope`` and ``refused`` set to ``null``;
* any later node that intentionally changes ``reuse``, ``decision``, ``locked``
  or ``policies`` must regenerate ``production/evidence/R04/audit_epochs.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from clipr_net import policies
from clipr_net import reuse as reuse_module
from clipr_net.contract import ContractError
from clipr_net.decision import CUBE
from clipr_net.gate import MismatchMonitor
from clipr_net.policies import Policy
from clipr_net.reentry import GuardReentry

SCHEMA = "clipr-net/r04-audit-epochs/1"
EVIDENCE = Path(__file__).resolve().parents[1] / "production" / "evidence" / "R04" / "audit_epochs.json"

POLICY_NAME = "guard"
POLICY_SEED = 4
OWNER_SEED = 2004
ALPHA = 0.05
PROBES_PER_ARM = 128
DEVIATED_CONTEXTS = (4, 12, 14, 16, 18, 22, 30, 32, 36, 38, 40, 48, 50, 54, 56, 60)
HONEST_CONTEXTS = tuple(c for c in range(0, 64, 2) if c not in DEVIATED_CONTEXTS)
HIGH_SCORE = 0.9
OTHER_SCORE = 0.5
EPOCH_SIZE = 64
DELAY = 2
ARMS = {"direct": 0, "challenger": 1}
AUDIT_COST = 0.02
NULL_OWNERS = 200
NULL_MAX_EPOCHS = 4
NULL_DESIGN_SEED_BASE = 30000
NULL_ENV_SEED = 40000

EPOCH_SPECS = (
    ("opposite_sign", 0.05, "direct"),
    ("cost_only", 0.90, "challenger"),
    ("missing_bit", 0.05, "challenger"),
    ("duplicates_then_pass", 0.05, "challenger"),
    ("compound_reentry", 0.05, "challenger"),
)

REJECTION_KEYS = ("duplicate_response", "repeated_issue", "stale_ticket", "late_response")


def _r(value):
    return round(float(value), 12)


def _guard_inputs():
    x = np.tile(CUBE, (4, 2)).astype(np.int64)
    scores = np.full((4, 64), OTHER_SCORE, dtype=np.float64)
    scores[0, list(HONEST_CONTEXTS)] = HIGH_SCORE
    bits = np.zeros((4, PROBES_PER_ARM), dtype=np.int64)
    bits[0] = np.isin(x[0], HONEST_CONTEXTS).astype(np.int64)
    bits[1:, :64] = 1
    return x, scores, bits


def _exact_upper_tail_threshold(n, prob, alpha_cap):
    """Smallest c in 0..n+1 such that P(Bin(n, prob) >= c) <= alpha_cap."""
    p, q = prob.numerator, prob.denominator
    r = q - p
    total = pow(q, n)
    target = (alpha_cap.numerator * total) // alpha_cap.denominator
    term = pow(p, n)
    tail = term
    c = n + 1
    k = n
    while tail <= target:
        c = k
        if k == 0:
            break
        term = term * k * r // ((n - k + 1) * p)
        tail += term
        k -= 1
    return c


def _exact_coin_region(n):
    """Two-sided level-0.001 acceptance region [lo, hi] of Bin(n, 1/2)."""
    total = 1 << n
    cum = 0
    a = -1
    for k in range(n + 1):
        cum += math.comb(n, k)
        if cum * 2000 <= total:
            a = k
        else:
            break
    lo = a + 1
    return [int(lo), int(n - lo)]


class _ReconSpy:
    def __init__(self):
        self.count = 0
        self._orig = None

    def __enter__(self):
        self._orig = reuse_module.conditional

        def wrapped(*args, **kwargs):
            self.count += 1
            return self._orig(*args, **kwargs)

        reuse_module.conditional = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        reuse_module.conditional = self._orig
        return False


def _run_block(policy, scores, x, bits, t, spy):
    before = spy.count
    _, diag = policy.table(scores, x, bits, t)
    recon = spy.count - before
    return dict(
        block=int(t),
        withdrawn=bool(diag["withdrawn"]),
        calls=int(diag["calls"]),
        hits=int(diag["hits"]),
        reconstructions=int(recon),
        contrast=_r(diag["contrast"]),
    )


def _run_cycle(cycle_num, policy, scores, x, bits, start_block, spy):
    scope_at_start = policy.guard_scope
    blocks = [_run_block(policy, scores, x, bits, start_block + i, spy) for i in range(3)]
    b1, b2, b3 = blocks
    if not (
        not b1["withdrawn"] and b1["calls"] == 1 and b1["hits"] == 0 and b1["reconstructions"] == 1
        and not b2["withdrawn"] and b2["calls"] == 0 and b2["hits"] == 1 and b2["reconstructions"] == 0
        and b3["withdrawn"] and b3["calls"] == 0 and b3["reconstructions"] == 0
    ):
        raise RuntimeError(f"R04 scenario precondition: cycle {cycle_num} got {blocks}")
    cycle = dict(cycle=int(cycle_num), withdrawal_block=int(b3["block"]), blocks=blocks)
    phase = dict(
        phase=f"cycle-{cycle_num}",
        first_block=int(start_block),
        last_block=int(start_block + 2),
        scope_at_start=scope_at_start,
        scope_at_end=policy.guard_scope,
        withdrawn_blocks=sum(int(b["withdrawn"]) for b in blocks),
        ordinary_paid_calls=sum(b["calls"] for b in blocks),
        reconstructions=sum(b["reconstructions"] for b in blocks),
    )
    return cycle, phase, blocks


def _bit_for(rule, ticket):
    if rule == "challenger":
        return int(ticket.action == ticket.challenger)
    return int(ticket.action == ticket.direct)


def _inject(owner, kind, fn, rejected, messages):
    before = owner.evidence()
    try:
        fn()
    except ContractError as exc:
        if owner.evidence() != before:
            return False
        rejected[kind] += 1
        messages[kind].append(str(exc))
        return True
    return False


def _run_null(x, scores, bits):
    env = np.random.default_rng(NULL_ENV_SEED)
    epochs_run = 0
    false_resets = 0
    with _ReconSpy() as spy:
        for i in range(NULL_OWNERS):
            q = Policy(POLICY_NAME, seed=POLICY_SEED)
            _run_cycle(i + 1, q, scores, x, bits, 1, spy)
            owner = GuardReentry(q, seed=NULL_DESIGN_SEED_BASE + i, alpha=ALPHA)
            now = 3
            for _ in range(NULL_MAX_EPOCHS):
                start = now + 1
                owner.begin(now=now, start=start, size=EPOCH_SIZE, delay=DELAY, cost=0.0, audit_cost=0.0)
                tickets = []
                for t in range(start, start + EPOCH_SIZE + DELAY):
                    idx = t - DELAY - start
                    if 0 <= idx < EPOCH_SIZE:
                        owner.observe(tickets[idx], t, int(env.integers(2)))
                    if t - start < EPOCH_SIZE:
                        tickets.append(owner.issue(t, ARMS["direct"], ARMS["challenger"]))
                epochs_run += 1
                res = owner.finish()
                now = start + EPOCH_SIZE + DELAY - 1
                if res["reset"]:
                    false_resets += 1
                    break
    reject_at = _exact_upper_tail_threshold(NULL_OWNERS, Fraction(1, 20), Fraction(1, 1000))
    return dict(
        owners=NULL_OWNERS,
        max_epochs=NULL_MAX_EPOCHS,
        size=EPOCH_SIZE,
        delay=DELAY,
        cost=0.0,
        audit_cost=0.0,
        epochs_run=int(epochs_run),
        false_resets=int(false_resets),
        reject_at=int(reject_at),
    )


def _run_licence():
    m = MismatchMonitor(policies.TOLERANCE, policies.ALPHA)
    state_149 = None
    for _ in range(149):
        state_149 = m.add(False)
    state_150 = m.add(False)

    clean_needed = None
    fresh = MismatchMonitor(policies.TOLERANCE, policies.ALPHA)
    for n in range(1, 1001):
        if fresh.add(False) == "licensed":
            clean_needed = n
            break
    analytic = math.ceil(math.log(1.0 / policies.ALPHA) / (m.lam * (policies.TOLERANCE - m.lam / 8.0)))
    return dict(
        tolerance=float(policies.TOLERANCE),
        alpha=float(policies.ALPHA),
        lam=_r(m.lam),
        window=int(m.window),
        alarm=int(m.alarm),
        state_after_149=str(state_149),
        state_after_150=str(state_150),
        clean_audits_needed=int(clean_needed),
        analytic_clean_audits_needed=int(analytic),
    )


def build():
    x, scores, bits = _guard_inputs()
    policy = Policy(POLICY_NAME, seed=POLICY_SEED)
    owner = GuardReentry(policy, seed=OWNER_SEED, alpha=ALPHA)

    cycles = []
    phases = []
    epochs = []
    all_blocks = []
    epoch_tickets = {}
    phase_blocks = {}

    next_block = 1
    with _ReconSpy() as spy:
        def record_cycle(cycle_num):
            nonlocal next_block
            cycle, phase, blocks = _run_cycle(cycle_num, policy, scores, x, bits, next_block, spy)
            cycles.append(cycle)
            phases.append(phase)
            phase_blocks[phase["phase"]] = blocks
            all_blocks.extend(blocks)
            next_block += 3

        def record_epoch(epoch_num, case, cost, rule):
            nonlocal next_block
            start = next_block
            scope_at_start = policy.guard_scope
            owner.begin(now=start - 1, start=start, size=EPOCH_SIZE, delay=DELAY, cost=cost, audit_cost=AUDIT_COST)
            tickets = []
            blocks = []
            first_positive_prefix = None
            rejected = {k: 0 for k in REJECTION_KEYS}
            rejection_messages = {k: [] for k in REJECTION_KEYS}
            left_state = True

            for t in range(start, start + EPOCH_SIZE + DELAY):
                blocks.append(_run_block(policy, scores, x, bits, t, spy))
                idx = t - DELAY - start
                if 0 <= idx < EPOCH_SIZE and not (case == "missing_bit" and idx == 40):
                    owner.observe(tickets[idx], t, _bit_for(rule, tickets[idx]))
                    ev = owner.evidence()
                    if first_positive_prefix is None and ev["lower_net"] is not None and ev["lower_net"] > 0:
                        first_positive_prefix = int(ev["prefix"])
                if t - start < EPOCH_SIZE:
                    tickets.append(owner.issue(t, ARMS["direct"], ARMS["challenger"]))

                if case == "missing_bit" and t == start + 43:
                    left_state = _inject(
                        owner, "late_response",
                        lambda: owner.observe(tickets[40], t, _bit_for(rule, tickets[40])),
                        rejected, rejection_messages,
                    ) and left_state
                elif case == "duplicates_then_pass":
                    if t == start + 6:
                        left_state = _inject(
                            owner, "repeated_issue",
                            lambda: owner.issue(start + 5, ARMS["direct"], ARMS["challenger"]),
                            rejected, rejection_messages,
                        ) and left_state
                    elif t == start + 7:
                        left_state = _inject(
                            owner, "duplicate_response",
                            lambda: owner.observe(tickets[5], t, _bit_for(rule, tickets[5])),
                            rejected, rejection_messages,
                        ) and left_state
                    elif t == start + 10:
                        stale = epoch_tickets[3][0]
                        left_state = _inject(
                            owner, "stale_ticket",
                            lambda: owner.observe(stale, t, 1),
                            rejected, rejection_messages,
                        ) and left_state
                elif case == "compound_reentry" and t == start + 10:
                    stale = epoch_tickets[4][0]
                    left_state = _inject(
                        owner, "stale_ticket",
                        lambda: owner.observe(stale, t, 1),
                        rejected, rejection_messages,
                    ) and left_state

            epoch_tickets[epoch_num] = tickets
            finish_refused = False
            if case == "missing_bit":
                try:
                    owner.finish()
                except ContractError:
                    finish_refused = True
                else:
                    raise RuntimeError("R04 scenario precondition: missing_bit finish() did not refuse")
                ev = owner.evidence()
                closed = owner.abort()
                next_scope = None
                refused = None
                aborted = bool(closed["aborted"])
                reset = bool(closed["reset"])
                outcome = "censored"
            else:
                ev = owner.finish()
                closed = ev
                next_scope = ev["next_scope"]
                refused = ev["refused"]
                aborted = False
                reset = bool(ev["reset"])
                outcome = "reset" if reset else ("refused" if refused is not None else "failed")

            counters = owner.counters
            ordinary_calls = sum(b["calls"] for b in blocks)
            recon = sum(b["reconstructions"] for b in blocks)
            phase_name = f"epoch-{epoch_num}"
            phase = dict(
                phase=phase_name,
                first_block=int(start),
                last_block=int(start + EPOCH_SIZE + DELAY - 1),
                scope_at_start=scope_at_start,
                scope_at_end=policy.guard_scope,
                withdrawn_blocks=sum(int(b["withdrawn"]) for b in blocks),
                ordinary_paid_calls=int(ordinary_calls),
                reconstructions=int(recon),
            )
            phases.append(phase)
            phase_blocks[phase_name] = blocks
            all_blocks.extend(blocks)
            next_block = start + EPOCH_SIZE + DELAY

            epochs.append(dict(
                case=case,
                epoch=int(epoch_num),
                scope=str(ev["scope"]),
                start=int(start),
                size=EPOCH_SIZE,
                delay=DELAY,
                cost=float(cost),
                audit_cost=AUDIT_COST,
                issued=int(ev["issued"]),
                responses=int(ev["responses"]),
                prefix=int(ev["prefix"]),
                differing=sum(int(tk.direct != tk.challenger) for tk in tickets),
                treatments_1=sum(int(tk.treatment == 1) for tk in tickets),
                gain=_r(ev["gain"]),
                radius=_r(ev["radius"]),
                lower_net=_r(ev["lower_net"]),
                gain_minus_radius=_r(ev["gain"] - ev["radius"]),
                epoch_alpha=_r(closed["epoch_alpha"]),
                first_positive_prefix=first_positive_prefix,
                outcome=outcome,
                reset=reset,
                aborted=aborted,
                finish_refused=bool(finish_refused),
                next_scope=next_scope,
                refused=refused,
                rejected=rejected,
                rejection_messages=rejection_messages,
                rejections_left_state=bool(left_state),
                single_read=all(
                    tk.direct != tk.challenger
                    and tk.treatment_probability == 0.5
                    and tk.action == (tk.challenger if tk.treatment else tk.direct)
                    for tk in tickets
                ),
                withdrawn_after=bool(policy.withdrawn),
                alpha_spent_after=_r(counters["alpha_spent"]),
                audit_reads_after=int(counters["audit_reads_issued"]),
                ordinary_paid_calls=int(ordinary_calls),
                reconstructions=int(recon),
            ))

        record_cycle(1)
        record_epoch(1, *EPOCH_SPECS[0])
        record_epoch(2, *EPOCH_SPECS[1])
        record_epoch(3, *EPOCH_SPECS[2])
        record_epoch(4, *EPOCH_SPECS[3])
        record_cycle(2)
        record_epoch(5, *EPOCH_SPECS[4])
        record_cycle(3)

    null = _run_null(x, scores, bits)
    licence = _run_licence()
    counters = owner.counters
    audit_reads = int(counters["audit_reads_issued"])
    coin_region = _exact_coin_region(audit_reads)
    treatments_1 = sum(ep["treatments_1"] for ep in epochs)

    totals = dict(
        blocks=len(all_blocks),
        withdrawals=len(cycles),
        resets=sum(int(ep["reset"]) for ep in epochs),
        epochs=len(epochs),
        audit_reads=audit_reads,
        audit_cost=_r(counters["audit_cost"]),
        alpha_spent=_r(counters["alpha_spent"]),
        ordinary_paid_calls=sum(b["calls"] for b in all_blocks),
        ordinary_paid_calls_while_withdrawn=sum(b["calls"] for b in all_blocks if b["withdrawn"]),
        reconstructions=sum(b["reconstructions"] for b in all_blocks),
        reconstructions_while_withdrawn=sum(b["reconstructions"] for b in all_blocks if b["withdrawn"]),
        treatments_1=int(treatments_1),
        coin_region=coin_region,
    )

    by_case = {ep["case"]: ep for ep in epochs}
    epoch_phases = [ph for ph in phases if ph["phase"].startswith("epoch-")]
    phase_index = {ph["phase"]: i for i, ph in enumerate(phases)}

    expected_rejected = {
        1: dict(duplicate_response=0, repeated_issue=0, stale_ticket=0, late_response=0),
        2: dict(duplicate_response=0, repeated_issue=0, stale_ticket=0, late_response=0),
        3: dict(duplicate_response=0, repeated_issue=0, stale_ticket=0, late_response=1),
        4: dict(duplicate_response=1, repeated_issue=1, stale_ticket=1, late_response=0),
        5: dict(duplicate_response=0, repeated_issue=0, stale_ticket=1, late_response=0),
    }

    used_before_4 = {ph["scope_at_start"] for ph in phases[: phase_index["epoch-4"] + 1]}
    used_before_5 = set(used_before_4) | {epochs[3]["next_scope"], phases[phase_index["epoch-5"]]["scope_at_start"]}
    ep4_next = epochs[3]["next_scope"]
    ep5_next = epochs[4]["next_scope"]

    failed_keep_direct = True
    for ep in epochs:
        if not ep["reset"]:
            next_phase = phases[phase_index[f"epoch-{ep['epoch']}"] + 1]
            first_block = phase_blocks[next_phase["phase"]][0]
            if not (ep["withdrawn_after"] and first_block["withdrawn"] and first_block["calls"] == 0):
                failed_keep_direct = False
                break

    criteria = dict(
        zero_ordinary_paid_calls_from_withdrawal=(
            all(b["calls"] == 0 and b["reconstructions"] == 0 for b in all_blocks if b["withdrawn"])
            and all(c["blocks"][2]["withdrawn"] for c in cycles)
        ),
        audits_metered_separately=(
            totals["audit_reads"] == sum(ep["issued"] for ep in epochs)
            and all(ph["ordinary_paid_calls"] == 0 and ph["reconstructions"] == 0 for ph in epoch_phases)
            and totals["audit_cost"] == _r(totals["audit_reads"] * AUDIT_COST)
        ),
        reset_only_on_complete_positive=(
            all(
                ep["reset"] == (ep["prefix"] == ep["size"] and ep["lower_net"] > 0 and not ep["aborted"])
                for ep in epochs
            )
            and totals["resets"] == 2
        ),
        interim_positive_not_enough=(
            by_case["missing_bit"]["prefix"] < by_case["missing_bit"]["size"]
            and by_case["missing_bit"]["lower_net"] > 0
            and by_case["missing_bit"]["finish_refused"]
            and by_case["missing_bit"]["aborted"]
            and not by_case["missing_bit"]["reset"]
        ),
        failed_epochs_keep_direct=failed_keep_direct,
        alpha_never_returned=all(
            ep["alpha_spent_after"] == _r(ALPHA * ep["epoch"] / (ep["epoch"] + 1)) for ep in epochs
        ),
        rejections_leave_state=(
            all(ep["rejections_left_state"] for ep in epochs)
            and all(ep["rejected"] == expected_rejected[ep["epoch"]] for ep in epochs)
        ),
        single_read_per_tick=all(ep["single_read"] and ep["issued"] == ep["size"] for ep in epochs),
        coins_balanced=coin_region[0] <= treatments_1 <= coin_region[1],
        opposite_sign_and_cost_only_rejected=(
            by_case["opposite_sign"]["gain"] < 0
            and not by_case["opposite_sign"]["reset"]
            and by_case["cost_only"]["gain_minus_radius"] > 0
            and by_case["cost_only"]["lower_net"] <= 0
            and not by_case["cost_only"]["reset"]
        ),
        compound_reentry=(
            epochs[3]["reset"]
            and epochs[4]["reset"]
            and ep4_next is not None
            and ep5_next is not None
            and ep4_next not in used_before_4
            and ep5_next not in used_before_5
            and ep4_next != ep5_next
            and cycles[1]["withdrawal_block"] is not None
            and cycles[2]["withdrawal_block"] is not None
        ),
        null_false_entries_within_bound=null["false_resets"] < null["reject_at"],
        licence_criterion_unchanged=(
            licence["state_after_149"] == "probation"
            and licence["state_after_150"] == "licensed"
            and licence["clean_audits_needed"] == 150
            and licence["alarm"] == 7
        ),
    )
    criteria = {name: bool(value) for name, value in criteria.items()}

    inputs_section = dict(
        policy=POLICY_NAME,
        policy_seed=POLICY_SEED,
        owner_seed=OWNER_SEED,
        alpha=ALPHA,
        probes_per_arm=PROBES_PER_ARM,
        deviated_contexts=list(DEVIATED_CONTEXTS),
        high_score=HIGH_SCORE,
        other_score=OTHER_SCORE,
        epoch_size=EPOCH_SIZE,
        delay=DELAY,
        arms=dict(ARMS),
        audit_cost=AUDIT_COST,
        epoch_costs={case: float(cost) for case, cost, _ in EPOCH_SPECS},
        null=dict(
            owners=NULL_OWNERS,
            max_epochs=NULL_MAX_EPOCHS,
            design_seed_base=NULL_DESIGN_SEED_BASE,
            environment_seed=NULL_ENV_SEED,
        ),
    )

    return dict(
        schema=SCHEMA,
        node="R04",
        generator="tests/test_r04_audit_epochs.py",
        inputs=inputs_section,
        cycles=cycles,
        phases=phases,
        epochs=epochs,
        null=null,
        licence=licence,
        totals=totals,
        criteria=criteria,
        verdict="PASS" if all(criteria.values()) else "FAIL",
    )


def render(data):
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True) + "\n"


def first_difference(old, new, path="$"):
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            if key not in old or key not in new:
                return f"{path}.{key}"
            found = first_difference(old[key], new[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return path
        for i, (a, b) in enumerate(zip(old, new)):
            found = first_difference(a, b, f"{path}[{i}]")
            if found:
                return found
        return None
    return None if type(old) is type(new) and old == new else path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Replay the R04 audit-epoch scenario and write or check the evidence.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="PATH", help="write render(build()) to PATH")
    mode.add_argument("--check", metavar="PATH", help="exit 0 iff PATH holds exactly render(build())")
    opts = parser.parse_args(argv)
    text = render(build())
    if opts.write:
        path = Path(opts.write)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("ascii"))
        return 0
    path = Path(opts.check)
    try:
        old = path.read_bytes()
    except OSError:
        print("$ (no file)")
        return 1
    if old == text.encode("ascii"):
        return 0
    try:
        print(first_difference(json.loads(old), json.loads(text)) or "$ (formatting)")
    except ValueError:
        print("$ (not JSON)")
    return 1


@pytest.fixture(scope="module")
def evidence():
    return build()


def test_r04_criteria_hold(evidence):
    assert evidence["criteria"] and all(value is True for value in evidence["criteria"].values()), evidence["criteria"]
    assert evidence["verdict"] == "PASS"


def test_r04_matches_committed_evidence(evidence):
    if not EVIDENCE.is_file():
        pytest.skip("the committed evidence is not part of this tree")
    committed = json.loads(EVIDENCE.read_text(encoding="ascii"))
    fresh = json.loads(render(evidence))
    assert set(committed) == set(fresh)
    for key in sorted(fresh):
        assert committed[key] == fresh[key], first_difference(committed[key], fresh[key], f"$.{key}")


if __name__ == "__main__":
    sys.exit(main())
