"""P6. The comparison runner agrees with the archived trials and the audit with direct sums."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

STUDY = Path(__file__).resolve().parents[1] / "studies" / "production"
pytestmark = pytest.mark.skipif(not STUDY.is_dir(), reason="needs the source checkout")
sys.path.insert(0, str(STUDY))
torch.set_num_threads(1)


@pytest.fixture(scope="module")
def streams():
    import run

    return {r["policy"]: r for r in run.fixed_streams(8311, "mux", "mlp", 2)}


def gates(rec):
    return [r.get("gate", {}) for r in rec["rows"][:-1]]


def test_shared_fits_reproduce_the_archived_trials(streams):
    from clipr_net import reuse

    for mode in ("direct", "always", "proxy", "fresh", "ttl", "reuse", "cv"):
        old = reuse.trial(8311, "mux", "mlp", mode, steps=2)
        assert [(r["hits"], r["table"]) for r in old["rows"]] == [
            (r["hits"], r["table"]) for r in streams[mode]["rows"]
        ], mode
    slow = reuse.trial(8311, "mux", "mlp", "direct", steps=6)
    assert [r["table"] for r in slow["rows"]] == [r["table"] for r in streams["direct3"]["rows"]]


def test_new_policies_keep_their_definitions(streams):
    fresh, forever, rand = gates(streams["fresh"]), gates(streams["forever"]), gates(streams["random"])
    assert sum(g["requests"] for g in fresh) > 0
    # the random control asks for exactly as many contexts as the gate did
    assert [g["active"] for g in rand] == [g["active"] for g in fresh]
    assert all(g["hits"] == 0 for g in rand + fresh)
    # forever pays for a key once; fresh pays every time it is requested
    assert [g["requests"] for g in forever] == [g["requests"] for g in fresh]
    assert sum(g["calls"] for g in forever) <= sum(g["calls"] for g in fresh)
    assert all(g["calls"] + g["hits"] == g["requests"] for g in forever)
    # without a licence nothing crosses a refit, so the decisions are the fresh ones
    lic = gates(streams["licensed"])
    if all(g["state"] != "licensed" for g in lic):
        assert all(g["hits"] == 0 for g in lic)
        assert [r["table"] for r in streams["licensed"]["rows"]] == [r["table"] for r in streams["fresh"]["rows"]]
    # the guard is the archived reuse policy until it withdraws
    guard = gates(streams["guard"])
    if not any(g["withdrawn"] for g in guard):
        assert [r["table"] for r in streams["guard"]["rows"]] == [r["table"] for r in streams["reuse"]["rows"]]


def test_forever_pays_once_and_random_draws_do_not_depend_on_the_data():
    from policies import Policy

    from clipr_net.decision import CUBE

    x = np.tile(CUBE, (4, 2))
    y = np.zeros_like(x)
    y[0] = x[0] % 2 == 0
    scores = np.full((4, 64), 0.2)
    scores[0, ::2] = 0.86
    scores[0, :8] = 0.3
    keep, fresh = Policy("forever"), Policy("fresh")
    first, later = keep.table(scores, x, y, 1)[1], keep.table(scores, x, y, 9)[1]
    assert first["calls"] == first["requests"] == 1 and later["calls"] == 0 and later["hits"] == 1
    assert fresh.table(scores, x, y, 1)[1]["calls"] == fresh.table(scores, x, y, 9)[1]["calls"] == 1
    a, b = Policy("random", seed=4), Policy("random", seed=4)
    ta, ma = a.table(scores, x, y, 1)
    tb, mb = b.table(scores, x, 1 - y, 1)  # other data, same design stream
    assert ma["active"] == 4 and a.rng.random() == b.rng.random()


def test_guard_withdraws_after_a_measured_loss_and_not_after_a_gain():
    from policies import Policy

    from clipr_net.decision import CUBE, action

    x = np.tile(CUBE, (4, 2))
    y = np.zeros_like(x)
    y[1] = 1  # arm 2 always pays, arm 1 never does
    scores = np.full((4, 64), 0.2)
    direct = action(scores)
    assert not direct.any()
    for deployed, expect in ((np.full(64, 1), True), (np.full(64, 2), False)):
        guard = Policy("guard")
        guard.previous = (direct, deployed)
        table, meta = guard.table(scores, x, y, 2)
        assert meta["withdrawn"] is expect
        assert meta["contrast"] == pytest.approx(-0.6 if expect else 0.4)
        if expect:
            assert np.array_equal(table, direct)
            again, later = guard.table(scores, x, 1 - y, 3)
            assert later["withdrawn"] and np.array_equal(again, direct)  # it stays withdrawn


def test_expected_units_equal_a_direct_sum():
    import audit

    from clipr_net.world import T, n, schedule, world

    seed, kind = 8312, "mixed"
    rng = np.random.default_rng(0)
    tables = [rng.integers(0, 5, 64) for _ in range(3)]
    p, cuts = world(seed, kind)
    for b, got in enumerate(audit.units(seed, kind, tables)):
        x, _, slots = schedule(seed, n, b)
        probe = {int(t): a + 1 for a, row in enumerate(slots) for t in row}
        total = 0.0
        for t in range(T):
            phase = int(np.searchsorted(cuts, t + b * T, side="right"))
            total += p[phase, probe.get(t, tables[b][x[t]]), x[t]]
        assert got == round(20 * total) and abs(20 * total - got) < 1e-6
    assert audit.units(seed, kind, [np.zeros(64, dtype=int)])[0] > 12 * (T - 512)


def test_holm_and_intervals():
    import audit

    assert audit.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert audit.holm([0.5]) == [0.5] and audit.holm([0.6, 0.9]) == [1.0, 1.0]
    mean, sd, lo, hi = audit.interval([1.0, 2.0, 3.0, 4.0])
    assert (mean, round(sd, 6)) == (2.5, 1.290994) and lo == pytest.approx(2.5 - 3.182446 * 1.290994 / 2, abs=1e-5)


def test_release_rule_needs_superiority_and_safety():
    import audit

    rule = dict(design="capped", seeds=[9001, 9128], candidate=["guard", "mlp"], primary=["p", "mixed"], alpha=0.05,
                safety=["s", "mux"], margin=0.25, fallback="direct")
    meta = dict(kinds=["mixed", "mux"], styles=["mlp", "full"])
    cells = {f"{k}/direct/{st}": dict(expected=v) for k in meta["kinds"] for st, v in (("mlp", 69.0), ("full", 64.0))}

    def rows(p, low):
        return [dict(name="p", kind="mixed", mean=0.1, low=0.0, high=0.2, p_greater=p, n=8),
                dict(name="s", kind="mux", mean=0.0, low=low, high=0.3)]

    win = audit.decide(rule, rows(0.01, -0.2), cells, meta)
    assert win["gate_default"] and (win["default_policy"], win["default_style"]) == ("guard", "mlp")
    for p, low in ((0.2, -0.2), (0.01, -0.3), (0.05, 0.1), (0.01, -0.25)):
        out = audit.decide(rule, rows(p, low), cells, meta)
        assert not out["gate_default"] and (out["default_policy"], out["default_style"]) == ("direct", "mlp")
    cells["mux/direct/full"]["expected"] = 80.0  # the fallback takes the style with the higher direct mean
    assert audit.decide(rule, rows(0.5, 0.0), cells, meta)["default_style"] == "full"


def test_runner_and_audit_end_to_end(tmp_path):
    import audit

    records = tmp_path / "pilot.xz"
    subprocess.run([sys.executable, str(STUDY / "run.py"), "fixed", str(records), "--seeds", "8701", "8702",
                    "--steps", "2", "--workers", "1", "--protocol", "test"], check=True, capture_output=True)
    design = tmp_path / "design.json"
    design.write_text(json.dumps(dict(contrasts=[
        dict(name="memory", family="secondary", a=["reuse", "mlp"], b=["fresh", "mlp"]),
        dict(name="gate", family="secondary", a=["fresh", "mlp"], b=["direct", "mlp"], kinds=["mixed"]),
        dict(name="primary", family="primary", a=["reuse", "mlp"], b=["direct", "mlp"], kinds=["mixed"]),
    ], decision=dict(design="fixed", seeds=[8701, 8702], candidate=["reuse", "mlp"], primary=["primary", "mixed"],
                     alpha=0.05, safety=["gate", "mixed"], margin=0.25, fallback="direct"))))
    out, data = audit.summarize(records, design, deep=True, board=True)
    assert out["decision"]["default_policy"] in ("reuse", "direct") and out["decision"]["primary"]["n"] == 2
    assert out["streams"] == 2 * 2 * 2 * 12 and out["meta"]["protocol"] == "test" and out["deep"]
    assert len(out["cells"]) == 48 and all(c["n"] == 2 for c in out["cells"].values())
    assert [(c["name"], c["kind"]) for c in out["contrasts"]] == [
        ("memory", "mixed"), ("memory", "mux"), ("gate", "mixed"), ("primary", "mixed")]
    for c in out["contrasts"]:
        assert c["n"] == 2 and c["low"] <= c["mean"] <= c["high"]
        assert ("holm_two_sided" in c) == (c["family"] == "secondary")
    for cell in out["cells"].values():
        assert abs(cell["expected"] - cell["realized"]) < 1.0 and cell["late_blocks"] == 0
    assert out["cells"]["mixed/cv/mlp"]["fits"] == 45 and out["cells"]["mixed/direct3/mlp"]["steps"] == 90
    assert set(out["board"]) == {"mixed", "mux"} and len(out["board"]["mixed"]) == 24
    with pytest.raises(SystemExit):
        sys.argv = ["run.py", "fixed", str(records), "--seeds", "1", "1"]
        import run

        run.main()
    # the registered subset: every policy with the perceptron, three with the relational network
    small = tmp_path / "registered.xz"
    subprocess.run([sys.executable, str(STUDY / "run.py"), "fixed", str(small), "--seeds", "8701", "8701",
                    "--steps", "2", "--streams", "registered"], check=True, capture_output=True)
    design.write_text(json.dumps(dict(contrasts=[
        dict(name="more-training", family="secondary", a=["guard", "mlp"], b=["direct3", "mlp"], designs=["fixed"]),
        dict(name="never", family="secondary", a=["guard", "mlp"], b=["direct", "mlp"], designs=["capped"]),
    ], decision=dict(design="fixed", seeds=[8701, 8702], candidate=["guard", "mlp"], primary=["more-training", "mixed"],
                     alpha=0.05, safety=["more-training", "mux"], margin=0.25, fallback="direct"))))
    out, data = audit.summarize(small, design, deep=True, workers=2)
    assert out["streams"] == 2 * (12 + 3) and out["meta"]["streams"] == "registered" and out["meta"]["format"] == 2
    assert {name.split("/", 1)[1] for name in out["cells"] if name.endswith("/full")} == {
        "direct/full", "guard/full", "direct3/full"}
    assert [c["name"] for c in out["contrasts"]] == ["more-training"] * 2
    assert "decision" not in out  # other seeds than the rule names: no decision
    meta, raw = audit.load(small)
    order = [(z["kind"], z["style"], z["seed"], z["policy"]) for z in raw]
    assert order == sorted(order)
    assert all(isinstance(r.get("head_us", 0), int) for z in raw for r in z["rows"])
    # A record from a host whose arithmetic rounds differently: one table entry of one stream differs
    # from the refit. The strict audit stops; the drift report names the stream and prices the entry.
    import lzma

    from clipr_net.world import block, world

    victim = next(z for z in raw if (z["kind"], z["style"], z["policy"]) == ("mixed", "mlp", "direct"))
    table = np.frombuffer(bytes.fromhex(victim["rows"][3]["table"]), dtype=np.uint8).astype(np.int64)
    table[5] = (table[5] + 1) % 5
    victim["rows"][3].update(table=table.astype("uint8").tobytes().hex(),
                             hits=block(victim["seed"], 3, table, *world(victim["seed"], "mixed"))[2])
    other = tmp_path / "other_host.xz"
    with lzma.open(other, "xt") as f:
        f.write("\n".join(json.dumps(z) for z in (meta, *raw)) + "\n")
    with pytest.raises(AssertionError):
        audit.summarize(other, deep=True)
    out, _ = audit.summarize(other, deep=True, drift=True)
    assert not out["deep"] and out["refit"]["identical"] == out["streams"] - 1
    (gap,) = out["refit"]["differing"]
    assert (gap["seed"], gap["kind"], gap["style"], gap["policy"], gap["blocks"], gap["entries"]) == (
        8701, "mixed", "mlp", "direct", [3], 1)
    assert abs(gap["score_gap"]) < 0.5
