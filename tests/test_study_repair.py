"""Regression checks for the v1.0 study registration and game effort records."""

import json
import lzma
import sys
from pathlib import Path

import pytest

STUDY = Path(__file__).resolve().parents[1] / "studies" / "production"
pytestmark = pytest.mark.skipif(not STUDY.is_dir(), reason="needs the source checkout")
sys.path.insert(0, str(STUDY))


@pytest.fixture
def registered():
    import audit

    meta = dict(protocol=audit.LOCK, seeds=[9001, 9128], design="capped", steps=0, target=0.8,
                cap=0.85, workers=6, pinned=True, streams="registered", format=2,
                kinds=["mixed", "mux"], styles=["mlp", "full"], policies=list(audit.POLICIES))
    rows = [dict(seed=seed, kind=k, style=s, policy=p) for seed in range(9001, 9129)
            for k in meta["kinds"] for s in meta["styles"] for p in meta["policies"]
            if s == "mlp" or p in ("guard", "direct")]
    assert len(rows) == 3328 and audit.validate_streams(meta, rows)
    return meta, rows


@pytest.mark.parametrize("change", [
    dict(protocol="other"), dict(seeds=[9001, 9002]), dict(seeds=[9001, 9128.0]), dict(pinned=1),
    dict(workers=1), dict(cap=0.9), dict(target=0.9), dict(steps=12), dict(kinds=["mixed"]),
    dict(styles=["mlp"]), dict(policies=["direct", "guard"]), dict(streams="all"), dict(format=1),
])
def test_registration_metadata_cannot_redefine_the_protocol(registered, change):
    import audit

    meta, rows = registered
    with pytest.raises(ValueError):
        audit.validate_streams({**meta, **change}, rows)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "extra", "different", "seed_type", "control"])
def test_each_cell_requires_exactly_the_registered_seeds(registered, fault):
    import audit

    meta, rows = registered
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "extra":
        rows.append(dict(rows[0], seed=9129))
    elif fault == "different":
        rows[0]["seed"] = 9000
    elif fault == "seed_type":
        rows[0]["seed"] = 9001.0
    else:
        rows[0]["policy"] = "unknown"
    with pytest.raises(ValueError):
        audit.validate_streams(meta, rows)


@pytest.mark.parametrize("fault, error", [
    ("two", "incomplete"), ("bad-lock", "protocol"), ("both", "protocol"),
    ("new-rule", "design"), ("new-data", "record"),
])
def test_registered_decision_rejects_modified_inputs_before_replay(registered, tmp_path, fault, error):
    import audit

    meta, rows = registered
    if fault in ("bad-lock", "both"):
        meta["protocol"] = "deliberately-wrong-for-audit"
    if fault in ("two", "both"):
        rows = [r for r in rows if r["seed"] <= 9002]
    design = STUDY / "design.json"
    if fault == "new-rule":
        spec = json.loads(design.read_text())
        spec["decision"]["alpha"] = 1
        design = tmp_path / "design.json"
        design.write_text(json.dumps(spec))
    data = tmp_path / "fake.xz"
    with lzma.open(data, "wt", preset=0) as f:
        for row in (meta, *rows):
            print(json.dumps(row), file=f)
    with pytest.raises(ValueError, match=error):
        audit.summarize(data, design)


def test_unpaired_contrast_cannot_discard_a_seed():
    import audit

    with pytest.raises(ValueError, match="identical"):
        audit.contrast({("k", "a"): {1: {}, 2: {}}, ("k", "b"): {2: {}}}, "k", ("a",), ("b",))


def test_greedy_effort_is_one_evaluation_per_played_move():
    import search_check

    counts = dict(tested_moves=7, requests=7, forwards=7, simulations=0)
    search_check.check_effort("policy/full", counts, 7)
    counts.update(requests=0, forwards=0)
    with pytest.raises(ValueError, match="missing policy"):
        search_check.check_effort("policy/full", counts, 7)
    with pytest.warns(UserWarning, match="archived"):
        search_check.check_effort("policy/full", counts, 7, archived=True)


def test_quartz_verified_hits_also_cost_requests():
    import quartz_check

    memo = dict(requests=4, unique=4, hits=2, computed=2, verified=2, evictions=0, corrupt=False)
    row = dict(memo=memo, requests=12, games=["01", "01"], orders=[[0, 2, 1]], retried_of_first_two_passes=0)
    quartz_check.check_requests(row, 2)
    with pytest.raises(ValueError, match="memo"):
        quartz_check.check_requests(dict(row, memo=dict(memo, verified=1)), 2)
    with pytest.raises(ValueError, match="server"):
        quartz_check.check_requests(dict(row, requests=10), 2)
