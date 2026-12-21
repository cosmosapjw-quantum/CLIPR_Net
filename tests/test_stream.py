"""P9. The production stream runner: release default, research opt-in and the safe path."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from clipr_net import locked, policies, reuse, stream
from clipr_net.contract import ContractError

STUDY = Path(__file__).resolve().parents[1] / "studies" / "production"
torch.set_num_threads(1)


def test_default_is_the_direct_table_of_the_archived_trial():
    assert (policies.DEFAULT, policies.DEFAULT_STYLE) == ("direct", "mlp")
    assert set(policies.RESEARCH) == set(policies.SINGLE_FIT) - {"direct"}
    out = stream.run(8701, "mixed")
    old = reuse.trial(8701, "mixed", "mlp", "direct", steps=12)
    assert out["tables"] == [r["table"] for r in old["rows"]]
    assert out["block_hits"] == [r["hits"] for r in old["rows"]] and out["hits"] == sum(out["block_hits"])
    assert out["score"] == pytest.approx(100 * out["hits"] / 65536 - 0.25)
    assert (out["policy"], out["style"], out["research"], out["fallbacks"]) == ("direct", "mlp", False, [])
    assert stream.run(8701, "mixed")["decisions"] == out["decisions"]


def test_research_features_need_an_explicit_request():
    for kwargs in (dict(policy="guard"), dict(policy="proxy"), dict(style="full"), dict(policy="reuse", style="full")):
        with pytest.raises(ContractError, match="research feature"):
            stream.run(8701, "mux", blocks=2, **kwargs)
    for bad in (dict(policy="best"), dict(style="deep"), dict(steps=0), dict(blocks=0), dict(blocks=17)):
        with pytest.raises(ContractError):
            stream.run(8701, "mux", research=True, **bad)
    out = stream.run(8701, "mux", policy="guard", blocks=3, research=True)
    assert out["research"] and out["policy"] == "guard" and len(out["tables"]) == 3 and out["fallbacks"] == []


@pytest.mark.skipif(not STUDY.is_dir(), reason="needs the source checkout")
def test_research_policies_commit_the_tables_of_the_registered_study():
    sys.path.insert(0, str(STUDY))
    import run

    study = {r["policy"]: [row["table"] for row in r["rows"]] for r in run.fixed_streams(8702, "mux", "mlp", 12)}
    for policy in ("guard", "licensed", "forever", "random", "proxy"):
        assert stream.run(8702, "mux", policy=policy, research=True)["tables"] == study[policy], policy


def test_a_failing_policy_falls_back_to_the_direct_table(monkeypatch):
    direct = stream.run(8701, "mixed", blocks=4)

    def broken(self, scores, x, y, t):
        raise RuntimeError("the optional feature broke")

    monkeypatch.setattr(policies.Policy, "table", broken)
    out = stream.run(8701, "mixed", policy="guard", blocks=4, research=True)
    assert out["tables"] == direct["tables"] and out["hits"] == direct["hits"]
    assert [f["block"] for f in out["fallbacks"]] == [1, 2, 3]
    assert all(f["stage"] == "policy" and f["table"] == "direct" and "optional feature broke" in f["error"]
               for f in out["fallbacks"])
    with pytest.raises(RuntimeError):
        stream.run(8701, "mixed", policy="guard", blocks=2, research=True, strict=True)
    monkeypatch.setattr(policies.Policy, "table", lambda self, scores, x, y, t: (np.full(63, 1), {}))
    out = stream.run(8701, "mixed", policy="guard", blocks=2, research=True)
    assert out["tables"] == direct["tables"][:2] and out["fallbacks"][0]["stage"] == "policy"
    monkeypatch.setattr(policies.Policy, "table", lambda self, scores, x, y, t: (np.full(64, 9), {}))
    assert stream.run(8701, "mixed", policy="guard", blocks=2, research=True)["tables"] == direct["tables"][:2]


def test_a_policy_of_the_caller_is_a_research_feature_with_the_same_safe_path():
    class Always2:
        def table(self, scores, x, y, t):
            return np.full(64, 2), {}

    class Broken:
        def table(self, scores, x, y, t):
            raise KeyError("no such thing")

    with pytest.raises(ContractError, match="research feature"):
        stream.run(8701, "mixed", blocks=2, chooser=Always2())
    out = stream.run(8701, "mixed", blocks=3, chooser=Always2(), research=True)
    assert out["policy"] == "custom" and out["research"] and out["tables"][1:] == ["02" * 64] * 2
    safe = stream.run(8701, "mixed", blocks=3, chooser=Broken(), research=True)
    assert safe["tables"] == stream.run(8701, "mixed", blocks=3)["tables"] and len(safe["fallbacks"]) == 2


def test_a_failing_fit_leaves_the_default_action(monkeypatch):
    real = locked.fit

    def poisoned(x, y, grid, style, key, steps, deadline):
        scores, base, k = real(x, y, grid, style, key, steps, deadline)
        return scores * np.nan, base, k

    monkeypatch.setattr(locked, "fit", poisoned)
    out = stream.run(8701, "mixed", blocks=3)
    assert out["tables"] == ["00" * 64] * 3  # arm 0, whose mean is known, on every context
    assert [(f["block"], f["stage"], f["table"]) for f in out["fallbacks"]] == [(1, "fit", "default action"),
                                                                                (2, "fit", "default action")]
    with pytest.raises(ArithmeticError):
        stream.run(8701, "mixed", blocks=2, strict=True)
