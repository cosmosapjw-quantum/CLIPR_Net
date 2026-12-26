"""Mutation controls from the independent rc1 review."""
from pathlib import Path
import importlib.util
import zipfile

import pytest
import torch

from studies.arch.autonomous_roles import Roles
from studies.arch.role_budget import Quadratic, summarize
from studies.games.rc_audit import _valid_selfplay_audit, _quartz_summary_errors


def test_role_logits_have_a_direct_quadratic_representation():
    # This reduction tests the *entire* map, independently of the reward simulator.
    with torch.random.fork_rng():
        torch.manual_seed(73)
        roles = Roles().double()
        reduced = Quadratic().double()
        x = torch.randn(16, 4, 2, dtype=torch.float64)
        c = torch.arange(16) % 2
        with torch.no_grad():
            for j in (0, 1):
                upper = x.new_zeros(4, 4)
                upper[roles.ij[0], roles.ij[1]] = roles.out.weight[j]
                q = roles.axes.transpose(1, 2) @ upper @ roles.axes
                reduced.weight[:, :, j].copy_(torch.stack(
                    (q[:, 0, 0], q[:, 0, 1]+q[:, 1, 0], q[:, 1, 1]), dim=1))
            reduced.bias.copy_(roles.out.bias)
            torch.testing.assert_close(roles(x,c), reduced(x,c), rtol=1e-12, atol=1e-12)


def test_late_model_or_missing_comparator_cannot_win():
    rows = [dict(model=m, seed=s, overlap=0., null=False, missed=False, total_ms=20,
                 train_reads=10, test_reads=4, delay_batches=2, budget_ms=21,
                 accuracy=.5, updates=10)
            for m in ("direct", "roles", "quadratic") for s in range(3)]
    assert summarize(rows)[0]["matched"]
    rows[0]["total_ms"]=22
    assert not summarize(rows)[0]["matched"]
    with pytest.raises(ValueError):
        summarize(rows[1:])


def test_missing_real_contract_key_is_not_success():
    key = "selfplay_contract_violations"
    assert _valid_selfplay_audit({key: 0})
    for v in (None, {}, {"violations": 0}, {key: 1}, {key: False}, {key: "0"}):
        assert not _valid_selfplay_audit(v)


def test_quartz_nested_counter_cannot_be_silently_skipped():
    fields = ["games", "wins", "draws", "losses"]
    val = dict(games=2,wins=0,draws=2,losses=0,score_rate=.5)
    arms = {str(i): {"by_opponent":{"all_matched":val.copy()}} for i in range(7)}
    rows = [dict(arm=k,opponent="all_matched",**{f:str(w) for f,w in val.items()}) for k in arms]
    assert not _quartz_summary_errors(rows,arms,fields)
    del arms["0"]["by_opponent"]["all_matched"]["wins"]
    assert _quartz_summary_errors(rows,arms,fields)
    arms["0"]["by_opponent"]["all_matched"]["wins"]=1
    assert _quartz_summary_errors(rows,arms,fields)


def test_wheel_member_permissions_are_independent_of_creation_mask(tmp_path):
    spec = importlib.util.spec_from_file_location("build_release",Path(__file__).parents[1]/"tools/build_release.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    data=[]
    for mode in (0o100600,0o100644,0o100664):
        path = tmp_path/f"{mode}.whl"
        item = zipfile.ZipInfo("module.py")
        item.external_attr=mode<<16
        with zipfile.ZipFile(path,"w") as z:
            z.writestr(item,b"code")
        tool.normalize_wheel(path)
        data.append(path.read_bytes())
    assert len(set(data)) == 1
