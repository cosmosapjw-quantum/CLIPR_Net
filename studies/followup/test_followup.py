"""Regression checks including counterexamples to aggregate-only verification."""
import pytest
from clipr_net.games import MNK
from studies.games.az_general import _play_paired_matchup, uniform_eval_factory
from .root_value import attribute, timed_players
from .route import Router, board_histories, position
from .verify import load, verify_graph, analyze, check_arena
from .graph_worker import GraphWorker


def test_root_in_timed_search():
    game=MNK(3,3,3)
    called=[]
    uniform=uniform_eval_factory(game)
    def evaluate(s):
        called.append(s)
        return uniform(s)
    factory,captured=timed_players(game,evaluate,1.e-9,1.)
    def other(p,c):
        return lambda s: next(i for i,v in enumerate(game.legal(s)) if v)
    records=[]
    assert not called
    _play_paired_matchup(game_name="tiny",game=game,openings=[game.initial()],
        make_contender=factory,make_opponent=other,contender_name="test",opponent_name="first",
        eval_mode="test",seed=10,eval_seed=11,budget_label="one",record_sink=records)
    cal={"v":[],"z":[]}
    attribute(captured,records,cal)
    assert len(cal["v"])==len(cal["z"])==sum(map(len,captured))>0
    assert len(called)>=len(cal["v"])
    assert cal["z"]==[r["score_contender"] for r,v in zip(records,captured) for _ in v]
    captured[0].pop()
    with pytest.raises(ValueError):
        attribute(captured,records,cal)


def test_routing():
    assert len(board_histories())==4520
    for bad in [[1,1],[True],[0,3,1,4,2],[-1],[9]]:
        with pytest.raises(ValueError):
            position(bad)
    with pytest.raises(ValueError):
        Router("learned",{bytes(9):4})
    tab=dict.fromkeys(board_histories(),4)
    Router("learned",tab)
    tab[position([0])]=1
    with pytest.raises(ValueError):
        Router("learned",tab)


def test_contracts():
    for kw in [dict(sizes=(1,1)),dict(sizes=(0,)),dict(sizes=(17,)),dict(allow_hot_swap=True)]:
        with pytest.raises(ValueError):
            GraphWorker(None,**kw)
    g=load("graph_terminal.json.gz")
    verify_graph(g)
    g["pairs"][0][-1][0]+=1
    with pytest.raises(ValueError,match="changed search"):
        verify_graph(g)


def test_training_evidence():
    rows=load("equal/rows.jsonl.gz")
    assert analyze(rows)["met_primary"]
    with pytest.raises(ValueError):
        analyze(rows[:-1])
    rows[0]["total_ms"]=1800
    assert not analyze(rows)["met_primary"]
    rows[0]["arena"]["moves"][0][0]=10
    with pytest.raises(ValueError):
        check_arena(rows[0])
