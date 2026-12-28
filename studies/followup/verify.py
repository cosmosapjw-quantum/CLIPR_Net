"""Fail on missing rows, outcome/frame errors, drift or a forged latency claim."""
from hashlib import sha256
import gzip
import json
import math
from pathlib import Path
import numpy as np

from .route import ROOT, BINARY, position, child, end, board_histories
from .score import replay, require
from .engine import summary
from .deadline import analyze as deadlines
from .equal_train import analyze, PRIMARY
from .sr_audit import audit
from .qreplay import read, q_audit, a_audit

D=ROOT/"production/followup"


def load(path):
    raw=(D/path).read_bytes()
    if path.endswith(".gz"):
        raw=gzip.decompress(raw)
    if ".jsonl" in path:
        return list(map(json.loads,raw.splitlines()))
    return json.loads(raw)


def verify_graph(obj):
    rows=obj['pairs']
    require(obj['binary']==BINARY and obj['clean'] and obj['quality_preserving'],"ineligible graph")
    require(len(rows)==obj['count']==4520 and set(tuple(r[0]) for r in rows)==set(board_histories().values()),"coverage")
    require(sum(r[2] for r in rows)==len(rows)//2,"dispatch balance")
    for i,(path,seed,order,base,fast) in enumerate(rows):
        require(order in [0,1] and seed==73081900+i and base[:3]==fast[:3],"changed search")
        child(position(path),base[0])
        require(-1<=base[1]<=1 and 0<=base[2]<=64 and min(base[-1],fast[-1])>0,"bad call")
    t=np.array([[r[3][-1],r[4][-1]] for r in rows])/1e6
    means=t.mean(axis=0)
    require(np.allclose(means,obj['elapsed_mean_ms'],rtol=1e-12,atol=0)
            and np.allclose(np.quantile(t,[.5,.9,.99],axis=0),obj["p50_p90_p99_ms"],rtol=1e-12,atol=0)
            and math.isclose(means[0]/means[1],obj["mean_speedup"]),"bad timing")
    require(math.ceil(obj["capture_ms"]/(means[0]-means[1]))==obj["amortized_calls"],"amortization")
    require(obj["changed_moves"]==obj["changed_work"]==obj["root_max_abs"]==0 and obj["output_max_abs"]==0,"parity")
    require(obj["worker_stats"][0]==obj["worker_stats"][1] and not obj["graph"]["fallback"]
            and sum(obj["graph"]["replay"].values())==obj["worker_stats"][1]["live_gpu_forwards"]>0,"coverage")
    return dict(replayed=len(rows),speedup=float(means[0]/means[1]),median_change_us=float(np.diff(np.median(t,axis=0))[0]*1000),
                per_order_mean_speedups=[float(np.divide(*t[[r[2]==j for r in rows]].mean(axis=0))) for j in (0,1)])


def check_arena(row):
    a=row["arena"]
    require(len(a["moves"])==len(a["scores"])==256,"arena lengths")
    rng=np.random.default_rng(a['seed']).random((128,5))
    for j,(seq,y) in enumerate(zip(a["moves"],a["scores"])):
        b=bytes(9)
        for k,m in enumerate(seq):
            if k%2!=j%2:
                legal=[ii for ii,x in enumerate(b) if not x]
                require(m==legal[int(len(legal)*rng[j//2,k//2])],"opponent stream")
            b=child(b,m)
        require(end(b) is not None and (-1)**j*end(b)==y,"terminal mismatch")


def verify():
    require(load("equal_protocol.json")==PRIMARY,"protocol drift")
    eq=load("equal/rows.jsonl.gz")
    rebuilt=load("equal/rebuilt.json")
    require([r["weights_sha256"] for r in eq]==rebuilt["sha256"] and rebuilt["exact_models"]==len(eq) and
            rebuilt["exact_greedy_games"]==len(eq)*256,"weight replay certificate")
    for r in eq:
        check_arena(r)
    trs=load("equal/transfer.jsonl.gz")
    require(all((r['arm'],r['seed'],r['weights_sha256'])==(t['arm'],t['seed'],t['weights']) for r,t in zip(eq,trs)),"transfer identities")
    require(json.loads(json.dumps(summary(trs,32)))==load("equal/transfer.json"),"transfer recount")
    require(analyze(eq)==load("equal/summary.json"),"fixed-time recount")
    historical=ROOT/"production/rc2/validation"
    require(audit(historical)==load("science.json"),"science audit")
    require(dict(Q1=q_audit(*read(historical,"Q1","factorial")),A1=a_audit(*read(historical,"A1","arena")))==load("qreplay.json"),"arena replay")
    require(json.loads(json.dumps(replay(D/"live")))==load("score.json"),"cpu audit")
    gpu={}
    for arm in ("imitation","terminal"):
        g=load("graph_"+arm+".json.gz")
        require(g["weights"]==sha256((D/"pattern"/(arm+"_0.clprw")).read_bytes()).hexdigest(),"graph weights")
        gpu[arm]=verify_graph(g)
    timed={}
    for key in ("deadline","reverse"):
        runs=load(key+".json.gz")
        reverse=key=="reverse"
        require([r["arm"] for r in runs]==PRIMARY["arms"][::(-1 if reverse else 1)] and
                all(r.get("reverse",False) is reverse for r in runs),"wrong timing design")
        totals={r["arm"]:deadlines(r) for r in runs}
        require(totals==load(key+".json"),"deadline recount")
        timed[key]=[sum(t[k]["on_time_preserved"] for t in totals.values()) for k in ("eager","graph")]
    return dict(on_time_preserved=timed,standalone_games=sum(len(r["arena"]["scores"]) for r in eq),engine_games=sum(len(r["games"]) for r in trs),
                cpu_decisions=load("score.json")["decision_calls"],gpu=gpu,protocol_match=True)


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
