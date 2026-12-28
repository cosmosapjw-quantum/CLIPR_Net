"""Exploratory paired 8 ms check. Distinguish server and outer client clocks."""
from collections import Counter
from pathlib import Path
import gzip
import json
import os
import random
import sys
import time
import numpy as np
import torch
from clipr_net.quartz import QuartzError, QuartzUnavailable, QuartzServer
from contextlib import ExitStack
from clipr_net.quartz_gpu import configure_deterministic_runtime, sha256_file
from .graph_worker import paired
from .route import ROOT, BINARY, board_histories, position, child
from .score import value, require

T=8_000_000
PATTERN=ROOT/"production/followup/pattern"


def schedule():
    rng=random.Random(57199121)
    paths=[p for p in board_histories().values() if 2<=len(p)<=5]
    order=[0,1]*256
    rng.shuffle(order)
    return list(zip(rng.sample(paths,512),order))


def request(w,s,path,seed):
    start=time.monotonic_ns()
    s.configure("tictactoe",clear_cache=True)
    t=time.monotonic_ns()
    try:
        r=s.move("tictactoe",way="gpu",moves=path,iters=64,seed=seed,
                 hard_budget=True,budget_us=T//1000,budget_scope="request",budget_reserve_us=1250)
    except (QuartzError,QuartzUnavailable) as e:
        return [None,0,True,time.monotonic_ns()-t,t-start,e.code]
    dt=time.monotonic_ns()-t
    require(r["evaluator_sha256"]==w.weights_sha256 and r["clipr_way"]=="gpu","backend")
    child(position(path),r["move"])
    return [r["move"],r["sims_total"],r["deadline_miss"],dt,t-start,None]


def study(arm,reverse=False):
    weights=PATTERN/(arm+"_0.clprw")
    engine=os.environ["QUARTZ_BIN"]
    with ExitStack() as stack:
        contexts=[paired(engine,weights,accelerate=fast,sizes=tuple(range(1,17))) for fast in (False,True)]
        if reverse:
            b,a=[stack.enter_context(c) for c in reversed(contexts)]
        else:
            a,b=[stack.enter_context(c) for c in contexts]
        for i in range(8):
            for w,s in (a,b):
                s.move("tictactoe",way="gpu",moves=[],seed=i,iters=64,virtual_clock_blocks=4)
        starts=[w.stats() for w,_ in (a,b)]
        rows=[]
        pool=[a,b]
        recovery=[]
        for i,(p,order) in enumerate(schedule()):
            pair=[None,None]
            order ^= int(reverse)
            for j in (order,1-order):
                w,s=pool[j]
                pair[j]=request(w,s,p,57180000+i)
                if pair[j][-1] is not None:
                    # Count the failure once. Prepare a new server for the next
                    # decision, without retrying or substituting an answer.
                    t=time.monotonic_ns()
                    s.close()
                    env=dict(os.environ,OMP_NUM_THREADS="1",RAYON_NUM_THREADS="1",
                             Q170_CACHE_FAST="1",QUARTZ173_PROD="1")
                    s=stack.enter_context(QuartzServer(engine,env=env,timeout=15.))
                    s.configure("tictactoe",gpu_spec=f"bin_io_fast_unix:{w.sock_path}",
                                evaluator_path=str(weights.resolve()),require_evaluator=True,clear_cache=True)
                    pool[j]=(w,s)
                    recovery.append([i,j,time.monotonic_ns()-t])
            rows.append([p,order,*pair])
        fields=["expired_skips","live_gpu_forwards","live_items_evaluated"]
        counts=[{k:w.stats()[k]-z[k] for k in fields} for z,(w,_) in zip(starts,(a,b))]
        return dict(arm=arm,reverse=reverse,binary=BINARY,weights=sha256_file(weights),rows=rows,worker=counts,recovery=recovery,
                    device=torch.cuda.get_device_name(),torch=str(torch.__version__),limit_ns=T)


def analyze(d):
    require(d["binary"]==BINARY and d["limit_ns"]==T and d["arm"] in ("imitation","terminal"),"wrong run")
    require(d['weights']==sha256_file(PATTERN/(d['arm']+"_0.clprw")),"weights")
    rows=d["rows"]
    require([(tuple(r[0]),r[1]) for r in rows]==[(p,i^int(d.get("reverse",False))) for p,i in schedule()],"unbalanced input")
    out={}
    for j,name in enumerate(("eager","graph")):
        data=[r[j+2] for r in rows]
        moves,sims,miss,times,clear,errors=zip(*data)
        ok=[]
        for r,m,n,e,dt,c in zip(rows,moves,sims,errors,times,clear):
            require((e is None)==(m is not None) and dt>0 and c>=0 and 0<=n<=4096,"call")
            b=position(r[0])
            ok.append(m is not None and -value(child(b,m))==value(b))
        charge=np.array(times)
        with_clear=charge+np.array(clear)
        safe=(charge<=T)&~np.array(miss,dtype=bool)
        require(d["worker"][j]["live_gpu_forwards"]>0,"no GPU")
        restarts=[(i,dt) for i,arm,dt in d["recovery"] if arm==j]
        require([i for i,_ in restarts]==[i for i,e in enumerate(errors) if e is not None],"recovery")
        out[name]=dict(recovery_ms=sum(t for _,t in restarts)/1e6,n=len(rows),errors=dict(Counter(e for e in errors if e is not None)),
            miss_or_error=sum(miss),client_late=int(sum(charge>T)),including_clear_late=int(sum(with_clear>T)),
            mean_sims=float(np.mean(sims)),mean_ms=float(np.mean(charge)/1e6),
            total_with_clear_ms=float(sum(with_clear)/1e6),p90_ms=float(np.quantile(charge,.9)/1e6),
            preserved=sum(ok),on_time_preserved=int(sum(safe&ok)),worker=d["worker"][j])
    out["different_move_or_error"]=sum(r[2][0]!=r[3][0] or r[2][0] is None for r in rows)
    return out


if __name__=="__main__":
    configure_deterministic_runtime(57180000,use_cuda=True)
    torch.set_num_threads(1)
    with gzip.open(Path(sys.argv[1]),"xt") as f:
        reverse="--reverse" in sys.argv[2:]
        runs=[study(k,reverse) for k in ("imitation","terminal")[::(-1 if reverse else 1)]]
        json.dump(runs,f,separators=(",",":"),allow_nan=False)
    print(json.dumps({r["arm"]:analyze(r) for r in runs},indent=2))
