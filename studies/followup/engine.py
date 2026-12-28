"""Search transfer experiment. Trained model pairs face the same frozen CPU.

Only predeclared score from the standalone policy is confirmatory. Here both
arms use the *same* virtual search cap and CUDA Graph backend. Equal cap does
not imply equal simulations, latency or training-plus-arena cost.
"""
import gzip
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic_ns as clock

import numpy as np
import torch
from scipy import stats
from clipr_net.quartz import QuartzServer, observed_way
from clipr_net.quartz_gpu import configure_deterministic_runtime
from .equal_train import PRIMARY
from .gpu_train import ARMS, require
from .graph_worker import paired
from .route import BINARY, position, child, end


def match(cpu,gpu,worker,i,side,base):
    rng=random.Random(base+i)
    path=rng.sample(range(9),2)
    calls=[]
    state=position(path)
    start=clock()
    for server in (cpu,gpu):
        server.configure("tictactoe",clear_cache=True)
    while end(state) is None:
        way="gpu" if len(path)%2==side else "cpu"
        server=gpu if way=="gpu" else cpu
        seed=(base+i)*10+len(path)
        t=clock()
        z=server.move("tictactoe",way=way,moves=path,iters=64,seed=seed,virtual_clock_blocks=4)
        dt=clock()-t
        require(observed_way(z)==way and z["clock"]=="virtual" and not z["deadline_miss"],"route")
        if way=="gpu":
            require(z["evaluator_sha256"]==worker.weights_sha256,"weight")
        m=z["move"]
        calls.append([m,z["blocks"],z["sims_total"],dt])
        path.append(m)
        state=child(state,m)
    return [i,side,path[:2],end(state)*(-1)**side,calls,clock()-start]


def trial(cpu,binary,folder,record,i,n):
    seed,arm=record['seed'],record['arm']
    weights=folder/f'{arm}_{seed}.clprw'
    t=clock()
    base=51820000+100*i
    with paired(binary,weights,accelerate=True,sizes=tuple(range(1,10))) as (w,gpu):
        init=clock()-t
        require(w.weights_sha256==record['weights_sha256'],"unmatched weights")
        games=[match(cpu,gpu,w,j,side,base) for j in range(n) for side in (0,1)]
        stats0=w.stats()
        g=w.graph_counts()
        require(stats0["expired_skips"]==0 and stats0["live_gpu_forwards"]>0,"no valid gpu calls")
    return dict(seed=seed,arm=arm,open_base=base,games=games,forwards=stats0['live_gpu_forwards'],
                weights=record['weights_sha256'],init_ns=init,run_ns=clock()-t,graph=g)


def summary(rows,n):
    scores=[]
    totals=[]
    for i,seed in enumerate(PRIMARY['seeds']):
        arms=rows[i*2:i*2+2][::(-1 if i%2 else 1)]
        require([r["arm"] for r in arms]==list(ARMS),"arms")
        pair=[]
        for r in arms:
            require(r["seed"]==seed and r["open_base"]==51820000+100*i,"seed")
            require(len(r['games'])==2*n,"count")
            require(r["forwards"]==sum(r["graph"]["replay"].values())+sum(r["graph"]["fallback"].values()),"dispatch")
            y=[]
            for idx,(j,side,op,out,calls,elapsed) in enumerate(r['games']):
                require((j,side)==divmod(idx,2) and op==random.Random(r["open_base"]+j).sample(range(9),2),"schedule")
                b=position(op)
                for m,blocks,sims,dt in calls:
                    require(0<=blocks<=4 and 0<=sims<=64 and dt>0,"budget")
                    b=child(b,m)
                require(end(b) is not None and end(b)*(-1)**side==out and sum(c[3] for c in calls)<=elapsed,"outcome")
                y.append((out+1)/2)
            pair.append(np.mean(y))
        scores.append(pair)
        totals.append([r["run_ns"]/1e6 for r in arms])
    require(len(rows)==2*len(PRIMARY["seeds"]),"coverage")
    delta=np.diff(scores,axis=1).ravel()
    m=float(delta.mean())
    h=float(stats.t.ppf(.975,len(delta)-1)*stats.sem(delta))
    return dict(binary=BINARY,arms=ARMS,n_games=len(rows)*2*n,mean_scores=np.mean(scores,axis=0).tolist(),
                delta=m,ci95_paired_t=[m-h,m+h],seed_deltas=delta.tolist(),mean_run_ms=np.mean(totals,axis=0).tolist(),
                graph_hits=sum(sum(r['graph']['replay'].values()) for r in rows),
                fallback_forwards=sum(sum(r['graph']['fallback'].values()) for r in rows),
                default_promotion=False,scope="exploratory equal virtual cap, not equal wall time")


def main():
    configure_deterministic_runtime(51820000,use_cuda=True)
    torch.set_num_threads(1)
    binary=os.environ["QUARTZ_BIN"]
    folder=Path(sys.argv[1])
    dst=Path(sys.argv[2])
    n=32
    env=dict(os.environ,OMP_NUM_THREADS="1",RAYON_NUM_THREADS="1",Q170_CACHE_FAST="1",QUARTZ173_PROD="1")
    rows=[]
    with QuartzServer(binary,env=env) as cpu, gzip.open(dst,'xt') as out:
        for i,line in enumerate((folder/'rows.jsonl').read_text().splitlines()):
            r=trial(cpu,binary,folder,json.loads(line),i//2,n)
            out.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
            out.flush()
            rows.append(r)
    print(json.dumps(summary(rows,n),indent=2))


if __name__=="__main__":
    main()
