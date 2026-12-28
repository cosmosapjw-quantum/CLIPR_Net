"""Paired eager and captured measurements on a live, frozen QZ173 server."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
from time import monotonic_ns as now

import numpy as np
import torch
from clipr_net.quartz_gpu import encode_mnk_tictactoe_planes, configure_deterministic_runtime
from clipr_net.quartz import observed_way
from .graph_worker import paired
from .route import BINARY, ROOT, board_histories, position


def ensure(condition, why):
    if not condition:
        raise RuntimeError(why)


def raw(worker, reference=True):
    rng=random.Random(81172)
    hist=board_histories()
    paths=list(hist)
    rows=[]
    for n in (1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16):
        for _ in range(3):
            batch=[]
            for b in rng.sample(paths,n):
                batch.append(dict(planes=encode_mnk_tictactoe_planes(tuple(b),hist[b]),
                                  legal=[i for i,x in enumerate(b) if x==0]))
            z=worker._run_batch(batch)[0]
            rows.append(np.concatenate([np.r_[v,p] for v,p in z]))
    return np.concatenate(rows)


def request(server,worker,path,seed):
    start=now()
    server.configure("tictactoe",clear_cache=True)
    r=server.move("tictactoe",way="gpu",moves=path,seed=seed,iters=64,virtual_clock_blocks=4)
    elapsed=now()-start
    ensure(observed_way(r)=="gpu" and r["evaluator_sha256"]==worker.weights_sha256,"route")
    ensure(not position(path)[r["move"]] and r["clock"]=="virtual" and not r["deadline_miss"],"action")
    return [r["move"],r["root_value"],r["sims_total"],elapsed]


def bench(weights,n=320,*,census=False):
    configure_deterministic_runtime(7148021,use_cuda=True)
    torch.set_num_threads(1)
    rng=random.Random(7138675)
    hist=board_histories()
    paths=[p for p in hist.values() if census or len(p)<=5]
    if census:
        n=len(paths)
    trials=rng.sample(paths,n)
    binary=os.environ['QUARTZ_BIN']
    sizes=(1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16)
    with paired(binary,weights) as (base,normal):
        torch.cuda.synchronize()
        mem0=torch.cuda.memory_allocated()
        with paired(binary,weights,accelerate=True,sizes=sizes) as (worker,fast):
            extra=torch.cuda.memory_allocated()-mem0
            before=raw(base)
            after=raw(worker)
            diff=float(np.max(np.abs(before-after)))
            ensure(diff<1e-6,"logit or probability difference")
            for idx in range(10):
                for w,s in ((base,normal),(worker,fast)):
                    request(s,w,[],1000+idx)
            starts=[w.stats() for w in (base,worker)]
            counts0=worker.graph_counts()
            order=[i%2 for i in range(n)]
            rng.shuffle(order)
            pairs=[]
            for i,path in enumerate(trials):
                z=[None,None]
                for j in (order[i],1-order[i]):
                    w,s=((base,normal),(worker,fast))[j]
                    z[j]=request(s,w,path,73081900+i)
                pairs.append([path,73081900+i,order[i],*z])
            counts=worker.graph_counts()
            stats=[]
            for w,t0 in zip((base,worker),starts):
                t=w.stats()
                stats.append({key:t[key]-t0[key] for key in (
                    "live_rpc_calls","live_gpu_forwards","live_forward_hook_calls","live_items_evaluated","expired_skips")})
            counts={k:dict(Counter(counts[k])-Counter(counts0[k])) for k in ("replay","fallback")}
            capture=worker.capture_ns
            sockets=[Path(w.sock_path) for w in (base,worker)]
            digest=worker.weights_sha256
    ensure(not any(p.exists() for p in sockets),"socket leak")
    times=np.asarray([[r[-2][-1],r[-1][-1]] for r in pairs])/1e6
    mean=times.mean(axis=0)
    saving=mean[0]-mean[1]
    vs=[abs(x[-2][1]-x[-1][1]) for x in pairs]
    move_diff=sum(x[-2][0]!=x[-1][0] for x in pairs)
    sim_diff=sum(x[-2][2]!=x[-1][2] for x in pairs)
    ensure(stats[0]["live_gpu_forwards"]>0 and sum(counts["replay"].values())>0,"no execution")
    ensure(sum(sum(z.values()) for z in counts.values())==stats[1]["live_gpu_forwards"],"missing work")
    return dict(binary=BINARY,weights=digest,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                batch_sizes=list(sizes),count=n,worker_stats=stats,graph=counts,
                elapsed_mean_ms=mean.tolist(),p50_p90_p99_ms=np.quantile(times,[.5,.9,.99],axis=0).tolist(),
                capture_ms=capture/1e6,extra_allocated=extra,amortized_calls=int(np.ceil(capture/(saving*1e6))) if saving>0 else None,
                quality_preserving=not move_diff and not sim_diff and max(vs)<1e-6,
                output_max_abs=diff,checked_values=before.size,changed_moves=move_diff,
                changed_work=sim_diff,root_max_abs=max(vs),clean=True,
                mean_speedup=float(mean[0]/mean[1]),fields=["path","seed","graph_first","eager","graph"],
                per_call=["move","value","simulations","ns"],pairs=pairs)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--census",action="store_true")
    parser.add_argument("--n",type=int,default=320)
    parser.add_argument("--weights",type=Path,default=ROOT/"production/followup/pattern/terminal_0.clprw")
    args=parser.parse_args()
    result=bench(args.weights,args.n,census=args.census)
    with args.output.open('x') as f:
        json.dump(result,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='pairs'}))
