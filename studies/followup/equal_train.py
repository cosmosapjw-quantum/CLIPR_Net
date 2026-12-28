"""Prospective training-time comparison. See equal_protocol.json for scope."""
from time import perf_counter_ns
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scipy import stats
from .gpu_train import (ARMS, configure_deterministic_runtime, generate_legal_selfplay_targets,
                        build_clipr_quartz_net, DEFAULT_ARCH_CFG, objective, save_canonical_weights,
                        policy_arena, sha256, require)

PRIMARY=dict(arms=list(ARMS), seeds=list(range(51320001,51320021)),seed_eval_offset=20000,
             training_games=256,pairs=128,training_target_ms=1250,train_stage_limit_ms=1400,
             total_limit_ms=1700,median_ratio_max=1.05,p90_ratio_max=1.10,
             estimand="mean paired score (W + 0.5 D)/games against seeded uniform, greedy policy without search",
             criterion="95% two-sided paired Student interval across twenty independent training seeds above +0.01, all deadlines, same data and timing ratios. No claim about engine Elo.",
             order="reverse arms every second seed, common opening empty, matched opponent draws and colors",
             accounting="warm single CPU thread. Generate positions, learn as many complete batches as possible, serialize, load and play. No padding. No test-time model selection. Charge overrun and keep every pair.")


def fit(folder, seed, arm, target, n=256, pairs=128):
    start=perf_counter_ns()
    until=start+int(target*1e6)
    configure_deterministic_runtime(seed,use_cuda=False)
    arrays=generate_legal_selfplay_targets(seed=seed,n_games=n)
    data=sha256(b"".join(a.tobytes() for a in arrays)).hexdigest()
    x,legal,action,result=map(torch.from_numpy,arrays)
    x=x.reshape(-1,17,3,3)
    net=build_clipr_quartz_net()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    g=torch.Generator().manual_seed(seed+17)
    steps=0
    while True:
        for ix in torch.randperm(len(x),generator=g).split(64):
            logits,v=net(x[ix])
            loss=objective(logits,v,legal[ix],action[ix],result[ix],arm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps+=1
            if perf_counter_ns()>=until:
                break
        if perf_counter_ns()>=until:
            break
    path=folder/f"{arm}_{seed}.clprw"
    meta=dict(arch_cfg=dict(DEFAULT_ARCH_CFG),seed=seed,arm=arm,steps=steps,train_sha256=data)
    digest,_=save_canonical_weights(path,net.state_dict(),meta)
    split=perf_counter_ns()
    arena=policy_arena(path,seed+PRIMARY['seed_eval_offset'],pairs)
    end=perf_counter_ns()
    return dict(**meta,weights_sha256=digest,training_ms=(split-start)/1e6,
                total_ms=(end-start)/1e6,arena=arena,n_positions=len(x))


def analyze(rows):
    require(len(rows)==2*len(PRIMARY['seeds']),"row count")
    times=[]
    scores=[]
    for i,s in enumerate(PRIMARY["seeds"]):
        a,b=rows[2*i:2*i+2][::(-1 if i%2 else 1)]
        require((a["arm"],b["arm"])==ARMS and a["seed"]==b["seed"]==s,"schedule")
        require(a["train_sha256"]==b["train_sha256"],"different positions")
        for r in (a,b):
            arena=r["arena"]
            require(arena["digest"]==r["weights_sha256"] and arena["seed"]==s+PRIMARY["seed_eval_offset"],"identity")
            require(len(arena["scores"])==2*PRIMARY["pairs"] and arena["score"]==(1+np.mean(arena["scores"]))/2,"score")
            require(0<r["training_ms"]<=r["total_ms"]<float('inf') and r["steps"]>0,"time")
        times.append([a['total_ms'],b['total_ms']])
        scores.append([a['arena']['score'],b['arena']['score']])
    misses=sum(r['total_ms']>PRIMARY["total_limit_ms"] or r["training_ms"]>PRIMARY["train_stage_limit_ms"] for r in rows)
    q=np.quantile(times,[.5,.9],axis=0)
    ratios=q.max(axis=1)/q.min(axis=1)
    delta=np.diff(scores,axis=1).ravel()
    m=float(delta.mean())
    h=float(stats.t.ppf(.975,len(delta)-1)*stats.sem(delta))
    ok=bool(not misses and ratios[0]<=PRIMARY["median_ratio_max"] and ratios[1]<=PRIMARY["p90_ratio_max"])
    return dict(scores=np.mean(scores,axis=0).tolist(),delta=m,deltas=delta.tolist(),ci95=[m-h,m+h],
                median_ms=q[0].tolist(),p90_ms=q[1].tolist(),ratios=ratios.tolist(),misses=misses,
                comparable=ok,met_primary=bool(ok and m-h>.01),engine_promotion=False)


def main():
    require(json.loads((Path(__file__).resolve().parents[2]/'production/followup/equal_protocol.json').read_text())==PRIMARY,"protocol mismatch")
    torch.set_num_threads(1)
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    for arm in ARMS:
        fit(out,51310000,arm,80,n=16,pairs=8)
    rows=[]
    with (out/'rows.jsonl').open('x') as fh:
        for i,s in enumerate(PRIMARY["seeds"]):
            for arm in ARMS[::(-1 if i%2 else 1)]:
                row=fit(out,s,arm,PRIMARY["training_target_ms"])
                fh.write(json.dumps(row,allow_nan=False)+'\n')
                fh.flush()
                rows.append(row)
    obj=analyze(rows)
    (out/'summary.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(json.dumps(obj))


if __name__=='__main__':
    main()
