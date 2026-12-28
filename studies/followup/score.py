"""Sealed finite-board diagnostic, separate from training and deployment."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
import random
import numpy as np

from .route import (ARMS, D4, BINARY, PROTO, ROOT, Router, board_histories, canonical,
                    check_binary, child, end, held, position)


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


@lru_cache(None)
def value(b):
    # Value for the side about to act, including the player after a terminal move.
    if end(b) is not None:
        return end(b)*(-1)**(9-b.count(0))
    return max(-value(child(b,m)) for m in range(9) if b[m]==0)


def interval(pairs):
    # Bootstrap a hypothetical mixture of orbit clusters, weighted by board counts.
    # No uncertainty for a census of these particular positions and seeds.
    import numpy as np
    groups=defaultdict(list)
    for key,d in pairs:
        groups[key].append(d)
    x=np.array([[sum(row),len(row)] for row in groups.values()])
    rng=np.random.default_rng(81228901)
    a=x[rng.integers(len(x),size=(5000,len(x)))].sum(axis=1)
    return np.quantile(a[:,0]/a[:,1],[.025,.975]).tolist()


def check(z):
    m,k,blocks,sims,ns=z
    require(all(type(v) is int for v in z) and k in (1,2,4) and 0<=blocks<=k
            and 0<=sims<=16*k and ns>0,"engine contract")


def replay(path):
    def read(name):
        file=path/(name+".json.gz")
        return json.loads(gzip.decompress(file.read_bytes())) if file.exists() else json.loads((path/(name+".json")).read_bytes())
    records=read("decisions")
    train=read("training")
    meta=read("train")
    run=read("run")
    cfg=json.loads(PROTO.read_bytes())
    require(run["binary"]==BINARY and run["protocol"]==sha256(PROTO.read_bytes()).hexdigest(),"identity")
    caps=read("caps")
    require(caps["binary"]==BINARY,"weights")
    table={bytes.fromhex(b):n for b,n in caps["table"].items()}
    routes={a:Router(a,table if a=="learned" else None) for a in ARMS}
    hist=board_histories()
    pool=[b for b in hist if not held(b)]
    unseen=set(hist)-set(pool)
    require(len(hist)==4520 and len(train)==6144 and meta["n"]==6144,"state coverage")
    require(not set(map(canonical,pool)) & set(map(canonical,unseen)), "split contamination")
    rng=random.Random(cfg["seeds"]["training"])
    for t,(iss,release,h,a,y,z,moves) in enumerate(train):
        b=bytes.fromhex(h)
        require(iss==t and release==t+8 and b==rng.choice(pool) and a==rng.getrandbits(1),"off-policy record")
        check(z)
        k=len(hist[b])
        require(z[1]==1+3*a and moves[:k]==list(hist[b]) and moves[k]==z[0],"logged action")
        f=child(position(moves[:-1]),moves[-1])
        require(end(f) is not None,"truncated")
        outcome=end(f)*(-1)**k
        require(y==((outcome+1)//2 if outcome else rng.getrandbits(1)),"reward")
    # Re-evaluate the frozen weights using only NumPy, before accessing value().
    w={k:np.asarray(v) for k,v in caps["net"].items()}
    keys=sorted(set(map(canonical,hist)))
    x=np.asarray([[0 if not v else 1 if v==1+(9-b.count(0))%2 else -1 for v in b] for b in keys])
    y=np.tanh(x[:,np.array(D4)]@w["0.weight"].T+w["0.bias"])@w["2.weight"].T+w["2.bias"]
    logits=dict(zip(keys,y.mean(axis=1).flatten()))
    cut=sorted(logits[canonical(b)] for b in pool)[2*len(pool)//3]
    require(abs(cut-caps["cut"])<1e-6 and all((logits[canonical(b)]>=cut)==(table[b]==4) for b in hist),"deployed table")
    results=defaultdict(list)
    expected=[]
    for seed in cfg["seeds"]["eval"]:
        rng=random.Random(seed)
        boards=[b for b in hist if b in unseen]
        rng.shuffle(boards)
        for i,b in enumerate(boards):
            order=list(ARMS)
            rng.shuffle(order)
            expected.append((seed,(seed-81228000)*100000+i,b,order))
    require(len(records)==len(expected)==run["decisions"],"sample")
    cycles=0
    orbit=[]
    for (s,m,h,moves,names,zz),expected_row in zip(records,expected):
        b=bytes.fromhex(h)
        require((s,m,b,names)==expected_row and tuple(moves)==hist[b] and len(zz)==len(ARMS),"order")
        orbit.append(canonical(b))
        for name,z in zip(names,zz):
            check(z)
            require(z[1]==routes[name].cap(b),"cap")
            loss=value(b)+value(child(b,z[0]))
            require(0<=loss<=2,"negamax")
            results[name].append([*z,int(loss==0),loss])
    data={name:np.array(x) for name,x in results.items()}
    low,high=data["one"],data["four"]
    learned=data["learned"]
    policy=np.where((learned[:,1]==4)[:,None],high,low)
    cycles=int(np.sum(policy[:,0]!=learned[:,0]))
    report={}
    for name,x in data.items():
        hit=x[:,5]
        elapsed=x[:,4]
        delta=hit-high[:,5]
        savings=float(high[:,4].mean()-elapsed.mean())
        report[name]=dict(preserve=float(hit.mean()),errors=int((1-hit).sum()),mean_regret=float(x[:,6].mean()),
            score_by_seed=np.mean(hit.reshape(len(cfg["seeds"]["eval"]),-1),axis=1).tolist(),
            mean_us=float(elapsed.mean()/1000),p50_p90_p99_us=(np.quantile(elapsed,[.5,.9,.99])/1000).tolist(),
            sims=float(x[:,3].mean()),caps=dict(Counter(map(int,x[:,1]))),actual_blocks=dict(Counter(map(int,x[:,2]))),
            saved_time_fraction=savings/high[:,4].mean(),change_vs_four=float(delta.mean()),
            vs_four_cluster_sensitivity=interval(zip(orbit,delta)),
            same_action_as_matched_cap=int(np.sum(x[:,0]==np.where(x[:,1]==4,high[:,0],low[:,0]))) if name!="two" else None)
    games=read("games")
    require(len(games)==320==run["games"],"game count")
    slots=set()
    scores=defaultdict(list)
    costs=defaultdict(list)
    for i,side,name,moves,z,actions,opp_ns in games:
        key=(i,side,name)
        require(key not in slots and side in (0,1) and name in ARMS and i in range(32),"invalid game slot")
        slots.add(key)
        require(random.Random(cfg["seeds"]["games"]+i).sample(range(9),2)==moves[:2],"opening")
        terminal=child(position(moves[:-1]),moves[-1])
        require(end(terminal) is not None and z==(-1)**side*end(terminal),"outcome")
        require(len(actions)==len(moves[2+side::2]),"missing action")
        for ply,turn in zip(range(2+side,len(moves),2),actions):
            check(turn)
            require(moves[ply]==turn[0] and routes[name].cap(position(moves[:ply]))==turn[1],"route mismatch")
        scores[name].append(z)
        costs[name].append(sum(a[4] for a in actions)+opp_ns)
    for name,x in scores.items():
        report[name].update(wdl=[x.count(i) for i in (1,0,-1)],score=float((1+np.mean(x))/2),
                            match_total_with_opponent_ms=sum(costs[name])/1e6)
    gain=report["learned"]["saved_time_fraction"]
    total_fit=meta["train_total_ns"]+run["load_ns"]
    diff=(high[:,4]-learned[:,4]).mean()
    upper=np.maximum(low[:,5],high[:,5])-high[:,5]
    eligible=bool(gain>=.1 and diff>0 and learned[:,3].mean()<high[:,3].mean()
                  and report["learned"]["change_vs_four"]>=-.01 and not cycles)
    return dict(fit_plus_load_s=total_fit/1e9,training_samples=len(train),finite_test_boards=len(unseen),
                orbits=len(set(orbit)),paired=len(orbit),decision_calls=len(orbit)*len(ARMS),
                matched_cap_mismatches=cycles,primary_engineering_screen=eligible,
                break_even_calls=int(np.ceil(total_fit/diff)) if diff>0 else None,
                one_four_choice_oracle_gain_over_four=float(upper.mean()),
                better_low=int(upper.sum()),better_high=int(np.sum(low[:,5]<high[:,5])),
                decision_difference=int(np.sum(low[:,0]!=high[:,0])),
                distinct_learned_advantage=bool(eligible and all(report["learned"]["preserve"]>report[k]["preserve"]
                    and report["learned"]["mean_us"]<report[k]["mean_us"] for k in ("two","stage"))),
                results=report,default_change=False)


if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"production/followup/live"
    print(json.dumps(replay(folder),indent=2,allow_nan=False))
