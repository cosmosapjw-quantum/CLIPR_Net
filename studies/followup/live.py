"""Run the forward experiment frozen in production/followup/protocol.json."""
import argparse
from collections import deque
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import time

from clipr_net.quartz import QuartzServer
from .route import (ARMS, D4, BINARY, PROTO, Router, board_histories, canonical,
                    check_binary, child, end, held, position)

clock = time.monotonic_ns


def dump(path, data):
    payload=(json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()
    path.write_bytes(gzip.compress(payload,mtime=0) if path.suffix==".gz" else payload)


def train(q, histories, seed, out):
    # Torch is charged for the learner, never imported by the deployed router.
    started = clock()
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    pool = [b for b in histories if not held(b)]
    rng = random.Random(seed)
    actions = [Router("one"), Router("four")]
    queue = deque()
    records = []
    for t in range(6144+8):
        if queue and queue[0][0] == t:
            _, row = queue.popleft()
            records.append(row)
        if t>=6144:
            continue
        b = rng.choice(pool)
        moves = list(histories[b])
        sign = (-1)**len(moves)
        a = rng.getrandbits(1)
        z = actions[a].request(q,moves,seed+10000+t)
        b1 = child(b,z[0])
        moves.append(z[0])
        # This is a single realized rollout, with a fixed continuation policy.
        while end(b1) is None:
            m = q.move("tictactoe",way="direct",moves=moves,seed=seed+100000+t*10+len(moves),iters=16)["move"]
            b1 = child(b1,m)
            moves.append(m)
        y = sign*end(b1)
        bit = (y+1)//2 if y else rng.getrandbits(1)
        queue.append((t+8,[t,t+8,b.hex(),a,bit,z,moves]))
    assert len(records)==6144 and not queue
    acquired = clock()
    # Importance-weighted centered advantage, not an imputed opposite outcome.
    def xx(bs):
        return torch.tensor([[0 if not b[i] else 1 if b[i]==1+((9-b.count(0))%2) else -1
                              for i in range(9)] for b in bs],dtype=torch.float32)
    perms = torch.tensor(D4)
    net = torch.nn.Sequential(torch.nn.Linear(9,24),torch.nn.Tanh(),torch.nn.Linear(24,1))
    def pred(x):
        return net(x[:,perms]).mean(dim=1).flatten()
    opt = torch.optim.Adam(net.parameters(),lr=.01)
    x = xx([bytes.fromhex(r[2]) for r in records])
    y = torch.tensor([(2*r[3]-1)*(2*r[4]-1) for r in records],dtype=x.dtype)
    losses=[]
    for _ in range(10):
        for idx in torch.randperm(len(x)).split(128):
            opt.zero_grad()
            loss = (pred(x[idx])-y[idx]).square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            losses.append(float((pred(x)-y).square().mean()))
    with torch.no_grad():
        reps = sorted(set(map(canonical,histories)))
        values = dict(zip(reps,pred(xx(reps)).tolist()))
    cut = sorted(values[canonical(b)] for b in pool)[(2*len(pool))//3]
    table = {b:4 if values[canonical(b)]>=cut else 1 for b in histories}
    Router("learned",table)
    dump(out/"caps.json.gz", dict(schema=1,binary=BINARY,cut=cut,
         net={k:v.tolist() for k,v in net.state_dict().items()},table={b.hex():v for b,v in table.items()}))
    dump(out/"training.json.gz",records)
    return dict(torch=str(torch.__version__),n=len(records),seed=seed,delay=8,losses=losses,
                acquire_ns=acquired-started,train_total_ns=clock()-started,train_pool=len(pool),
                parameter_count=sum(z.numel() for z in net.parameters()))


def validate(q, hist, routers, seeds):
    rows=[]
    for s in seeds:
        rng=random.Random(s)
        boards=[b for b in hist if held(b)]
        rng.shuffle(boards)
        for i,b in enumerate(boards):
            order=list(ARMS)
            rng.shuffle(order)
            move_seed = (s-81228000)*100000+i
            result=[routers[name].request(q,hist[b],move_seed) for name in order]
            rows.append([s,move_seed,b.hex(),list(hist[b]),order,result])
    return rows


def matches(q, routers, start):
    records=[]
    for i in range(32):
        rng=random.Random(start+i)
        opening=rng.sample(range(9),2)
        for side in (0,1):
            order=list(ARMS)
            rng.shuffle(order)
            for name in order:
                path=opening.copy()
                b=position(path)
                turns=[]
                opp_ns=0
                while end(b) is None:
                    seed=(start+i)*10+len(path)
                    if len(path)%2==side:
                        z=routers[name].request(q,path,seed)
                        turns.append(z)
                        m=z[0]
                    else:
                        t=clock()
                        q.configure("tictactoe",clear_cache=True)
                        m=q.move("tictactoe",way="direct",moves=path,seed=seed,iters=64)["move"]
                        opp_ns+=clock()-t
                    b=child(b,m)
                    path.append(m)
                records.append([i,side,name,path,(-1)**side*end(b),turns,opp_ns])
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    out=parser.parse_args().directory
    out.mkdir(parents=True,exist_ok=False)
    binary=os.environ["QUARTZ_BIN"]
    check_binary(binary)
    config=json.loads(PROTO.read_bytes())
    assert config["binary"]==BINARY and config["policies"]==list(ARMS)
    seeds=config["seeds"]
    hist=board_histories()
    start=clock()
    with QuartzServer(binary) as q:
        meta=train(q,hist,seeds["training"],out)
    dump(out/"train.json",meta)
    print("train done",meta,flush=True)
    setup=clock()
    routers = {name:(Router.load(out/"caps.json.gz",binary) if name=="learned" else Router(name)) for name in ARMS}
    load_ns=clock()-setup
    with QuartzServer(binary) as q:
        for a in ARMS:
            routers[a].request(q,(),313)
        result=validate(q,hist,routers,seeds["eval"])
        dump(out/"decisions.json.gz",result)
        print("decisions",len(result),flush=True)
        games=matches(q,routers,seeds["games"])
        dump(out/"games.json.gz",games)
    meta=dict(binary=BINARY,protocol=hashlib.sha256(PROTO.read_bytes()).hexdigest(),
              decisions=len(result),games=len(games),load_ns=load_ns,total_ns=clock()-start,
              fields=["move","cap","actual_blocks","sims","end_to_end_ns"])
    dump(out/"run.json",meta)
    print(meta)


if __name__=="__main__":
    main()
