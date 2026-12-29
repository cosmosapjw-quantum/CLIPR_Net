"""Train, check common fits and measure one deployed panel per run."""
import argparse
import hashlib
import json
import platform
import sys
import time

import torch
from clipr_discovery.bridge import Direct, Transport, allocate, exact_rates, solve
from world import SIZE, LONG, draw, execute, random_actions, states

SEEDS = tuple(range(64100, 64106))
CHECKPOINT = 96
PANEL = 4096
CAL = 6144
BATCH = 48
PRICES = (0., .25, .6, 1.)


def gen(i):
    return torch.Generator().manual_seed(i)


def clock():
    return time.process_time(), time.perf_counter()


def elapsed(t):
    return [u-v for u,v in zip(clock(), t)]


def params(model):
    return hashlib.sha256(b''.join(x.detach().numpy().tobytes()
                                   for x in model.parameters())).hexdigest()


@torch.no_grad()
def calibrate(model, seed, n=CAL):
    # Cell averages come from randomized allocations in separate worlds.
    g = gen(seed + 100000)
    good = torch.zeros(12, dtype=torch.float64)
    count = torch.zeros_like(good)
    reads = [0,0,n*(sum(SIZE)-12)]
    for offset in range(0, n, 256):
        rows = min(256, n-offset)
        r = draw(rows, SIZE, g)
        a = random_actions(rows, g)
        h = states(r)
        reads[0] += int((h%2).sum())
        reads[1] += int(a.sum())
        ix = (h*3+a).flatten()
        w = (torch.tensor(SIZE)-4).expand(rows, -1)
        _, hits = execute(r, a, model)
        good.scatter_add_(0, ix, hits.flatten().double())
        count.scatter_add_(0, ix, w.flatten().double())
    if count.min() <= 0:
        raise ValueError("calibration lacks support")
    return (good/count).view(4,3), reads


@torch.no_grad()
def panel(model, seed, rates, size=SIZE, p=.25, n=PANEL, price=0., strategy='table'):
    g = gen(seed + 200000 + 100*size[-1])
    w = torch.tensor(size)-4
    out = torch.zeros(14, dtype=torch.long)
    for offset in range(0, n, 256):
        rows = min(256, n-offset)
        r = draw(rows, size, g, p)
        h = states(r)
        if strategy == 'table':
            a = allocate(h, w, rates, price)
        elif strategy == 'split':
            a = torch.tensor([0, 1, 1]).expand(rows,-1)
        elif strategy == 'none':
            a = torch.zeros_like(h)
        else:
            raise ValueError(strategy)
        _, hits = execute(r, a, model)
        out[0] += hits.sum()
        out[1] += rows*w.sum()
        out[2] += a.sum()
        out[3] += (h%2).sum()
        out[4] += ((h==0) & (a==0)).sum()
        out[5] += ((h==1) & (a==2)).sum()
        for k in range(4):
            out[6+2*k] += (hits*(h==k)).sum()
            out[7+2*k] += (w*(h==k)).sum()
    return out.tolist()


def run(seed, kind, seconds, steps=None, small=False, reserve=0., project=False):
    # Stop at the first update after the training CPU target and checkpoint.
    # The primary clock also charges construction, calibration and evaluation.
    t = clock()
    size = 512 if small else PANEL
    torch.manual_seed(seed)
    g = gen(seed)
    net = {'direct':Direct, 'transport':Transport}[kind]()
    opt = torch.optim.Adam(net.parameters(), lr=.02)
    i, access = 0, [0, 0, 0]
    checkpoint = 8 if small else CHECKPOINT
    while True:
        r = draw(BATCH, SIZE, g)
        a = random_actions(BATCH, g)
        access[0] += int((states(r)%2).sum())
        access[1] += int(a.sum())
        access[2] += BATCH*(sum(SIZE)-12)
        margins, _ = execute(r, a, net)
        loss = torch.nn.functional.softplus(-margins).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        i += 1
        if i == checkpoint:
            saved = {k:x.detach().clone() for k,x in net.state_dict().items()}
        if i >= checkpoint and (i >= steps if steps is not None else elapsed(t)[0] >= seconds-reserve):
            break
    train = elapsed(t)
    rates, cal_reads = calibrate(net, seed, n=768 if small else CAL)
    unrestricted = rates
    if project:
        # Estimate effective single-report error on the two one-report strata.
        phat = min(.5, max(0., 1.-float((rates[0,1]+rates[1,0])/2)))
        rates = exact_rates(phat)
    through = elapsed(t)
    result = panel(net, seed, rates, n=size)
    total = elapsed(t)
    row = dict(seed=seed, model=kind, updates=i, train_reads=access, calibration_reads=cal_reads,
               times=[train, through, total], reserve=reserve, digest=params(net), primary=result,
               rates=rates.tolist())
    if project:
        row['error']=phat
        row['unrestricted']=panel(net,seed,unrestricted)
    if kind == 'transport':
        row['coefficients']=[net.link.item(), *net.gains.exp().tolist()]
    # The following are separate offline diagnostics, never used to tune a fit.
    if not small:
        row['prices']=[panel(net,seed,rates,price=c) for c in PRICES[1:]]
        row['same']=panel(net,seed,exact_rates())
        row['long']=panel(net,seed,rates,size=LONG)
        row['noise']=panel(net,seed,rates,p=.4)
        row['none']=panel(net,seed,rates,strategy='none')
        net.load_state_dict(saved)
        row['checkpoint']=panel(net,seed,exact_rates())
    return row


def baseline(seed):
    t=clock()
    result=panel(solve,seed,exact_rates())
    cost=elapsed(t)
    return dict(seed=seed, model='analytic', primary=result, times=[None,None,cost],
                prices=[panel(solve,seed,exact_rates(),price=c) for c in PRICES[1:]],
                none=panel(solve,seed,None,strategy='none'),
                split=panel(solve,seed,None,strategy='split'),
                greedy=panel(solve,seed,exact_rates().clamp(max=1.).index_select(
                    1,torch.tensor([0,1,1]))),
                long=panel(solve,seed,exact_rates(),size=LONG),
                noise=panel(solve,seed,exact_rates(.4),p=.4))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--replay')
    ap.add_argument('--seconds',type=float,default=4.)
    a=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(platform.python_version(),torch.__version__,file=sys.stderr)
    # Common startup, including lazy Adam import. No state shared with any run.
    for kind in ('direct','transport'):
        row=run(9,kind,0,steps=12,small=True)
        if a.smoke:
            print(json.dumps(row))
    if a.smoke:
        return
    if a.replay:
        with open(a.replay) as stream:
            for line in stream:
                ref=json.loads(line)
                k=ref['model']
                s=ref['seed']
                z=baseline(s) if k=='analytic' else run(s,k,0,steps=ref['updates'],project='error' in ref)
                del z['times'],ref['times']
                z.pop('reserve',None)
                ref.pop('budget',None)
                ref.pop('reserve',None)
                if z!=ref:
                    raise RuntimeError((s,k,[x for x in z if z[x]!=ref[x]]))
                print('reproduced',s,k,flush=True)
        return
    overhead = {}
    for name in ('direct','transport'):
        prototype={'direct':Direct, 'transport':Transport}[name]()
        t=clock()
        pilot,_=calibrate(prototype, 305)
        panel(prototype,305,pilot)
        overhead[name]=elapsed(t)[0]
    print(overhead,file=sys.stderr)
    for j,s in enumerate(SEEDS):
        for k in ('direct','transport')[::1-2*(j%2)]:
            print(json.dumps(run(s,k,a.seconds,reserve=overhead[k]),allow_nan=False),flush=True)
        print(json.dumps(baseline(s)),flush=True)


if __name__=='__main__':
    main()
