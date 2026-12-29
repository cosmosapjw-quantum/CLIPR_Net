"""Run on one PyTorch CPU thread. Main outputs are sealed before diagnostics."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time
import torch
from torch import nn
from world import chosen, draw, generator, law, sign, shadow
from clipr_discovery.latent import ResponseField, outer

KINDS = ('generic','projected','dense')
SEEDS = tuple(range(81100,81106))
FIXED = 256
N = 8192
ROOT = Path(__file__).parent


def timepair(start):
    return [process_time()-start[0], perf_counter()-start[1]]


def forward(model, b):
    return chosen(model(b.pairs), b.query)


def fingerprint(model):
    return hashlib.sha256(b''.join(v.detach().numpy().tobytes()
                                   for v in model.parameters())).hexdigest()


@torch.no_grad()
def score(model, w, seed, length, n):
    g = generator(seed+300000+length*100)
    hits = 0
    for _ in range(n//256):
        b=draw(g,w,256,length)
        hits+=int(b.feedback(sign(forward(model,b))).sum())
    return hits


@torch.no_grad()
def audit(model, w, seed, length, n):
    g = generator(seed+300000+length*100)
    sums = torch.zeros(6,dtype=torch.long)
    matrix_err = []
    for _ in range(n//256):
        b = draw(g,w,256,length)
        f = model(b.pairs)
        predicted = sign(f)
        correct = b.feedback(chosen(predicted,b.query))
        # Interventions only after the predictions have been sealed.
        desired = sign(shadow(b.pairs,w))
        mask = torch.arange(4)[None] != b.query[:,None]
        broken = b.pairs.clone()
        broken[:,:,1] = broken[:,:,1].roll(1,1)
        roll = model(b.pairs.roll(1,1))
        if not torch.allclose(f,roll,atol=5e-5,rtol=1e-4):
            raise RuntimeError("permutation changed scores")
        sums += torch.tensor([correct.sum(),(predicted==desired)[mask].sum(),
                              (sign(model(broken))==desired)[mask].sum(),
                              (predicted!=sign(roll)).sum(),(predicted==desired).sum(),
                              (predicted==desired).all(dim=1).sum()])
        if model.kind in ('dense','projected'):
            matrix_err.append(float((f-shadow(b.pairs,model.matrix())).abs().max()))
    if matrix_err and max(matrix_err)>1.e-4:
        raise RuntimeError("compiled logits differ")
    return sums.tolist()


def fit(seed, name, target, count=0, smoke=False, save=False, pilot=False):
    start = process_time(),perf_counter()
    n = 512 if smoke else N
    torch.manual_seed(seed if pilot else seed+600000)
    w, g = law(seed), generator(seed)
    model = ResponseField('dense' if name=='moment' else name)
    if name=='moment':
        counts = torch.zeros(4)
        with torch.no_grad():
            model.lift.weight.zero_()
    else:
        opt = torch.optim.Adam(model.parameters(),lr=.006)
    i = 0
    while True:
        b = draw(g,w)
        if name=='moment':
            answers = b.cheap
        else:
            logit = forward(model,b)
            answers = sign(logit.detach())
        bits = b.feedback(answers)
        observed = torch.where(bits,answers,-answers)
        if name=='moment':
            with torch.no_grad():
                counts.index_add_(0,b.query,torch.ones_like(observed))
                model.lift.weight.index_add_(0,b.query,outer(*b.pairs.unbind(2))*observed[:,None])
        else:
            opt.zero_grad(set_to_none=True)
            nn.functional.softplus(-observed*logit).mean().backward()
            opt.step()
        i += 1
        if (i>=count if count else timepair(start)[0]>=target):
            break
    if name=='moment':
        with torch.no_grad():
            model.lift.weight.div_(counts.clamp_min(1)[:,None])
    fitcost = timepair(start)
    hits = score(model,w,seed,6,n)
    total = timepair(start)
    out = dict(seed=seed, kind=name, steps=i, fit=fitcost, total=total,
               digest=fingerprint(model), test=hits,
               nominal=audit(model,w,seed,6,n), longer=audit(model,w,seed,12,n))
    assert out['nominal'][0]==hits
    if save:
        pars = {k:v.detach().tolist() for k,v in model.state_dict().items()}
        (ROOT/'parameters'/f'{name}-{seed}.json').write_text(
            json.dumps(pars,separators=(',',':'),allow_nan=False)+'\n')
    return out


def frozen(name, seed):
    path=ROOT/'parameters'/f'{name}-{seed}.json'
    model=ResponseField(name)
    model.load_state_dict({k:torch.tensor(v) for k,v in json.loads(path.read_text()).items()})
    return model.eval()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--replay', type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if a.replay:
        for line in a.replay.read_text().splitlines():
            r=json.loads(line)
            f=fit(r['seed'],r['kind'],0,count=r['steps'],pilot=a.replay.name=='pilot.jsonl')
            for k in ('nominal','longer','test','steps','digest'):
                if f[k]!=r[k]:
                    raise RuntimeError((r['seed'],r['kind'],k))
            if r['budget']=='timed' and a.replay.name!='pilot.jsonl':
                assert fingerprint(frozen(r['kind'],r['seed']))==r['digest']
            print('verified',r['seed'],r['kind'],r['budget'],flush=True)
        return
    for k in KINDS+('narrow','moment'):
        fit(533,k,0,count=9,smoke=True)
    if a.smoke:
        print('smoke passed')
        return
    (ROOT/'parameters').mkdir(exist_ok=True)
    remains = dict.fromkeys(KINDS,0.)
    reserve = dict.fromkeys(KINDS,.05)
    for j,s in enumerate(SEEDS):
        for k in KINDS+('narrow','moment'):
            r = fit(s,k,0,count=FIXED)
            print(json.dumps(dict(**r,budget='fixed'),allow_nan=False),flush=True)
        for k in KINDS[j%3:]+KINDS[:j%3]:
            limit = max(.1,2.+remains[k]-reserve[k])
            r = fit(s,k,limit,save=True)
            remains[k]+=2.-r['total'][0]
            reserve[k]=r['total'][0]-r['fit'][0]
            print(json.dumps(dict(**r,budget='timed',limit=limit),allow_nan=False),flush=True)


if __name__=='__main__':
    main()
