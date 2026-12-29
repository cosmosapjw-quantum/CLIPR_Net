"""One observed order per board. Historical archive preparation is outside policy clocks."""
import json
import sys
from pathlib import Path
from time import process_time, perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from archives import load, digest
from clipr_discovery.board_field import BoardField, FAMILIES, margin

SEEDS=range(41020,41024)
HERE=Path(__file__).parent


def binary(x):
    return torch.where(x>=0,1.,-1.)


def delayed(committed,y):
    # Commit the entire mini-batch with fixed weights. Drain two ticks after its last choice.
    if y.ndim!=1 or y.shape!=committed.shape:
        raise ValueError("one released bit per decision")
    queue=torch.empty(len(y)+2,dtype=torch.bool)
    queue[2:]=committed.eq(y)
    return queue[2:]


def minibatches(n,seed):
    generator=torch.Generator().manual_seed(seed+900000)
    rem=torch.empty(0,dtype=torch.long)
    while True:
        order=torch.cat([rem,torch.randperm(n,generator=generator)])
        end=len(order)//16*16
        yield from order[:end].view(-1,16)
        rem=order[end:]


@torch.inference_mode()
def decide(model,x,q,ablate=None):
    parts=[]
    for start in range(0,len(x),16):
        scores=model(x[start:start+16],ablate)
        parts.append(binary(margin(scores,q[start:start+16])))
    return torch.cat(parts)


def pack(x):
    return np.packbits(x.gt(0).numpy()).tobytes().hex()


def elapsed(start):
    return [process_time()-start[0],perf_counter()-start[1]]


def run(panel,seed,family,steps=None,limit=None,small=False,fused=False):
    (x,q,y,_),(xt,qt,yt,full)=panel
    start=process_time(),perf_counter()
    torch.manual_seed(seed)
    if family=='pointwise':
        model=BoardField('cnn',x.size(2))
        model.block=torch.nn.Sequential(torch.nn.Conv2d(12,9,1),torch.nn.SiLU(),torch.nn.Conv2d(9,12,1))
    else:
        model=BoardField(family,x.size(2),fused=fused)
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for count,b in enumerate(minibatches(len(x),seed),1):
        logits=margin(model(x[b]),q[b])
        d=binary(logits.detach())
        bit=delayed(d,y[b,0])
        target=torch.where(bit,d,-d)
        opt.zero_grad(set_to_none=True)
        loss=F.softplus(-target*logits).mean()
        loss.backward()
        opt.step()
        if count>=steps if steps else process_time()-start[0]>=limit:
            break
    model.eval()
    fit=elapsed(start)
    pred=decide(model,xt,qt)
    hits=int(delayed(pred,yt[:,0]).sum())
    total=elapsed(start)
    assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in model.parameters())
    if small:
        return
    notes=dict(seed=seed,family=family,steps=count,fit=fit,total=total,score=hits,signs=pack(pred),
               parameters=sum(p.numel() for p in model.parameters()),state=digest(*model.parameters()),
               full=int(pred.eq(full[:,0]).sum()))
    if limit is not None or steps!=40:
        for intervention in ('flat','no_lift'):
            if intervention=='flat' and family not in ('capsule_se','capsule_attn','transformer'):
                continue
            if intervention=='no_lift' and not model.caps:
                continue
            notes[intervention]=pack(decide(model,xt,qt,intervention))
    return notes


def main(quartz,replay=None,fused=False,point=False):
    methods=("pointwise",) if point else FAMILIES
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    replay_iter=iter(map(json.loads,replay.read_text().splitlines())) if replay else None
    for tag in ('g15','o8'):
        panel,notes=load(quartz,tag)
        tiny=[tuple(v[:32] for v in p) for p in panel]
        for family in methods:
            if not fused or family in ("capsule_attn","transformer"):
                run(tiny,77,family,steps=3,small=True,fused=fused)
        debt=dict.fromkeys(methods,0.)
        reserve=dict.fromkeys(methods,.16)
        for i,seed in enumerate(SEEDS):
            for k in methods[i:]+methods[:i]:
                if fused and k not in ("transformer","capsule_attn"):
                    continue
                for regime in ('fixed','timed'):
                    prior=next(replay_iter) if replay else {}
                    steps=prior.get('steps',40 if regime=='fixed' else None)
                    limit=max(.1,1.4+debt[k]-reserve[k]) if regime=='timed' else None
                    out=run(panel,seed,k,steps,limit,fused=fused)
                    out.update(regime=regime,game=tag)
                    if regime=='timed':
                        debt[k]+=1.4-out['total'][0]
                        reserve[k]=out['total'][0]-out['fit'][0]
                    if replay:
                        assert set(out)==set(prior)
                        assert all(out[key]==prior[key] for key in out if key not in ('total','fit'))
                    else:
                        print(json.dumps(out,allow_nan=False),flush=True)
        if replay:
            print('reproduced',tag,flush=True)
    if replay:
        assert next(replay_iter,None) is None


if __name__=='__main__':
    assert __debug__
    fused='--fused' in sys.argv[2:]
    path=HERE/('fused.jsonl' if fused else 'rows.jsonl')
    point='--point' in sys.argv[2:]
    if point:
        assert not fused
        path=HERE/'point.jsonl'
    main(sys.argv[1],path if '--replay' in sys.argv[2:] else None,fused,point)
