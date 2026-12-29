"""No truth enters training. Cross-moment diagnostics use a fresh panel."""
import json
from statistics import mean, stdev
from pathlib import Path
from run import frozen, SEEDS, KINDS, N, sign, generator, law, torch, outer, fingerprint

ROOT = Path(__file__).parent


def paired(x):
    d=mean(x)
    h=stdev(x)*2.5705818366/(len(x)**.5)
    return [round(v,6) for v in (d,d-h,d+h)]


def overlap(a,b):
    def subspace(m):
        stack=m.permute(1,0,2).reshape(8,-1)
        return torch.linalg.svd(stack,full_matrices=False).U[:,:2]
    return float(((subspace(a).T@subspace(b))**2).sum()/2)


@torch.no_grad()
def geometry(name,seed,digest):
    f=frozen(name,seed)
    assert fingerprint(f)==digest
    g=generator(seed+500000)
    w=law(seed).double()
    m=torch.zeros((4,64),dtype=torch.double)
    for _ in range(64):
        x=torch.randn(256,6,2,8,generator=g)
        m+=sign(f(x)).T.double()@outer(*x.unbind(2)).double()
    m=m.view_as(w)
    return [overlap(m,w),overlap(m.mT,w.mT)]


def summarize(pilot=False):
    rows=list(map(json.loads,(ROOT/('pilot.jsonl' if pilot else 'rows.jsonl')).read_text().splitlines()))
    assert len(rows)==48
    out={}
    for b in ('fixed','timed'):
        raw={}
        for k in KINDS+(('narrow','moment') if b=='fixed' else ()):
            s=sorted([v for v in rows if v['budget']==b and v['kind']==k],key=lambda v:v['seed'])
            assert tuple(v['seed'] for v in s)==SEEDS
            for v in s:
                assert v['test']==v['nominal'][0] and v['steps']>0
                if b=='fixed':
                    assert v['steps']==256
            vals=[v['test']*100/N for v in s]
            raw[k]=vals
            z=dict(cpu_wall=[round(sum(u),5) for u in zip(*(v['total'] for v in s))],
                   steps=[v['steps'] for v in s])
            for c in ('nominal','longer'):
                a=[sum(u) for u in zip(*(v[c] for v in s))]
                z[c]=[round(x*100/(6*N*t),5) if i!=3 else x
                      for i,(x,t) in enumerate(zip(a,[1,3,3,4,4,1]))]
            if b=='timed' and not pilot:
                z['subspace']=[round(mean(u),6) for u in zip(*(
                    geometry(k,v['seed'],v['digest']) for v in s))]
            out[b+'_'+k]=z
        for k in raw:
            if k!='projected':
                out[b+'_projected_vs_'+k]=paired([u-v for u,v in zip(raw['projected'],raw[k])])
    return out


if __name__=='__main__':
    assert __debug__
    torch.set_num_threads(1)
    print(json.dumps({'main':summarize(),'pilot':summarize(True)},indent=1,sort_keys=True))
