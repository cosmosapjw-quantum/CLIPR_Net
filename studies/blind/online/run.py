"""Compute and re-run matched total budgets in unknown context regions."""
import json,sys
from pathlib import Path
import torch
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'readers'))
from fit import World, train, clocks, elapsed, init, gen, digest, fingerprint, regions
from clipr_discovery.monitor import Monitor

ARMS=[(k,m) for k in ['direct','both','moment','se'] for m in ['always','probe','passive','orient']]
ARMS.append(('moment','pooled'))
SEEDS=range(46100,46106)
N=48
PANELS=['reverse','brief','partial','stable']


def fixtures(s):
    sim=World(s)
    (names,x,z,r),(truth,idx,u)=sim.draw(gen(s+400000),N*784)
    args=tuple(v.numpy().reshape(784,N,*v.shape[1:]) for v in (names,x,z,r))
    assert np.all(np.sort(args[0],axis=2)==np.arange(8))
    middle=idx==1
    out={}
    for p in PANELS:
        e=240 if p=='brief' else 544
        mask=middle.clone()
        if p=='partial':
            mask &= z<sim.cuts.mean()
        if p=='stable':
            mask.fill_(False)
        changed=mask.reshape(784,N).clone()
        changed[:224]=False
        changed[e:]=False
        y=torch.where(.7*truth*(1-2*changed.flatten().float())+.2*r>=u,1.,-1.)
        out[p]=y.numpy().reshape(784,N)[:e+240],mask.numpy().reshape(784,N)[:e+240],e
    return args,out


def eval_rows(w,cuts,mode,seed,inp,y,e):
    t=clocks()
    model=Monitor(w,cuts,N,mode,seed+500000)
    calls,thin,off,bits=np.empty((4,*y.shape),dtype=bool)
    for i in range(len(y)):
        d,calls[i],thin[i],off[i]=model._step_validated(*(v[i] for v in inp),None if i<2 else bits[i-2])
        bits[i]=d==y[i]
    return elapsed(t),(calls,thin,off,bits)


def diagnostics(trace,affected,e):
    calls,thin,off,hits=trace
    assert not (calls&thin).any()
    def stat(a,b,m):
        return [int(t[a:b][m[a:b]].sum()) for t in [np.ones_like(hits),calls,thin,off,hits]]
    def wait(a,b,flag):
        # First visit to an affected z in the desired mode. This includes
        # time waiting for a visit and is capped at the end of the phase.
        match=(off[a:b]==flag)&affected[a:b]
        return [int((~match.any(0)).sum()),int(np.where(match.any(0),match.argmax(0),b-a).sum())]
    return dict(total=stat(0,len(hits),np.ones_like(hits)),inside=stat(224,e,affected),
        outside=stat(224,e,~affected),ret=stat(e,e+240,affected),
        entry=wait(224,e,True),first_on=wait(e,e+240,False),
        prefix=digest(*(v[:224] for v in trace)),record=digest(*trace))


def trial(kind,mode,s,data,target,steps):
    start=clocks()
    net,k=train(kind,s,World(s),start,target,steps)
    cost=elapsed(start)
    with torch.no_grad():
        w=net.field().numpy()
        reg=regions(w)
    inp,panels=data
    total=elapsed(start)
    times={}
    traces={}
    for p,(y,mask,e) in panels.items():
        times[p],traces[p]=eval_rows(w,reg,mode,s,inp,y,e)
        total=[i+j for i,j in zip(total,times[p])]
    stats={p:diagnostics(traces[p],mask,e) for p,(_,mask,e) in panels.items()}
    assert len(set(z['prefix'] for z in stats.values()))==1
    return dict(kind=kind,mode=mode,seed=s,weight=fingerprint(net),steps=k,
                cells=int(reg.max()+1),fit=cost,total=total,times=times,results=stats)


def check():
    inp,panels=fixtures(21)
    y,_,e=panels['reverse']
    w=np.random.default_rng(5).normal(size=(96,28))
    reg=np.arange(96)//32
    for mode in ('passive','probe','orient','always','pooled'):
        _,tr=eval_rows(w,reg,mode,21,inp,y,e)
        mod=y.copy()
        mod[300:]*=-1
        _,alt=eval_rows(w,reg,mode,21,inp,mod,e)
        for a,b in zip(tr[:3],alt[:3]):
            assert np.array_equal(a[:302],b[:302])
        assert (tr[3][:300]==alt[3][:300]).all()
        assert (tr[3][300:302]!=alt[3][300:302]).all()
        if mode in ('passive','pooled'):
            assert (tr[0]^tr[1]).all()
    print('lag, single output and witness isolation passed')


def main():
    init()
    if '--check' in sys.argv:
        return check()
    replay='--replay' in sys.argv
    prev=iter(map(json.loads,(ROOT/'runs.jsonl').read_text().splitlines())) if replay else None
    carry=dict.fromkeys(ARMS,0.)
    reserve=dict.fromkeys(ARMS,.34)
    warm=fixtures(818)
    for a in [('direct','always'),('moment','passive'),('both','orient'),('se','probe')]:
        trial(*a,818,warm,0,6)
    for i,s in enumerate(SEEDS):
        data=fixtures(s)
        j=(5*i)%len(ARMS)
        for a in ARMS[j:]+ARMS[:j]:
            r=next(prev) if replay else {}
            row=trial(*a,s,data,max(.10,1.65+carry[a]-reserve[a]),r.get('steps'))
            carry[a]+=1.65-row['total'][0]
            reserve[a]=row['total'][0]-row['fit'][0]
            if replay:
                assert all(r[k]==v for k,v in row.items() if k not in ('fit','total','times')), (s,a)
            else:
                print(json.dumps(row,allow_nan=False),flush=True)
    if replay:
        assert next(prev,None) is None
        print('replay succeeded for 102 fits and 408 panels')

if __name__=='__main__':
    assert __debug__
    main()
