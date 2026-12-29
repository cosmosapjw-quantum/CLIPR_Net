"""Frozen learned fields with delayed feedback. The simulator alone owns outcome arrays."""
from pathlib import Path
import hashlib
import json
import sys
from time import process_time, perf_counter
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
FIT = ROOT.parent/'fit'
sys.path.insert(0,str(FIT))
from run import SEEDS, frozen, fingerprint, law, generator, sign, chosen, outer, draw, ResponseField
from clipr_discovery.retire import Gate

N = 64
READERS = ['generic','projected','compressed']
MODES = ['always','adaptive','recent','never']
PANELS = ['steady','zero','reverse','brief','mixed']


def records(p):
    return list(map(json.loads,p.read_text().splitlines()))


def restore(k,s):
    if k!='compressed':
        model=frozen(k,s)
        v,=[v for v in records(FIT/'rows.jsonl')
            if v['budget']=='timed' and v['kind']==k and v['seed']==s]
    else:
        v,=[v for v in records(FIT/'control.jsonl') if v['compressed'] and v['seed']==s]
        w,g=law(s),generator(s)
        raw=torch.zeros(4,64)
        c=torch.zeros(4)
        for _ in range(v['steps']):
            b=draw(g,w)
            outcome=torch.where(b.feedback(b.cheap),b.cheap,-b.cheap)
            raw.index_add_(0,b.query,outer(*b.pairs.unbind(2))*outcome[:,None])
            c.index_add_(0,b.query,torch.ones_like(outcome))
        def p(x):
            u=torch.linalg.svd(x.transpose(0,1).reshape(8,32),full_matrices=False).U[:,:3]
            return u@u.T
        m=(raw/c[:,None]).view(4,8,8)
        model=ResponseField('dense')
        model.lift.weight.copy_((p(m)@m@p(m.mT)).reshape(4,64))
    assert fingerprint(model)==v['digest']
    return model.eval()


def source(s):
    g=generator(s+700000)
    x=torch.randn(896,N,6,2,8,generator=g)
    j=torch.arange(N)%4
    w=law(s)[j]
    truth=sign(((x[:,:,:,0]@w)*x[:,:,:,1]).sum((2,3)))
    r=2*torch.randint(2,(896,N),generator=g).float()-1
    u=2*torch.rand((896,N),generator=g)-1
    return x,j,r.numpy(),truth.numpy(),u.numpy()


def targets(panel,j,r,truth,u):
    end=272 if panel=='brief' else 512
    a=np.full(r.shape,.7)
    if panel!='steady':
        a[256:end,(j.numpy()<2 if panel=='mixed' else slice(None))]=0 if panel=='zero' else -.7
    y=np.where(a*truth+.2*r>=u,1.,-1.)
    return y[:end+384],end


def latency(a,start,end,target,eligible):
    m=a[start:end,eligible]==target
    seen=m.any(0)
    return [m.shape[1],int((~seen).sum()),int(np.where(seen,m.argmax(0),len(m)).sum())]


def digest(*arrays):
    return hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()


@torch.inference_mode()
def execute(s,net,x,j,r,y,mode,end):
    begin=process_time(),perf_counter()
    tmax,n=y.shape
    online=mode in ('adaptive','recent')
    gate=Gate(n,s+800000,mode) if online else None
    paid=np.empty_like(y,dtype=bool)
    state=np.empty_like(paid)
    correct=np.empty_like(paid)
    called=0
    for t in range(tmax):
        if online:
            use=gate.choose(None if t<2 else correct[t-2])
            paid[t]=use
            state[t]=gate.active
            pred=r[t].copy()
            ix=torch.from_numpy(np.flatnonzero(use))
            if len(ix):
                pred[use]=sign(chosen(net(x[t].index_select(0,ix)),j[ix])).numpy()
                called+=len(ix)
            gate.commit(pred,r[t])
        elif mode=='always':
            pred=sign(chosen(net(x[t]),j)).numpy()
            called+=n
            paid[t]=state[t]=True
        else:
            pred=r[t]
            paid[t]=state[t]=False
        correct[t]=pred==y[t]
    elapsed=[process_time()-begin[0],perf_counter()-begin[1]]
    assert called==paid.sum()
    # Diagnostics begin after the last decision.
    assert (correct[~paid]==(r[:tmax][~paid]==y[~paid])).all()
    z=dict(total=correct.size,hits=int(correct.sum()),calls=called,times=elapsed,
           early=int((~state[:256]).any(0).sum()),ever=int((~state).any(0).sum()),
           trace=digest(paid,state,correct),first=digest(paid[:256],state[:256],correct[:256]))
    for name,mask in [('low',j.numpy()<2),('high',j.numpy()>=2)]:
        z[name]=dict(trace=digest(paid[:,mask],state[:,mask],correct[:,mask]),
            off=latency(state,256,end,False,mask & state[255]),
            back=latency(state,end,tmax,True,mask & ~state[end-1]),
            calls=[int(paid[a:b,mask].sum()) for a,b in [(0,256),(256,end),(end,tmax)]])
    return z,paid,state,correct


def rotate(x,i):
    i%=len(x)
    return x[i:]+x[:i]


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    replay=len(sys.argv)>1 and sys.argv[1]!='--test'
    old=iter(records(Path(sys.argv[1]))) if replay else None
    for i,s in enumerate(SEEDS):
        x,j,r,truth,u=source(s)
        if i==0:
            assert x.shape==(896,N,6,2,8)
            y,e=targets('reverse',j,r,truth,u)
            for k in READERS:
                net=ResponseField(k if k!='compressed' else 'dense')
                execute(s,net,x,j,r,y,'adaptive',e)
            if len(sys.argv)>1 and sys.argv[1]=='--test':
                test(s,net,x,j,r,y,e)
                return
        for k in rotate(READERS,i):
            net=restore(k,s)
            for panel in PANELS:
                y,end=targets(panel,j,r,truth,u)
                for mode in rotate(MODES,i+PANELS.index(panel)):
                    obj=execute(s,net,x,j,r,y,mode,end)[0]
                    obj.update(seed=s,reader=k,panel=panel,mode=mode,weight=fingerprint(net))
                    if replay:
                        prev=next(old)
                        prev.pop('times')
                        obj.pop('times')
                        assert obj==prev,(s,k,panel,mode)
                    else:
                        print(json.dumps(obj,allow_nan=False),flush=True)
    if replay:
        assert next(old,None) is None
        print('All 360 trajectories reproduced, timing excluded')


def test(s,net,x,j,r,y,e):
    counts=[]
    h=net.register_forward_pre_hook(lambda net,args:counts.append(len(args[0])))
    _,p,a,c=execute(s,net,x,j,r,y,'adaptive',e)
    assert sum(counts)==p.sum() and 0<p.sum()<p.size
    assert any(m<N for m in counts)
    counts.clear()
    execute(s,net,x,j,r,y,'never',e)
    assert not counts
    h.remove()
    changed=y.copy()
    changed[310:]*=-1
    _,q,b,d=execute(s,net,x,j,r,changed,'adaptive',e)
    assert np.array_equal(q[:312],p[:312]) and np.array_equal(b[:312],a[:312])
    assert np.array_equal(d[:310],c[:310])
    assert (d[310:312]!=c[310:312]).all()
    print('PASS partial dispatch, zero dispatch and delayed suffix test')


if __name__=='__main__':
    assert __debug__
    main()
