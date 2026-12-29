"""An invalid relation can become uncorrelated, not merely reversed."""
import numpy as np
import torch
import run
import json,sys
from pathlib import Path
from math import log

ARMS=[(k,m) for k in ('moment','se') for m in ('always','orient','passive','thirds','loss','fine_loss')]
W=range(64100,64106)
base=run.Monitor

class Loss(base):
    def __init__(self,*args):
        super().__init__(*args)
        self.score=self.score.astype(float)

    def _update(self,feedback):
        if self.t<2:
            return
        u=self.t%2
        region,valid,compare,emitted=self.pending[u]
        hit=(compare==emitted)==feedback
        key=self.idx,region
        inactive=self.off[key]
        delta=np.where(inactive,np.where(hit,log(.675/.5),log(.325/.5)),
                       np.where(hit,log(.5/.8),log(.5/.2)))
        score=np.maximum(0,self.score[key]+delta*valid)
        change=score>=np.where(inactive,log(4.),log(64.))
        self.score[key]=np.where(change,0.,score)
        self.off[key]^=change
        k,available,_,_=self.pending[1-u]
        available &= ~(change & (k==region))


def make(w,cuts,n,mode,seed):
    if mode in ('thirds','fine_loss'):
        order=np.arange(len(cuts))
        first=np.searchsorted(cuts,cuts)
        past=np.searchsorted(cuts,cuts,side='right')
        cuts=3*cuts+3*(order-first)//(past-first)
    cls=Loss if mode in ('loss','fine_loss') else base
    return cls(w,cuts,n,mode if mode in ('orient','always') else 'passive',seed)


def fixture(s):
    world=run.World(s)
    N=run.N
    (names,x,z,r),(truth,idx,u)=world.draw(run.gen(s+400000),N*784)
    args=tuple(v.numpy().reshape(784,N,*v.shape[1:]) for v in (names,x,z,r))
    assert np.all(np.sort(args[0],axis=2)==np.arange(8))
    rng=run.gen(s+600000)
    cut=world.cuts[0]+(.28+.44*torch.rand((),generator=rng))*(world.cuts[1]-world.cuts[0])
    l=(z<cut) if torch.rand((),generator=rng)<.5 else (z>=cut)
    old=world.w[1]
    edges=torch.triu_indices(8,8,1)
    used=edges[:,old!=0].flatten().sort().values
    while True:
        p=torch.randperm(8,generator=rng)[:6].view(3,2)
        if torch.equal(used,p.flatten().sort().values):continue
        pairs=torch.stack((world.left[1],world.right[1]),1)
        if (p.sort(1).values[:,None]==pairs).all(-1).any():continue
        break
    vals=torch.empty_like(x).scatter_(1,names,x)
    adj=2*torch.randint(2,(3,),generator=rng)-1
    new=torch.sign((vals[:,p].prod(-1)*adj).sum(1))
    data={}
    for key,inside,changed in [('rewire',idx==1,new),('part',(idx==1)&l,-truth),
                              ('steady',idx<0,truth)]:
        altered=inside.reshape(784,N).clone()
        altered[:224]=False
        altered[544:]=False
        y=torch.where(.7*torch.where(altered.flatten(),changed,truth)+.2*r>=u,1.,-1.)
        data[key]=(y.numpy().reshape(784,N),inside.numpy().reshape(784,N),544)
    return args,data


if __name__=='__main__':
    assert __debug__
    run.init()
    run.Monitor=make
    prev=iter(map(json.loads,Path(__file__).with_name("stress.jsonl").read_text().splitlines())) if '--replay' in sys.argv else None
    carry=dict.fromkeys(ARMS,0.)
    reserve=dict.fromkeys(ARMS,.20)
    for k,m in ARMS:
        run.trial(k,m,919,fixture(919),0,3)
    for i,s in enumerate(W):
        data=fixture(s)
        j=(i*5)%len(ARMS)
        for a in ARMS[j:]+ARMS[:j]:
            r=next(prev) if prev else {}
            v=run.trial(*a,s,data,max(.10,1.2+carry[a]-reserve[a]),r.get('steps'))
            carry[a]+=1.2-v['total'][0]
            reserve[a]=v['total'][0]-v['fit'][0]
            if prev:
                assert all(v[k]==r[k] for k in v if k not in ('total','fit','times'))
            else:
                print(json.dumps(v,allow_nan=False),flush=True)
    if prev:
        assert next(prev,None) is None
        print('72 supplemental fits and 216 panels reproduced')
