"""Paired arrangements with equal oriented pair counts at every separation.
Follow-on to the public-context experiment. The learner observes no role labels.
"""
import time
import json
import sys
import itertools
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from search import gen, read, perm, sample, squash, since, clock

D=8
L=12
B=128
HORIZON=2
TRAIN=3.8
TEST=.24
SEEDS=range(1638900,1638908)
ARMS=('pair','triple','conv','field')
A=(0,1,4,6)
BSET=(0,1,3,7)
IX=torch.arange(L)
tri=torch.tensor(list(itertools.combinations(range(1,L),2)))
pair_idx=(IX[:,None]+IX[None,:])%L
t1,t2=((IX[None,:]+j[:,None])%L for j in tri.T)
world=torch.zeros(2,L)
world[0,list(A)]=1
world[1,list(BSET)]=1
P=perm(gen(7623),D,1)[0]
P=torch.stack((P,P.roll(1)))
assert (P[0]!=P[1]).all()

def features(x,kind):
    if kind=='pair':
        return (x[:,None,:]*x[:,pair_idx]).sum(-1)
    return (x[:,None,:]*x[:,t1]*x[:,t2]).sum(-1)


def scene(g,n=B):
    # Independent orientation-preserving shifts, fresh permutations and signs.
    c,shift=torch.randint(2,(2,2*n),generator=g),torch.randint(L,(2,2*n),generator=g)
    glyphs=world[c[:,:,None],(IX+shift[:,:,None])%L]
    q=torch.randint(D,(n,),generator=g)
    path=perm(g,D,n)
    y=(perm(g,D,n)<D//2).long()*2-1
    return (glyphs[0,:n],glyphs[1,:n],q),path,y,c[:,:n]

def target(scene,short=False):
    (x,z,q),path,y,c=scene
    i=P[c[0],q]
    j=i if short else P[c[1],read(path,i)]
    return read(y,j),i,j

class Router(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind in ('pair','triple'):
            size=L if kind=='pair' else len(tri)
            self.table=nn.Linear(size,D*D)
        else:
            self.stem=nn.Conv1d(1,12,3,padding=1,padding_mode='circular')
            self.ops=nn.ModuleList(nn.Conv1d(12,12,3,padding=1,padding_mode='circular') for _ in range(3))
            rng=gen(61731)
            self.src=[int(torch.randint(i+1,(1,),generator=rng)) for i in range(3)]
            self.table=nn.Linear(12,D*D)
        if kind=='field':
            self.assignment=nn.Linear(12,3)
            self.votes=nn.Linear(12,3*6)
            self.attn=nn.Linear(6,18,bias=False)
            self.decode=nn.Linear(6,12,bias=False)
            self.correct=nn.Linear(12,12,bias=False)
    def forward(self,x,name,mode='live'):
        if self.kind in ('pair','triple'):
            h=features(x,self.kind)
        else:
            history=[F.silu(self.stem(x[:,None,:]))]
            for op,j in zip(self.ops,self.src):
                u=history[-1]
                if self.kind=='field' and mode!='chain':
                    u=.5*(u+history[j])
                history.append(history[-1]+F.silu(op(u)))
            z=history[-1].transpose(1,2)
            h=z.mean(1)
            if self.kind=='field' and mode!='off':
                votes=self.votes(z).reshape(len(x),L,3,6)
                b=self.assignment(z)
                for step in range(1 if mode=='once' else 2):
                    a=b.softmax(-1)
                    fields=squash((a[...,None]*votes).sum(1))
                    if step==0 and mode!='once':
                        b=b+(votes*fields[:,None]).sum(-1)
                q,k,v=self.attn(fields).chunk(3,dim=-1)
                affinity=(q@k.transpose(1,2)/6**.5).softmax(-1)
                msg=fields if mode=='local' else fields+affinity@v
                lifted=self.decode(a@msg)
                err=z-lifted
                h=h+self.correct(torch.tanh(err).mean(1))
        if name is None:  # Representation probe before the policy layer
            return h
        logits=self.table(h).reshape(-1,D,D)
        return logits[torch.arange(len(x)),name]

def issue(net,world_,g,short):
    x,path,y,_=world_
    a,b,q=x
    old={k:v.detach().clone().requires_grad_() for k,v in net.named_parameters() if v.requires_grad}
    i,lp=sample(functional_call(net,old,(a,q)),g)
    if short:
        action=read(y,i)
    else:
        next_name=read(path,i)
        j,part=sample(functional_call(net,old,(b,next_name)),g)
        lp=lp+part
        action=read(y,j)
    return old,lp,action


class Delayed:
    """The environment stores one-bit reports until the chosen batch matures."""
    def __init__(self):
        self.queue=[]
    def submit(self,world_,short,issued):
        old,lp,y=issued
        self.queue.append((old,lp,y,world_,short))
        if len(self.queue)<=HORIZON:
            return None
        old,lp,answer,world_,short=self.queue.pop(0)
        bit=(answer==target(world_,short)[0]).float()
        return old,lp,bit


def fit(kind,seed,limit=TRAIN):
    t=clock()
    torch.manual_seed(seed)
    net=Router(kind)
    rng=gen(seed+9000)
    coins=gen(seed+19000)
    port=Delayed()
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    issued=0
    early=None
    while max(since(t))<limit:
        game=scene(rng)
        short=issued%2==0
        reply=port.submit(game,short,issue(net,game,coins,short))
        issued+=1
        if reply is not None:
            frozen,lp,bit=reply
            grad=torch.autograd.grad(-((bit-.5)*lp).mean(),tuple(frozen.values()))
            for name,v in zip(frozen,grad):
                net.get_parameter(name).grad=v
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if issued==130:
            early={k:v.detach().clone() for k,v in net.state_dict().items()}
    return net.eval(),early,dict(issued=issued,updates=max(0,issued-2),time=since(t),
                    n=sum(p.numel() for p in net.parameters()),src=getattr(net,'src',None))

def choose(net,inputs,path,y,mode='live'):
    a,b,q=inputs
    i=net(a,q,mode).argmax(-1)
    if mode=='short':
        return read(y,i),i,i
    if mode=='static':
        j=torch.zeros_like(q)
        v=read(y,j)
    next_name=read(path,i)
    second=net(b,next_name,mode).argmax(-1)
    if mode=='static':
        return torch.where(second==j,v,-v),i,j
    return read(y,second),i,second


@torch.no_grad()
def bench(net,seed,mode):
    t=clock()
    g=gen(seed+39000)
    scores=[]
    while True:
        w=scene(g)
        pred=choose(net,*w[:3],mode)[0]
        reward=int((pred==target(w)[0]).sum())
        elapsed=since(t)
        if max(elapsed)>TEST:
            break
        scores.append(reward)
    return dict(cost=elapsed,wins=sum(scores),batches=len(scores),head=scores[:16])

@torch.no_grad()
def probe(net,seed):
    rng=gen(seed+29000)
    stats={}
    def count(k,y):
        stats[k]=stats.get(k,0)+int(y.sum())
    for _ in range(32):
        world_=scene(rng)
        (a,b,q),path,y,c=world_
        signed,i,j=target(world_)
        guess,u,v=choose(net,*world_[:3])
        count('both',(i==u)&(j==v))
        count('first',i==u)
        count('live',guess==signed)
        count('short',choose(net,*world_[:3],'short')[0]==target(world_,True)[0])
        for m in (['static','off','local','chain','once'] if net.kind=='field' else ['static']):
            count(m,choose(net,*world_[:3],m)[0]==signed)
        # Change one context only. Condition on genuinely opposed final decisions.
        z=world[1-c[1]]
        other=(a,z,q),path,y,torch.stack((c[0],1-c[1]))
        new=target(other)[0]
        pred=choose(net,*other[:3])[0]
        count('opposed',new!=signed)
        count('opposed_success',(new!=signed)&(guess==signed)&(pred==new))
        count('shift_errors',choose(net,(a.roll(1,-1),b.roll(2,-1),q),path,y)[0]!=guess)
    return stats

def main(dest):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for kind in ARMS:
        fit(kind,9,.12)
    rows=[]
    for l,s in enumerate(SEEDS):
        for i in range(len(ARMS)):
            kind=ARMS[(l+i)%len(ARMS)]
            net,early,row=fit(kind,s)
            row.update(kind=kind,seed=s)
            for m in (['live','static'] if l%2 else ['static','live']):
                row[m]=bench(net,s,m)
            row['end']=probe(net,s)
            torch.save(net.state_dict(),str(dest)+'.'+kind+str(s)+'.pt')
            if early:
                net.load_state_dict(early)
                row['early']=probe(net,s)
            rows.append(row)
            with open(dest,'w') as f:
                json.dump(dict(rows=rows,train=TRAIN,test=TEST,batch=B,lag=HORIZON,torch=str(torch.__version__)),f,indent=1)
            print(kind,l,row['updates'],row['end']['live'],flush=True)

if __name__=='__main__':
    main(sys.argv[1])
