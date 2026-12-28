"""Role addressing with a private response port, no gradient across observations."""
import json, time, sys, statistics as stats, math, platform
import torch
from torch import nn
from torch.nn import functional as F

D=12
B=192
ORDER=('direct','chain','field')
BASE=1_637_900
TRAIN=1.80
TEST=.22
LAG=2

def clock():
    return time.process_time_ns(),time.monotonic_ns()

def since(t):
    return tuple((x-y)*1e-9 for x,y in zip(clock(),t))

def gen(seed):
    return torch.Generator().manual_seed(seed)

def perm(g,n,b):
    return torch.rand(b,n,generator=g).argsort(dim=-1)

def batch(g,n,b=B):
    assert b%2==0 and n%2==0 and 2<=n<=D
    i=torch.arange(b)
    # Only the simulator sees the cross-code. Permutations do not vary across fits.
    P=perm(gen(4181),D,2)
    def addresses():
        c=torch.randint(2,(b,),generator=g)
        a=perm(g,D,b)[:,:n]
        name=P[c[:,None],a]
        target=torch.randint(n,(b,),generator=g)
        return c,a,name,target
    c,a,k,root=addresses()
    e,t,h,_=addresses()
    mapping=perm(g,n,b)
    end=mapping[i,root]
    values=(perm(g,n,b)<n//2).long()*2-1
    # Independent controls use the same rows. No task has a public label.
    return (c,a[i,root],k,e,t,h),mapping,values,root,end

def read(x,index):
    assert index.ndim==1 and len(x)==len(index)
    return x.gather(1,index[:,None]).flatten()

def squash(s):
    r=s.square().sum(-1,keepdim=True)
    return s*r.clamp_min(1e-12).sqrt()/(1+r)

class Reader(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.field=kind!='direct'
        self.proj=nn.Linear(2*D,D,bias=False)
        if self.field:
            # 1-by-1 convolutions over two context channels per query coordinate.
            self.stem=nn.Conv1d(2*D,16,1)
            self.ops=nn.ModuleList(nn.Conv1d(16,16,1) for _ in range(3))
            self.parents=[int(torch.randint(j,(1,),generator=gen(615+j))) for j in (1,2,3)]
            self.vote=nn.Linear(16,D)
            self.lift=nn.Linear(D,D,bias=False)

    def forward(self,q,c,keys,disable=False,chain=False):
        code=F.one_hot(q+D*c,2*D).float()
        raw=self.proj(code)
        if not self.field:
            return raw.gather(1,keys)
        h=[F.silu(self.stem(code.unsqueeze(-1)))]
        for j,op in enumerate(self.ops):
            src=h[-1] if (self.kind=='chain' or chain) else (h[-1]+h[self.parents[j]])*.5
            h.append(h[-1]+F.silu(op(src)))
        vote=squash(self.vote(h[-1].squeeze(-1)))
        query=raw+vote
        # Cross-attention between the query capsule and the set of displayed tags.
        # The contextual role weights bind visible one-hot tag contents.
        logits=query.gather(1,keys)
        if disable:
            return logits
        weights=logits.softmax(1)
        reconstruction=torch.zeros_like(query).scatter(1,keys,weights)
        error=query-reconstruction
        return logits+self.lift(error).gather(1,keys)

def sample(logits,g):
    lp=logits.log_softmax(1)
    with torch.no_grad():
        # Gumbel-max with a generator independent of the simulator.
        idx=(logits-torch.empty_like(logits).exponential_(generator=g).log()).argmax(1)
    return idx,read(lp,idx)

def draw(model,public,mapping,y,g):
    c,q,k,e,t,h=public
    b=len(q)//2
    # Short half receives a query about a terminal sign. Long half starts one layer earlier.
    i,logp=sample(model(q[b:],c[b:],k[b:]),g)
    q2=read(t[b:],read(mapping[b:],i))
    joint=torch.cat((q[:b],q2))
    keys=torch.cat((k[:b],h[b:]))
    ctx=torch.cat((c[:b],e[b:]))
    j,logp2=sample(model(joint,ctx,keys),g)
    answer=read(y,j)
    return answer, torch.cat((logp2[:b],logp2[b:]+logp))

def returns(batch_,answer):
    _,_,y,root,end=batch_
    b=len(root)//2
    return (answer==read(y,torch.cat((root[:b],end[b:])))).float()

def fit(kind,seed,limit=TRAIN):
    t0=clock()
    torch.manual_seed(seed)
    g=gen(seed+11000)
    agent=gen(seed+22000)
    net=Reader(kind)
    opt=torch.optim.Adam(net.parameters(),lr=.021)
    pending=[]
    fixed=None
    issued=0
    # Recompute neither old predictions nor old probes. Delayed policy gradients
    # are evaluated at the issued parameters and applied two batches later.
    while True:
        if max(since(t0))>=limit:
            break
        x=batch(g,4)
        answer,lp=draw(net,*x[:3],agent)
        bit=returns(x,answer)
        # Only the simulator's delay queue retains the feedback and frozen Jacobian.
        grad=torch.autograd.grad(-((bit-.5)*lp).mean(),tuple(net.parameters()))
        pending.append(grad)
        issued+=1
        if len(pending)>LAG:
            for p,v in zip(net.parameters(),pending.pop(0)):
                p.grad=v
            opt.step()
            opt.zero_grad(set_to_none=True)
        if issued==128+LAG:
            fixed={k:v.detach().clone() for k,v in net.state_dict().items()}
    spent=since(t0)
    return net.eval(), fixed, dict(seconds=spent,issued=issued,updates=issued-len(pending),
        parameters=sum(p.numel() for p in net.parameters()),parents=getattr(net,'parents',[]))

def play(model,public,mapping,y,mode='live'):
    c,q,k,e,t,h=public
    a=model(q,c,k,mode=='disable',mode=='chain').argmax(1)
    if mode=='short':
        return read(y,a),a,a
    # Static commits the physical address BEFORE receiving the map response.
    if mode=='static':
        j=torch.zeros_like(q)  # first row, uniform under exchangeable presentation
        v=read(y,j)
    next_query=read(t,read(mapping,a))
    selector=model(next_query,e,h,mode=='disable',mode=='chain').argmax(1)
    if mode=='static':
        return torch.where(j==selector,v,-v),a,j
    return read(y,selector),a,selector

@torch.no_grad()
def timed(model,seed,n,mode,limit=TEST):
    t=clock()
    g=gen(seed+33000+n)
    successes=0
    rows=[]
    while True:
        x=batch(g,n)
        y,_,_=play(model,*x[:3],mode)
        score=int((y==read(x[2],x[-1])).sum())
        elapsed=since(t)
        if max(elapsed)>limit:
            break
        successes+=score
        rows.append(score)
    return dict(batches=len(rows),wins=successes,head=rows[:32],seconds=elapsed)

@torch.no_grad()
def probes(model,seed,n):
    g=gen(seed+44000+n)
    total=0
    out={}
    for _ in range(32):
        scene=batch(g,n)
        pub,mapping,y,k,i=scene
        total+=len(y)
        target=read(y,i)
        def add(name,mask):
            out[name]=out.get(name,0)+int(mask.sum())
        r,a,b=play(model,pub,mapping,y)
        add('live',r==target)
        add('found',(a==k)&(b==i))
        add('short',play(model,pub,mapping,y,'short')[0]==read(y,k))
        for mode in ['static','disable','chain']:
            add(mode,play(model,pub,mapping,y,mode)[0]==target)
        # Exchange one true endpoint with a uniform opposite-sign endpoint.
        # This is a diagnostic intervention on the world, never sent as supervision.
        j=torch.rand(y.shape,generator=g).masked_fill(y==target[:,None],-1).argmax(1)
        newmap=torch.where(mapping==i[:,None],j[:,None],
                           torch.where(mapping==j[:,None],i[:,None],mapping))
        new=play(model,pub,newmap,y)[0]
        add('swapped',(r==target)&(new==-target))
        # Simultaneous reordering of public tags and sign records.
        p=perm(g,n,len(y))
        c,q,keys,e,t,h=pub
        public=(c,q,keys,e,t.gather(1,p),h.gather(1,p))
        m=p.argsort(1).gather(1,mapping)
        shuffled=play(model,public,m,y.gather(1,p))[0]
        add('reorder_errors',r!=shuffled)
        # A summary-sufficient positive control. Public count changes, no port.
        seen=torch.where(y==target[:,None],y,torch.zeros_like(y))
        add('count',seen.sum(1).sign()==target)
    out['total']=total
    return out

def run(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for kind in ORDER:
        fit(kind,100,.22)
    results=[]
    for j in range(8):
        for k in range(3):
            kind=ORDER[(k+j)%3]
            seed=BASE+j
            net,fixed,row=fit(kind,seed)
            row.update(kind=kind,seed=seed)
            assert fixed is not None
            for mode in (['live','static'] if j%2 else ['static','live']):
                row[mode]=timed(net,seed,8,mode)
            row['end']={n:probes(net,seed,n) for n in [4,8]}
            net.load_state_dict(fixed)
            row['early']={n:probes(net,seed,n) for n in [4,8]}
            results.append(row)
            print(kind,j,row['updates'],row['end'][8]['live'],flush=True)
            with open(path,'w') as f:
                json.dump(dict(results=results,batch=B,train=TRAIN,test=TEST,lag=LAG,
                     python=platform.python_version(),torch=str(torch.__version__)),f,indent=1)

if __name__=='__main__':
    run(sys.argv[1])
