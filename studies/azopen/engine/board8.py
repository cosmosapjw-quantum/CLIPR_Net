"""Self-play with context votes and pre-search allocation of a fixed root budget."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import sys, math, json, csv, time, itertools
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.use_deterministic_algorithms(True)
D=8
S=3**D
K=12
B=np.array(list(itertools.product(range(3),repeat=D)))
P3=3**np.arange(D-1,-1,-1)
assert np.array_equal(B@P3,np.arange(S))
LEGAL=[list(np.flatnonzero(x).astype(int).tolist()) for x in B]
STEP=np.full((S,D),-1,int)
for st,x in enumerate(B):
    for a in LEGAL[st]:
        y=x.copy(); y[a]-=1
        if x[a-1] and x[(a+1)%D]:
            y[(a+(1 if x[a]==2 else -1))%D]-=1
        STEP[st,a]=y@P3
        assert 0<=STEP[st,a]<st and 1<=int((x-y).sum())<=2
NEXT=STEP.tolist()
ORBIT=np.min([np.roll(B,i,1)@P3 for i in range(D)],axis=0)
ROOT=(B>0).sum(1)>1
TR=np.where(ROOT & (B.sum(1)<=6))[0]
TE=np.where(ROOT & (B.sum(1)>6))[0]
assert set(ORBIT[TR]).isdisjoint(ORBIT[TE])
STATE=F.one_hot(torch.tensor(B),3).to(torch.float64)
MASK=torch.tensor(B==0)
SPLITS=np.arange(0,13,3)
POLICIES=('k0','k3','k6','k9','k12','constant','adaptive')
NARMS=len(SPLITS)

class Net(nn.Module):
    """Shared directed messages, three role capsules, equivariant policy."""
    def __init__(self):
        super().__init__()
        self.content=nn.Linear(3,8)
        self.message=nn.Linear(24,8)
        self.vote=nn.Linear(16,3*6)
        self.role=nn.Linear(16,3)
        self.read=nn.Linear(22,16)
        self.pi=nn.Linear(16,1)
        self.val=nn.Linear(16,1)
    def forward(self,x):
        c=F.silu(self.content(x))
        g=F.silu(self.message(torch.cat((c.roll(1,1),c,c.roll(-1,1)),dim=-1)))
        u=torch.cat((c,g),dim=-1)
        votes=self.vote(u).unflatten(-1,(3,6))
        b=self.role(u)
        for step in range(2):
            r=b.softmax(-1)
            s=(r.unsqueeze(-1)*votes).sum(1)
            square=s.square().sum(-1,keepdim=True)
            v=s*square.clamp_min(1.e-24).sqrt()/(1.+square)
            if step==0:
                b=b+(votes*v[:,None]).sum(-1)
        h=F.silu(self.read(torch.cat((u,r@v),dim=-1)))
        return self.pi(h).squeeze(-1),self.val(h.mean(1)).tanh().squeeze(-1),h,r

@torch.no_grad()
def lookup(model):
    logits,v,z,r=model(STATE)
    allowed=(~MASK).double()
    mean=(z*allowed[:,:,None]).sum(1)/allowed.sum(1,keepdim=True).clamp_min(1)
    h=((z-mean[:,None])*allowed[:,:,None]).numpy()
    assert abs(h.sum(1)).max()<1.e-10
    return logits.masked_fill(MASK,-1.e6),v.tolist(),h,r.numpy()
class Search:
    """Root is already expanded. Edge values are in the parent player's frame."""
    def __init__(self,p,v):
        self.p=p;self.v=v;self.calls=0;self.evals=0;self.sims=0;self.edges=0
    def __call__(self,st,prior=None,budget=K):
        assert st!=0 and 0<budget<=K
        self.sims+=budget
        self.calls+=1
        # keyed by (move path) via edge links, no transposition reuse
        def node(state,pp):
            return [state,pp,0,[0]*D,[0.]*D,[None]*D]
        root=node(st,self.p[st] if prior is None else prior)
        self.evals+=1
        for _ in range(budget):
            cur=root; path=[]
            while True:
                t,p,n,vis,sums,nodes=cur
                scale=1.5*math.sqrt(n+1);top=-1.e20;best=-1
                for a in LEGAL[t]:
                    count=vis[a]
                    score=(sums[a]/count if count else 0.)+p[a]*scale/(1+count)
                    if score>top:top,best=score,a
                self.edges+=1;path.append((cur,best));ns=NEXT[t][best]
                if ns==0:val=-1.;break
                if nodes[best] is None:
                    nodes[best]=node(ns,self.p[ns]);val=self.v[ns];self.evals+=1;break
                cur=nodes[best]
            for parent,a in reversed(path):
                val=-val;parent[2]+=1;parent[3][a]+=1;parent[4][a]+=val
        hist=root[3]
        assert sum(hist)==budget
        return hist.index(max(hist)),hist
def prefit(rng):
    m=Net()
    opt=torch.optim.Adam(m.parameters(),lr=.004)
    trace=[]
    for epoch in range(5):
        logits,v,_,_=lookup(m);p=logits.softmax(1).tolist()
        search=Search(p,v);inputs=[];targets=[];values=[]
        for initial in rng.choice(TR,128):
            s=int(initial);seq=[]
            while s:
                leg=LEGAL[s];pr=.75*np.array(p[s]);pr[leg]+=.25*rng.dirichlet(np.full(len(leg),.5))
                _,count=search(s,pr.tolist());pi=np.array(count)/K
                a=int(rng.choice(D,p=pi));seq.append((s,pi));s=NEXT[s][a]
            for j,(state,visits) in enumerate(seq):
                inputs.append(state);targets.append(visits);values.append(1. if (len(seq)-j)%2 else -1.)
        idx=torch.tensor(inputs);tv=torch.tensor(values);tp=torch.tensor(np.array(targets))
        for _ in range(48):
            sel=rng.integers(len(inputs),size=64);i=idx[sel]
            lp,est,_,_=m(STATE[i])
            loss=-(tp[sel]*lp.masked_fill(MASK[i],-1.e6).log_softmax(1)).sum(1).mean()+(tv[sel]-est).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        trace.append((search.calls,search.evals,loss.item()))
    return m.eval().requires_grad_(False),trace
def play(search,st,a):
    """A single completed game. Do not expose the unchosen move's outcome."""
    s=NEXT[st][a];assert s>=0
    z=1
    while s:
        j,_=search(s);s=NEXT[s][j];z=-z
    return z
def solve():
    # Post-hoc exact optimal-play labels only.
    value=np.full(S,-1)
    for i in range(1,S):value[i]=max(-value[NEXT[i][j]] for j in LEGAL[i])
    return value
def root(search,s,pc,k):
    """Separate search trees, base policy below both roots. Skip empty branches."""
    assert k in SPLITS
    if k==0:return search(s)
    if k==K:return search(s,pc[s])
    _,ca=search(s,budget=K-k)
    _,cb=search(s,pc[s],k)
    combined=[i+j for i,j in zip(ca,cb)]
    assert sum(combined)==K
    return combined.index(max(combined)),combined

def entropy(q):
    return -(q*np.log(q.clip(min=1.e-16))).sum(-1)

def features(base,corr,v,r):
    """Only frozen signals. No search counts, successors or rewards."""
    p=np.asarray(base);q=np.asarray(corr)
    return np.column_stack(((B>0).mean(1),v,entropy(p),entropy(q),p.max(1),q.max(1),
                            np.abs(p-q).sum(1)/2,entropy(r).mean(1),r.mean(1)))

def learn_gate(features,logs):
    states,idx,_,z=logs.T
    x=features[states]
    mu=x.mean(0);sd=np.maximum(x.std(0),1.e-6)
    x=(x-mu)/sd
    y=(NARMS*np.eye(NARMS)[idx]-1)*z[:,None]
    offset=y.mean(0)
    weights=np.linalg.solve(x.T@x+.01*len(x)*np.eye(x.shape[1]),x.T@(y-offset))
    return mu,sd,offset,weights

def choose(i,f,mu,sd,offset,weights):
    if i<NARMS:return int(SPLITS[i])
    score=offset if i==NARMS else offset+(f-mu)/sd@weights
    return int(SPLITS[score.argmax()])

def run(seed,folder):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    begin=time.perf_counter()
    model,trace=prefit(rng)
    time_fit=time.perf_counter()-begin
    t0=time.perf_counter()
    logits,v,h,r=lookup(model)
    base=logits.softmax(1).tolist()
    frozen=Search(base,v)
    discovery=[]
    for st in rng.choice(TR,1024):
        a=int(rng.choice(LEGAL[st]))
        discovery.append((st,a,play(frozen,st,a)))
    discovery=np.asarray(discovery)
    st,a,y=discovery.T
    x=h[st,a]
    G=x.T@x/len(x);mom=x.T@y/len(x)
    w=np.linalg.solve(G+.1*np.trace(G)/16*np.eye(16),mom)
    corr=(logits+torch.from_numpy(h@w)).softmax(1).tolist()
    f=features(base,corr,v,r)
    time_discover=time.perf_counter()-t0

    t0=time.perf_counter()
    split_train=Search(base,v);continuation=Search(base,v)
    sample=[]
    for st in rng.choice(TR,4096):
        i=int(rng.integers(NARMS))
        a,_=root(split_train,st,corr,int(SPLITS[i]))
        sample.append((st,i,a,play(continuation,st,a)))
    sample=np.array(sample)
    mu,sd,offset,weights=learn_gate(f,sample)
    time_gate=time.perf_counter()-t0
    assert split_train.sims==K*len(sample)
    # Validation games are independent runs in random order per policy.
    # No validation outcome enters policy choice or fitting.
    logs=np.empty((len(POLICIES),len(TE),12),dtype=np.int16)
    metrics={}
    for i in rng.permutation(len(POLICIES)):
        opening=Search(base,v);opp=Search(base,v)
        t0=time.perf_counter()
        root_time=0.
        for j in rng.permutation(len(TE)):
            s=int(TE[j])
            start=time.perf_counter()
            k=choose(i,f[s],mu,sd,offset,weights)
            a,counts=root(opening,s,corr,k)
            root_time+=time.perf_counter()-start
            before=opp.calls
            z=play(opp,s,a)
            logs[i,j]=(s,i,k,a,z,opp.calls-before,*counts)
        elapsed=time.perf_counter()-t0
        assert opening.sims==K*len(TE) and opp.sims==K*opp.calls
        metrics[i]=dict(seed=seed,policy=POLICIES[i],games=len(TE),root_sims=opening.sims,
                        root_trees=opening.calls,root_reads=opening.evals,root_edges=opening.edges,
                        continuation_moves=opp.calls,continuation_reads=opp.evals,
                        continuation_sims=opp.sims,root_seconds=root_time,total_seconds=elapsed)
    exact=solve() # strictly post hoc
    for i,log in enumerate(logs):
        st,_,k,a,z=log[:,:5].T
        optimal=-exact[STEP[st,a]]==exact[st]
        metrics[i].update(wins=int(sum(z>0)),win_pct=100*np.mean(z>0),optimal_pct=100*optimal.mean(),
                          changed_pct=100*np.mean(a!=logs[0,:,3]),mean_k=k.mean(),
                          **{f'n{l}':int(sum(k==l)) for l in SPLITS})
    np.savez_compressed(folder/f'seed_{seed}.npz',w=w,mu=mu,sd=sd,offset=offset,weights=weights,
                        logs=logs,discovery=discovery.astype(np.int16),sample=sample.astype(np.int16),
                        **{k:v.numpy() for k,v in model.state_dict().items()})
    train=dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),
               selfplay_moves=sum(a[0] for a in trace),selfplay_reads=sum(a[1] for a in trace),
               fit_seconds=time_fit,discover_moves=frozen.calls,discover_reads=frozen.evals,
               discover_seconds=time_discover,gate_root_sims=split_train.sims,gate_root_reads=split_train.evals,
               gate_follow_moves=continuation.calls,gate_follow_reads=continuation.evals,gate_seconds=time_gate,
               routing_entropy=entropy(r[TE]).mean(),routing_max=r[TE].max(-1).mean(),
               prior_tv=f[TE,6].mean())
    return train,[metrics[i] for i in range(len(metrics))]

def writecsv(file,rows):
    with file.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)

def main(path,start,stop):
    from scipy.stats import t
    folder=Path(path);folder.mkdir(exist_ok=False)
    print('roots',len(TR),len(TE),'orbits',len(set(ORBIT[TR])),len(set(ORBIT[TE])),flush=True)
    stats=[];data=[]
    for seed in range(start,stop):
        train,rows=run(seed,folder)
        stats.append(train);data.extend(rows)
        print(seed,*(round(float(d['win_pct']),3) for d in rows),
              'time',*(round(train[k],3) for k in ('fit_seconds','discover_seconds','gate_seconds')),flush=True)
        writecsv(folder/'training.csv',stats);writecsv(folder/'scores.csv',data)
    summary=dict(seeds=list(range(start,stop)),torch=str(torch.__version__),numpy=np.__version__)
    summary['training']={k:np.mean([d[k] for d in stats]) for k in stats[0] if k!='seed'}
    def interval(y):
        gap=t.ppf(.975,len(y)-1)*np.std(y,ddof=1)/np.sqrt(len(y)) if len(y)>1 else 0.
        return [y.mean(),y.mean()-gap,y.mean()+gap]
    for i,name in enumerate(POLICIES):
        group=data[i::len(POLICIES)]
        m={k:np.mean([d[k] for d in group]) for k in group[0] if k not in ('seed','policy')}
        m['adaptive_minus_pp']=interval(np.array([a['win_pct']-b['win_pct'] for a,b in zip(data[6::7],group)]))
        summary[name]=m
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
