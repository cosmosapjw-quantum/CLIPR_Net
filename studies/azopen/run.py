"""Paired width-eight gate experiment. No import of the earlier transfer policies."""
import time, sys, math
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import board8 as g
from board8 import np,torch,nn

DATA=HERE/'engine'
SEEDS=range(1250,1258)
TRAIN=np.where(g.ROOT & (g.B.sum(1)<=8))[0]
TEST=np.where(g.B.sum(1)>8)[0]
assert set(g.ORBIT[TRAIN]).isdisjoint(g.ORBIT[TEST])
X=torch.cat((g.STATE,torch.eye(8).expand(len(g.B),-1,-1)),-1)
class Selector(nn.Module):
    def __init__(self,obj):
        super().__init__()
        self.obj=obj
        self.a=nn.Linear(11,16)
        self.qkv=nn.Linear(16,24)
        self.b=nn.Linear(24,16)
        self.c=nn.Linear(16,3)
        assert sum(p.numel() for p in self.parameters())==1051
    def forward(self,x,replace=None,linear=False):
        h=self.a(x).tanh()
        q,k,v=self.qkv(h).chunk(3,-1)
        s=(q@k.transpose(1,2) if self.obj else k.transpose(1,2)@v)/math.sqrt(8)
        a=s if linear else s.softmax(-1)
        if replace is not None:a=replace
        l=a@v if self.obj else q@a
        return self.c(self.b(torch.cat((h,l),-1)).tanh().mean(1)),a

def load(seed):
    with np.load(DATA/'frozen.npz') as z:
        m=g.Net().eval().requires_grad_(False)
        m.load_state_dict({k:torch.tensor(z[f'{seed}.{k}']) for k in m.state_dict()})
        logits,v,h,_=g.lookup(m)
        p=logits.softmax(1).tolist()
        q=(logits+torch.tensor(h@z[f'{seed}.w'])).softmax(1).tolist()
        return p,q,v

def play(seed,tag,env,states,ids):
    p,q,v=env
    opening=g.Search(p,v)
    tail=g.Search(p,v)
    records=[]
    start=time.perf_counter()
    for s,j in zip(states,ids,strict=True):
        k=3*(int(j)+1)
        b=(opening.evals,opening.edges,tail.calls,tail.evals,tail.edges)
        a,c=g.root(opening,int(s),q,k)
        r=g.play(tail,int(s),a)
        after=(opening.evals,opening.edges,tail.calls,tail.evals,tail.edges)
        records.append((s,j,r,a,*c,*(y-x for x,y in zip(b,after))))
    elapsed=time.perf_counter()-start
    z=np.array(records,dtype=np.int16)
    assert opening.calls==2*len(z) and opening.sims==12*len(z) and tail.sims==12*tail.calls
    assert (z[:,4:12].sum(1)==12).all()
    return z,dict(seed=seed,policy=tag,n=len(z),wins=int((z[:,2]==1).sum()),
       mean_k=float((z[:,1].mean()+1)*3),root_calls=opening.calls,root_sims=opening.sims,
       root_evals=opening.evals,root_edges=opening.edges,tail_plies=tail.calls,tail_evals=tail.evals,
       tail_edges=tail.edges,tail_sims=tail.sims,seconds=elapsed)
