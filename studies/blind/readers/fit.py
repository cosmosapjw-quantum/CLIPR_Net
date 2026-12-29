"""Fixed and matched processor-time comparisons. One correctness report per bag."""
import sys,json,hashlib
from pathlib import Path
from time import process_time,perf_counter
import numpy as np
import torch
from clipr_discovery.unpaired import Reader, KINDS, ordered, cell, regions, G

ROOT=Path(__file__).parent
SEEDS=range(15100,15106)
def gen(seed):
    return torch.Generator().manual_seed(seed)
def signed(u):
    return torch.where(u>=0,1.,-1.)
def clocks():
    return process_time(),perf_counter()
def elapsed(t):
    return [a-b for a,b in zip(clocks(),t)]
def digest(*a):
    return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in a)).hexdigest()
def init():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

class World:
    def __init__(self,seed):
        g=gen(seed+100000)
        self.cuts=torch.tensor([-.55,.2])+.35*torch.rand(2,generator=g)
        sets=[]
        while len(sets)<3:
            a=torch.randperm(8,generator=g)[:6].view(3,2)
            m=torch.zeros(8,8)
            m[a[:,0],a[:,1]]=2*torch.randint(2,(3,),generator=g).float()-1
            m=m+m.T
            if all(not torch.equal(m.abs(),s.abs()) for s in sets):
                sets.append(m)
        i,j=torch.triu_indices(8,8,1)
        self.w=torch.stack(sets)[:,i,j]
        self.edges=torch.stack([torch.where(r)[0] for r in self.w])
        self.left,self.right=i[self.edges],j[self.edges]
        self.direction=self.w.gather(1,self.edges)

    def draw(self,g,n):
        x=2*torch.randint(2,(n,8),generator=g).float()-1
        names=torch.rand(n,8,generator=g).argsort(1)
        z=2*torch.rand(n,generator=g)-1
        r=2*torch.randint(2,(n,),generator=g).float()-1
        u=2*torch.rand(n,generator=g)-1
        j=torch.bucketize(z,self.cuts)
        s=signed((x.gather(1,self.left[j])*x.gather(1,self.right[j])*self.direction[j]).sum(1))
        return (names,x.gather(1,names),z,r),(s,j,u)

def target(hidden,r):
    s,_,u=hidden
    return signed(.7*s+.2*r-u)

def drain(d,y):
    # Consecutive commitments, a barrier at the end of a batch.
    due=torch.empty(d.numel()+2,dtype=torch.bool)
    due[2:]=(d==y)
    return torch.where(due[2:],d,-d)


def train(kind,seed,sim,start,cap,steps=None):
    torch.manual_seed(200000+seed)
    g=gen(seed)
    net=Reader(kind)
    if kind!='moment':
        opt=torch.optim.Adam(net.parameters(),lr=.008)
    k=0
    while True:
        (ids,vals,z,r),hidden=sim.draw(g,128)
        if kind!='moment':
            logit=net(ids,vals,z)
            d=signed(logit.detach())
        else:
            d=r
        label=drain(d,target(hidden,r))
        if kind=='moment':
            ix=cell(z)
            net.sums.index_add_(0,ix,net.products(ordered(ids,vals))*label[:,None])
            net.n.index_add_(0,ix,torch.ones(128,1))
        else:
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.softplus(-logit*label).mean().backward()
            opt.step()
        k+=1
        if (k>=steps if steps else process_time()-start[0]>=cap):
            return net.eval(),k

def fingerprint(net):
    return digest(*(v.detach().numpy() for v in net.state_dict().values()))

@torch.inference_mode()
def evaluate(net,sim,seed,begin):
    w=net.field()
    reg=regions(w.numpy())
    (ids,vals,z,r),hidden=sim.draw(gen(300000+seed),8192)
    f=net(ids,vals,z)
    d=signed(f)
    y=target(hidden,r)
    hit=int((d==y).sum())
    total=elapsed(begin)
    # Pure diagnostics after the answers and clock are sealed.
    s,j,u=hidden
    true=sim.w[j]
    ab=w[cell(z)].abs()
    top=ab.topk(3).indices
    mass=float(((ab*true.abs()).sum(1)/ab.sum(1).clamp_min(1.e-12)).mean())
    got=w[cell(z)].gather(1,top)
    recover=float((true.gather(1,top)==signed(got)).float().mean())
    cuts=(np.flatnonzero(np.diff(reg))+1)*2/G-1
    dist=np.abs(sim.cuts.numpy()[:,None]-cuts)
    hd=max(dist.min(0).max(),dist.min(1).max()) if len(cuts) else 2.
    assert torch.equal(d,signed(net(ids.flip(1),vals.flip(1),z)))
    out=dict(hits=hit,agreement=int((s==d).sum()),regions=len(cuts)+1,hd=float(hd),
             mass=mass,support=recover,cuts=cuts.tolist(),truth=sim.cuts.tolist(),times=total)
    if net.kind!='raw':
        terms=net.products(ordered(ids,vals))*w[cell(z)]
        for key,idx in [('max',ab.argmax(1)),('least',ab.argmin(1))]:
            out[key]=int((signed(terms.clone().scatter_(1,idx[:,None],0).sum(1))==s).sum())
        for key in ('attention','se'):
            pred=signed((net.products(ordered(ids,vals))*net.field(key)[cell(z)]).sum(1))
            out['flat_'+key]=int((pred==s).sum())
    return out

def trial(seed,kind,cap,steps=None):
    t=clocks()
    sim=World(seed)
    model,k=train(kind,seed,sim,t,cap,steps)
    spent=elapsed(t)
    out=evaluate(model,sim,seed,t)
    return dict(seed=seed,kind=kind,steps=k,fit=spent,weight=fingerprint(model),**out)

def main():
    init()
    if len(sys.argv)>1:
        for v in map(json.loads,(ROOT/'rows.jsonl').read_text().splitlines()):
            r=trial(v['seed'],v['kind'],0,v['steps'])
            assert all(v[k]==x for k,x in r.items() if k not in ('times','fit'))
        print('all fits reproduced')
        return
    for k in KINDS:
        trial(317,k,0,4)
    reserve=dict.fromkeys(KINDS,.06)
    carry=dict.fromkeys(KINDS,0.)
    for i,s in enumerate(SEEDS):
        for k in KINDS[i:]+KINDS[:i]:
            for phase in ('fixed','timed'):
                r=trial(s,k,max(.1,1.5+carry[k]-reserve[k]),256 if phase=='fixed' else None)
                if phase=='timed':
                    carry[k]+=1.5-r['times'][0]
                    reserve[k]=r['times'][0]-r['fit'][0]
                print(json.dumps(dict(phase=phase,**r),allow_nan=False),flush=True)
if __name__=='__main__':
    assert __debug__
    main()
