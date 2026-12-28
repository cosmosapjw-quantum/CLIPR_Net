"""List-to-play experiment. Same two-ply verifier, learned scores break ties.
Learning has no access to the verifier or its outputs.
"""
from pathlib import Path
import time,json,gzip,sys
import torch
from torch import nn
import numpy as np
from .model import planes,Initial,menu
from .boards import rollout,judge,rival,audit_states,lines
from .train import digest,fit,diagnose

ARMS=['local','product','unrestricted']
cpu=time.process_time
wall=time.perf_counter

class Offset(nn.Module):
    def __init__(self,n,role):
        super().__init__()
        self.n=n
        self.role=role
        m=(2*n-1)**2
        ids=np.arange(n*n)
        y,x=divmod(ids,n)
        dy=y[None,:]-y[:,None]+n-1
        dx=x[None,:]-x[:,None]+n-1
        self.register_buffer("index",torch.tensor(dy*(2*n-1)+dx))
        self.bank=nn.Linear(m,72)
        self.layer=nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,1))

    def features(self,b,a):
        # Scatter a colour-signed relative scene, centred on a legal candidate.
        z=torch.zeros((len(b),self.bank.in_features))
        return z.scatter_(1,self.index[a],b.float())

    def forward(self,b,a=None,break_binding=False):
        if a is None:
            ids=torch.arange(b.shape[1]).repeat(len(b))
            z=self.features(b.repeat_interleave(b.shape[1],dim=0),ids)
        else:
            z=self.features(b,a)
        t=self.bank(z)
        if self.role:
            q,k,u=t.chunk(3,-1)
            if break_binding:
                k=k.roll(1,-1)
            t=torch.cat((q,k,q*k*u),-1)
        v=self.layer(torch.nn.functional.silu(t)).flatten()
        return v.reshape(b.shape) if a is None else v

def learn(model,b,a,z,seed,stop,fixed=None):
    g=torch.Generator().manual_seed(seed+92)
    # All 8 group transforms, chosen uniformly without using a line index.
    x=torch.arange(model.n**2).view(model.n,model.n)
    perms=torch.stack([t.rot90(j).flatten() for t in (x,x.flip(1)) for j in range(4)])
    inv=perms.argsort(1)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    num=0
    while True:
        ix=torch.randint(len(a),(192,),generator=g)
        j=int(torch.randint(8,(1,),generator=g).item())
        logits=model(b[ix][:,perms[j]],inv[j,a[ix]])
        loss=torch.nn.functional.softplus(-logits*z[ix]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        num+=1
        if (num>=fixed if fixed is not None else cpu()>=stop):
            return num

@torch.inference_mode()
def choose(b,n,base,model,broken=False):
    xb=torch.from_numpy(b)
    scores=model(xb,break_binding=broken)
    legal=xb==0
    # Deliberately charge the same all-move verification to both list arms.
    # No inference-time sparsity is claimed.
    q=torch.from_numpy(judge(b,n))
    if base is None:
        candidates=None
        allowed=legal
    else:
        candidates,_=menu(base(planes(xb.view(-1,n,n))),scores,legal)
        allowed=torch.zeros_like(legal)
        ii,jj=torch.where(candidates>=0)
        allowed[ii,candidates[ii,jj]]=True
    level=q.masked_fill(~allowed,-3).amax(1,keepdim=True)
    select=scores.masked_fill(~allowed|(q!=level),-torch.inf).argmax(1)
    return select.numpy(),None if candidates is None else candidates.numpy()

def arena(base,model,n,seed,count):
    rng=np.random.default_rng(seed+1001)
    m=count*6
    k=n*n
    ids=np.arange(m)
    side=ids%2
    modes=ids//(count*2)
    b=np.zeros((m,k),np.int8)
    paths=np.full((m,k),-1,np.int16)
    starts=rng.random((count,k)).argsort(1)[:,:2]
    paths[:,:2]=starts[(ids//2)%count]
    b[ids,paths[:,0]]=1
    b[ids,paths[:,1]]=-1
    done=np.zeros(m,bool)
    reward=np.zeros(m,np.int8)
    for j in range(2,k):
        noise=rng.random((m,k))
        ix=ids[~done]
        if not len(ix):break
        ii=ix[side[ix]==j%2]
        if len(ii):
            paths[ii,j]=choose(b[ii],n,base,model)[0]
        for r in range(3):
            jj=ix[(side[ix]!=j%2)&(modes[ix]==r)]
            if len(jj):paths[jj,j]=rival(b[jj],n,r,noise[jj])
        assert (paths[ix,j]>=0).all() and not b[ix,paths[ix,j]].any()
        b[ix,paths[ix,j]]=1
        win=(b[ix][:,lines(n)]==1).all(-1).any(-1)
        done[ix[win]]=True
        reward[ix[win]]=np.where(side[ix[win]]==j%2,1,-1)
        b[ix]*=-1
    return reward.tolist(),paths.tolist()
def run(n,seed,arm,target,ps,ns,fixed=None):
    c=cpu();w=wall()
    torch.manual_seed(seed)
    b,a,z,_=rollout(n,1536,seed)
    x=torch.from_numpy(b);a=torch.from_numpy(a);z=torch.from_numpy(z).float()
    base=None
    if arm!="unrestricted":
        base=Initial()
        fit(base,planes(x.view(-1,n,n)),a,z,seed,0,32)
    torch.manual_seed(seed+100)
    net=Offset(n,arm=="product")
    steps=learn(net,x,a,z,seed,c+target,fixed)
    digest1=digest(net)
    start=cpu()
    rewards,paths=arena(base,net,n,seed,ps)
    t=audit_states(n,ns,seed+7001)
    selected,proposal=choose(t,n,base,net)
    cost=cpu()-c
    elapsed=wall()-w
    q=judge(t,n)
    ix=np.arange(ns)
    loss=q.max(1)-q[ix,selected]
    audit={}
    if proposal is not None:
        assert np.array_equal(loss,q.max(1)-q[ix[:,None],proposal].max(1))
        audit=diagnose(q,np.column_stack((proposal,selected)))
        if arm=="product":
            other,alt=choose(t,n,base,net,True)
            audit["permuted_gain"]=diagnose(q,np.column_stack((alt,other)))["gain"]
            audit["changed"]=int((proposal[:,2]!=alt[:,2]).sum())
    else:
        assert not loss.any()
    return dict(seed=seed,n=n,arm=arm,model=digest1,old=digest(base) if base else None,
                cpu=cost,wall=elapsed,fit=start-c,steps=steps,examples=len(b),
                diag=cpu()-c-cost,score=float((1+np.mean(rewards))/2),params=sum(p.numel() for p in net.parameters()),
                loss=int(loss.sum()),choices=selected.tolist(),proposal=None if proposal is None else proposal.tolist(),
                audit=audit,rewards=rewards,moves=paths)

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out=Path(sys.argv[2]);out.mkdir(exist_ok=False)
    lock=json.loads(Path(sys.argv[1]).read_text())
    for a in ARMS: run(5,1000,a,0,2,20,3)
    for i,s in enumerate(lock["seeds"]):
        for n in (5,7)[::(-1 if i%2 else 1)]:
            for j in range(3):
                arm=ARMS[(i+j+(n==7))%3]
                r=run(n,s+10000*n,arm,lock["seconds"]-lock['reserve'][str(n)][arm],lock['pairs'],lock["states"])
                path=out/f"{s}_{n}_{arm}.json.gz"
                path.write_bytes(gzip.compress(json.dumps(r,allow_nan=False,separators=(',',':')).encode(),mtime=0))
                print(path.name,r["steps"],r["cpu"],r["wall"],r["cpu"]-r["fit"],flush=True)
if __name__=="__main__":
    main()
