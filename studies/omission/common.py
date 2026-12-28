"""9x9: match the final chooser on list arms. Rotate only the product."""
from .second import ARMS, Offset, learn, planes, menu, Initial, fit, digest, diagnose, audit_states, rollout, judge, rival, lines, cpu, wall
import numpy as np
import torch, json, gzip, sys
from pathlib import Path

@torch.inference_mode()
def choose(b,n,base,model,broken=False):
    xb=torch.from_numpy(b)
    if broken:
        assert model.role
        ids=torch.arange(n*n).repeat(len(xb))
        z=model.features(xb.repeat_interleave(n*n,dim=0),ids)
        q,k,u=model.bank(z).chunk(3,-1)
        h=torch.cat((q,k,q*k.roll(1,-1)*u),-1)
        scores=model.layer(torch.nn.functional.silu(h)).reshape(xb.shape)
    else:
        scores=model(xb)
    legal=xb==0
    # Deliberately charge the same all-move verification to both list arms.
    # No inference-time sparsity is claimed.
    q=torch.from_numpy(judge(b,n))
    if base is None:
        candidates=None
        allowed=legal
    else:
        tie=base(planes(xb.view(-1,n,n)))
        candidates,_=menu(tie,scores,legal)
        scores=tie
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
            audit["alt"]=alt.tolist()
            audit["other"]=other.tolist()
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
    if sys.argv[1]=='pilot':
        for a in ARMS:
            r=run(9,6107,a,0,20,384,8)
            print(a,r['cpu']-r['fit'],flush=True)
        return
    repeat=len(sys.argv)>3 and sys.argv[3]=='repeat'
    out=Path(sys.argv[2])
    if not repeat:out.mkdir(exist_ok=False)
    lock=json.loads(Path(sys.argv[1]).read_text())
    for a in ARMS: run(9,6108,a,0,2,20,3)
    for i,s in enumerate(lock["seeds"]):
        for n in [9]:
            for j in range(3):
                arm=ARMS[(i+j+(n==7))%3]
                path=out/f"{s}_{n}_{arm}.json.gz"
                ref=json.loads(gzip.decompress(path.read_bytes())) if repeat else {}
                r=run(n,s+10000*n,arm,lock["seconds"]-lock['reserve'][str(n)][arm],lock['pairs'],lock["states"],ref.get('steps'))
                if repeat:
                    if any(r[k]!=ref[k] for k in ref if k not in ('fit','cpu','wall','diag')):
                        raise ValueError(path.name)
                    print(path.name,flush=True)
                    continue
                path.write_bytes(gzip.compress(json.dumps(r,allow_nan=False,separators=(',',':')).encode(),mtime=0))
                print(path.name,r["steps"],r["cpu"],r["wall"],r["cpu"]-r["fit"],flush=True)
if __name__=="__main__":
    main()
