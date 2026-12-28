"""Paired, single-thread service-time experiment. No alternative labels."""
import sys,json,io,time,gzip,hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from .boards import lines,rollout,rival,judge,audit_states
from .model import Initial,Propose,planes,menu

cpu=time.process_time
wall=time.perf_counter
ARMS=['direct','attention','revise']

def digest(model):
    return hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in model.parameters())).hexdigest()

def fit(net,x,a,z,seed,budget,steps=None):
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001)
    g=torch.Generator().manual_seed(seed+80)
    count=0
    while True:
        i=torch.randint(len(x),(64,),generator=g)
        logits=net(x[i]).gather(1,a[i,None]).flatten()
        loss=F.softplus(-logits*z[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        count+=1
        if count>=steps if steps is not None else cpu()>=budget:
            return count

@torch.inference_mode()
def play(net,old,n,seed,count):
    k=n*n
    rng=np.random.default_rng(seed+1001)
    m=count*6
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
        ix=np.where(~done)[0]
        if not len(ix):break
        ii=ix[side[ix]==j%2]
        if len(ii):
            t=planes(torch.from_numpy(b[ii]).view(-1,n,n))
            if net is None:
                move=old(t).masked_fill(t[:,2].flatten(1)==0,-torch.inf).argmax(1)
            else:
                _,move=menu(old(t),net(t),t[:,2].flatten(1).bool())
            paths[ii,j]=move.numpy()
        for r in range(3):
            jj=ix[(side[ix]!=j%2)&(modes[ix]==r)]
            if len(jj):
                paths[jj,j]=rival(b[jj],n,r,noise[jj])
        assert (paths[ix,j]>=0).all() and not b[ix,paths[ix,j]].any()
        b[ix,paths[ix,j]]=1
        win=(b[ix][:,lines(n)]==1).all(-1).any(-1)
        w=ix[win]
        done[w]=True
        reward[w]=np.where(side[w]==j%2,1,-1)
        b[ix]*=-1
    return reward,paths

@torch.inference_mode()
def proposals(net,old,x,inter=None):
    sels=[]
    for y in x.split(128):
        logits=net(y,inter)
        legal=y[:,2].flatten(1).bool()
        m,s=menu(old(y),logits,legal)
        assert s.equal(logits.masked_fill(~legal,-torch.inf).argmax(1))
        sels.append(torch.cat((m,s[:,None]),1))
    return torch.cat(sels).numpy()

def diagnose(q,sel):
    ix=np.arange(len(sel))
    a,b,c,s=sel.T
    init=q[ix,a]
    old=np.maximum(init,q[ix,b])
    new=q[ix,c]
    actual=q[ix,s]
    return dict(room=int((q.max(1)-old).sum()),gain=int(np.maximum(new-old,0).sum()),
                outsider=int((s==c).sum()),selected_gain=int((actual-init).sum()),
                rescue=int(((actual>old)&(s==c)).sum()),harm=int((actual<init).sum()),
                loss=int((q.max(1)-actual).sum()))

def run(n,seed,arm,target,count,ns,folder=None,replay=None):
    c=cpu();w=wall()
    torch.manual_seed(seed)
    data,actions,rewards,_=rollout(n,1024,seed)
    x=planes(torch.from_numpy(data).view(-1,n,n))
    a=torch.from_numpy(actions)
    z=torch.from_numpy(rewards).float()
    base=Initial()
    fit(base,x,a,z,seed,0,32)
    oldkey=digest(base)
    torch.manual_seed(seed+221)
    net=Propose(arm)
    shared=cpu()-c
    steps=fit(net,x,a,z,seed,c+target,replay)
    ck=digest(net)
    start=cpu()
    reward,paths=play(net,base,n,seed,count)
    mid=cpu()
    test=audit_states(n,ns,seed+7001)
    t=planes(torch.from_numpy(test).view(-1,n,n))
    sel=proposals(net,base,t)
    end=cpu()
    duration=wall()-w
    diag=cpu()
    q=judge(test,n)
    res=diagnose(q,sel)
    controls={}
    if arm=='revise':
        for kind in ('off','once','permute','cached'):
            alt=proposals(net,base,t,kind)
            controls[kind]=dict(**diagnose(q,alt),changed=int((alt[:,2]!=sel[:,2]).sum()))
        with torch.inference_mode():
            _,r=net(t[:128],inspect=True)
            shift=(r[0][2]-r[1][2]).abs().sum(2).mean().item()/2
            mat=r[-1][0]@r[-1][1].transpose(1,2)
            sp=torch.linalg.svdvals(mat.double()).square()
            rank=((sp.sum(1)**2)/(sp.square().sum(1)+1.e-28)).mean().item()
        controls.update(tv=shift,interaction_participation=rank)
    if arm=='direct':
        o,op=play(None,base,n,seed,count)
        controls['base_games']=o.tolist()
        controls['base_moves']=op.tolist()
    return dict(n=n,seed=seed,arm=arm,steps=steps,params=sum(t.numel() for t in net.parameters()),
                old=oldkey,model=ck,skip=net.skip,cpu=end-c,wall=duration,shared=shared,training=start-c,
                arena=mid-start,probe=end-mid,diagnostic_cpu=cpu()-diag,train_size=len(data),
                rewards=reward.tolist(),moves=paths.tolist(),candidates=sel.tolist(),metrics=res,checks=controls)

def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    config=json.loads(Path(sys.argv[1]).read_text())
    out=Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    for a in ARMS: run(5,42001,a,.01,1,32)
    for i,s in enumerate(config['seeds']):
        for n in [5,7][::(1 if i%2==0 else -1)]:
            for j in range(3):
                a=ARMS[(j+i+(n==7))%3]
                r=run(n,s+10000*n,a,config['seconds']-config['reserve'][str(n)][a],config['pairs'],config['states'])
                name=f"{s}_{n}_{a}.json.gz"
                (out/name).write_bytes(gzip.compress(json.dumps(r,separators=(',',':'),allow_nan=False).encode(),mtime=0))
                print(name,r['steps'],round(r['cpu'],4),round(r['wall'],3),round(r['arena'],3),round(r['probe'],3),flush=True)
if __name__=='__main__':
    main()
