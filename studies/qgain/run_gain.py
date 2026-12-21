"""Quartz P on GPU and F on CPU. Single selected result released two batches later."""
import sys,os,csv,time,json,random,math
from pathlib import Path
from collections import deque
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
root=Path(__file__).resolve().parent
from board import Env,B,T,D
from nets import Pattern,Feedback
import numpy as np, torch
from torch.nn.functional import binary_cross_entropy_with_logits as bce
torch.set_num_threads(1)
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.benchmark=False
clk=time.perf_counter
I=np.arange(B)
env=Env()
def fit(cls,rel,seed,inputs,a,y):
    torch.manual_seed(seed)
    model=cls(rel)
    optim=torch.optim.Adam(model.parameters(),lr=.004)
    rows=torch.from_numpy(inputs.reshape(B*T,*inputs.shape[2:]))
    action=torch.from_numpy(a.reshape(-1,1))
    label=torch.from_numpy(y.reshape(-1))
    losses=[]
    for epoch in range(3):
        l=[]
        for j in torch.randperm(B*T).split(256):
            pred=model(rows[j]).gather(1,action[j]).squeeze(1)
            loss=bce(pred,label[j])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            l.append(loss.detach().item())
        losses.append(float(np.mean(l)))
    assert np.isfinite(losses).all()
    return model.eval(),losses

class State:
    def __init__(self):
        self.h=np.zeros((B,9,4),np.float32)
        self.score=np.zeros(B,np.float32)
        self.pending=deque()
    def update(self,t):
        if self.pending and self.pending[0][0]==t:
            _,rec,a,y,z=self.pending.popleft()
            p=rec[I,a,0];q=z[I,a]
            e=y-1/(1+np.exp(-p))
            one=np.eye(9,dtype=np.float32)[a]
            msg=np.stack((one*e[:,None],rec[:,:,1]*e[:,None],rec[:,:,2]*e[:,None],one),axis=-1)
            self.h*=.96;self.h+=msg
            self.score*=.96
            self.score+=((q-p)*y+np.logaddexp(0,p)-np.logaddexp(0,q))
    def view(self,env,r,base,blind):
        return np.concatenate([base[:,:,None],env.x[r,:2].reshape(B,2,9).transpose(0,2,1),
                        env.mask[r,:,None],self.h*float(not blind)],axis=-1)
    def add(self,t,rec,a,y,z):
        self.pending.append((t+D,rec,a,y,z))
    def flush(self):
        for i in range(T,T+D):self.update(i)
        assert not self.pending

@torch.inference_mode()
def rollout(env,deck,base,net=None,variant='full'):
    m=State()
    acts=[];ys=[];gates=[];inputs=[];revisions=[];moves=0
    for t in range(T):
        m.update(t)
        r=deck['r'][t]
        rec=m.view(env,r,base[t],variant=='blind')
        inputs.append(rec)
        if net is None:
            a=deck['u'][t]
            z=base[t]
        else:
            z=net(torch.from_numpy(rec)).numpy()
            gate=(m.score>0)&(variant!='base')
            gates.append(gate)
            greedy=np.where(env.mask[r],base[t],-np.inf).argmax(1)
            promoted=np.where(env.mask[r],z,-np.inf).argmax(1)
            a=np.where(deck['probe'][t],deck['u'][t],np.where(gate,promoted,greedy))
            revisions.append(gate & (promoted!=greedy) & ~deck['probe'][t])
        y,n=env.play(r,a,deck['tape'][t],deck['mode'][t])
        moves+=n
        acts.append(a);ys.append(y)
        m.add(t,rec,a,y,z)
    m.flush()
    a=np.array(acts);y=np.array(ys);inputs=np.array(inputs)
    if net is None:return inputs,a,y,moves
    g=np.array(gates)
    return dict(win=y.mean(),paid=y.mean()-.05*deck['probe'].mean(),early=y[deck['early']].mean(),
        late=y[~deck['early']].mean(),probes=y[deck['probe']].mean(),gate=g.mean(),
        withdraw=(~g[1:]&g[:-1]).sum()/B,revise=np.mean(revisions),moves=moves),inputs,a,y,g

def train(seed):
    torch.cuda.synchronize();t0=clk()
    tr=env.deck(seed,0)
    y,_=env.play(tr['r'].ravel(),tr['u'].ravel(),tr['tape'].reshape(-1,8),tr['mode'].ravel())
    x=torch.from_numpy(env.x[tr['r']].reshape(-1,17,3,3))
    a=torch.from_numpy(tr['u'].reshape(-1,1));yy=torch.from_numpy(y)
    torch.manual_seed(seed)
    net=Pattern(1).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    pl=[]
    for ep in range(3):
        L=[]
        for j in torch.randperm(B*T).split(256):
            z=net(x[j].cuda()).gather(1,a[j].cuda()).flatten()
            err=bce(z,yy[j].cuda())
            opt.zero_grad(set_to_none=True);err.backward();opt.step()
            L.append(err.item())
        pl.append(float(np.mean(L)))
    net.eval();torch.cuda.synchronize();pt=clk()-t0
    t1=clk();hist=env.deck(seed,1)
    with torch.no_grad():
        h=torch.from_numpy(env.x[hist['r']].reshape(-1,17,3,3))
        base=torch.cat([net(z.cuda()).cpu() for z in h.split(512)]).numpy().reshape(T,B,9)
    x,a,f,_=rollout(env,hist,base)
    ff,fl=fit(Feedback,1,1000+seed,x,a,f)
    return net,ff,dict(P=pt,F=clk()-t1,lossP=pl,lossF=fl)
class Memory:
    def __init__(self):
        self.H=np.zeros((B,9,4),np.float32)
        self.L=np.zeros(B,np.float32)
        self.pending=deque()
    def get(self,t):
        if self.pending and self.pending[0][0]==t:
            _,r,p,q,a,y=self.pending.popleft()
            v=p[I,a];err=y-1/(1+np.exp(-v))
            one=np.eye(9,dtype=np.float32)[a]
            planes=env.x[r,:2].reshape(B,2,9)
            self.H*=.96
            self.H+=np.stack((one*err[:,None],planes[:,0]*err[:,None],planes[:,1]*err[:,None],one),axis=-1)
            self.L*=.96
            if q is not None:
                w=q[I,a]
                self.L+=(w-v)*y+np.logaddexp(0,v)-np.logaddexp(0,w)
    def view(self,r,p):
        return np.concatenate((p[...,None],env.x[r,:2].reshape(B,2,9).transpose(0,2,1),
                                env.mask[r,:,None],self.H),axis=2)

THRESHOLD={'Gain':0.,'Toll':.005}
MODES=['P','Log','Gain','Toll']

@torch.inference_mode()
def timed(net,ff,mode,seed):
    start=clk()
    d=env.deck(seed,2)
    m=Memory()
    events=deque()
    gain=mode in THRESHOLD
    num=den=0.
    wins=probes=calls=starts=changed=adoptions=0
    active=False
    pulse_log=[]
    flags=[]
    for t in range(T+D):
        if gain and events and events[0][0]==t:
            _,tr,x,a0,a1,y,p,u,n=events.popleft()
            # Uniformly selected legal moves. Probe membership is fixed before logging.
            idx=I[x]
            a,b,j=a0[idx],a1[idx],u[idx]
            h=1/(1+np.exp(-p[idx].astype(float)))
            ii=np.arange(len(idx))
            coef=((j==b).astype(int)-(j==a))*n[idx]
            terms=h[ii,b]-h[ii,a]+coef*(y[idx]-h[ii,j])
            num=.96**8*num+terms.sum()
            den=.96**8*den+len(idx)
            pulse_log.append([tr,len(idx),int((a!=b).sum()),int((coef!=0).sum()),float(terms.sum())])
        m.get(t)
        if t>=T:
            continue
        r=d['r'][t]
        p=net(torch.from_numpy(env.x[r]).cuda()).cpu().numpy()
        pulse=t%8==0
        enable=bool(num>THRESHOLD[mode]*den) if gain else mode=='Log' and (pulse or m.L.mean()>0)
        use=bool((pulse and gain) or enable)
        starts+=int(use and not active)
        active=use
        flags.append(int(enable))
        base=np.where(env.mask[r],p,-np.inf).argmax(1)
        z=None
        proposal=base
        if use:
            calls+=1
            z=ff(torch.from_numpy(m.view(r,p))).numpy()
            proposal=np.where(m.L>0,np.where(env.mask[r],z,-np.inf).argmax(1),base)
        probe=d['probe'][t]
        u=d['u'][t]
        a=np.where(probe,u,proposal if enable else base)
        y,_=env.play(r,a,d['tape'][t],d['mode'][t])
        if mode!='P':
            m.pending.append((t+D,r,p,z,a,y))
        if gain and pulse:
            events.append((t+D,t,probe,base,proposal,y,p,u,env.n[r]))
        changed+=int(((a!=base)&~probe).sum())
        adoptions+=int(enable)
        wins+=int(y.sum())
        probes+=int(probe.sum())
    assert not events and not m.pending and probes==4096
    return dict(dt=clk()-start,wins=wins,calls=calls,starts=starts,probes=probes,
                changes=changed,enabled=adoptions,flags=flags,log=pulse_log)


if __name__=='__main__':
    assert torch.cuda.is_available()
    _,_,boot=train(519)
    runs=[]
    for seed in (521,522,523):
        model,ff,fit_cost=train(seed)
        jobs=[(i,m) for i in range(4) for m in MODES]
        random.Random(200+seed).shuffle(jobs)
        for i,mode in jobs:
            test=50000+10*seed+i
            x=timed(model,ff,mode,test)
            bill=fit_cost['P']+(fit_cost['F'] if mode!='P' else 0)
            runs.append(dict(seed=seed,test=test,mode=mode,training=fit_cost,
                             total=bill+x['dt'],**x))
        print('Fit complete',seed,fit_cost,flush=True)
    (root/'gpu.json').write_text(json.dumps(dict(torch=torch.__version__,cuda=torch.version.cuda,
                                          warm=boot,runs=runs),separators=(',',':'))+'\n')
