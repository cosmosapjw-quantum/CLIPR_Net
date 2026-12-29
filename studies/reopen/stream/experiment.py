"""CPU budget including PyTorch fitting and all causal decisions."""
import sys, json, tempfile, subprocess, ctypes as ct
from pathlib import Path
import numpy as np
import torch
from clipr_discovery.reopen import Response, patterns, direct, table, indices
from clipr_discovery.unpaired import ordered, cell, G
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'probe/trial'))
import run as old
from run import World,gen,drain,signed,init,clock,LEFT,RIGHT,KEY,fingerprint,sha

N,T,ON=24,1280,320
SEEDS=range(38171,38179)
SCENARIOS=dict(steady=64,w16=16,w32=32,w64=64,w128=128,dominant=64,redraw=64,
               longweak=640,longall=640)
# reader, calibration, online policy, threshold in nats
ARMS={'static':('moment','freq',0,0),'roll32':('moment','freq',1,0),
      'slow':('moment','slow',-1,9),'direct':('moment','freq',4,8),
      'anchor':('moment','net',2,8),'local':('moment','net',3,8),
      'neural':('moment','net',4,8),'fast':('moment','net',4,5),
      'direct5':('moment','freq',4,5),'attention':('both','net',4,8)}
old.N=N; old.T=T

def task(sim,seed):
    rng=np.random.default_rng(940000+seed)
    x=2*rng.integers(2,size=(N,T,8),dtype=np.int8)-1
    z=rng.uniform(-1,1,size=(N,T))
    idx=np.searchsorted(sim.cuts.numpy(),z)
    r=2*rng.integers(2,size=(N,T),dtype=np.int16)-1
    obs=np.empty((N,T,10),np.int8)
    obs[:,:,0]=((z+1)*G/2).astype(int)
    obs[:,:,1]=r
    obs[:,:,2:]=rng.permuted(x*np.arange(1,9),axis=2)
    u=rng.integers(200,size=(N,T),dtype=np.int16)
    edges=sim.edges.numpy()
    graph=((edges+1)*sim.direction.numpy()).astype(int)
    fresh=sorted(set(range(8))-set(LEFT[edges[1]])-set(RIGHT[edges[1]]))
    alt=np.tile(graph[1],(N,1))
    weak=rng.integers(1,3,N)
    new=KEY[tuple(fresh)]*rng.choice([-1,1],size=N)
    redraw=[]
    for p in range(N):
        while True:
            e=[KEY[tuple(sorted(pair))] for pair in rng.permutation(8)[:6].reshape(3,2)]
            if set(e).isdisjoint(abs(graph[1])): break
        redraw.append(np.array(e)*rng.choice([-1,1],size=3))
    laws=[]
    tt=np.arange(T)
    for name,duration in SCENARIOS.items():
        alt[:]=graph[1]
        if name in ['redraw','longall']: alt[:]=redraw
        elif name!='steady': alt[np.arange(N),0 if name=='dominant' else weak]=new
        end=ON+duration
        affected=(idx==1)&(tt>=ON)&(tt<end)
        truth=np.where(affected[:,:,None],alt[:,None,:],graph[idx])
        e=np.abs(truth)-1
        h=np.sign(truth)*np.take_along_axis(x,LEFT[e],2)*np.take_along_axis(x,RIGHT[e],2)
        mu=72*np.sign(h.sum(2))+18*h[:,:,0]+6*r
        y=np.where(u<100+mu,1,-1).astype(np.int8)
        laws.append((y,alt.copy(),affected,end))
    return (obs,np.ascontiguousarray(obs[:,:,[0,*range(2,10)]]),laws,idx,graph)

def train(sim,seed,arm,cap,steps=None):
    a,b,m,q=ARMS[arm]
    start=clock()
    cfg,model,k=old.fit(sim,seed,a,start,cap if b=="slow" else cap*.63,steps[0] if steps else None)
    g,ix,lr,best=cfg
    weights=fingerprint(model)
    if b=='slow':return cfg,[k,0],weights
    graph=torch.tensor(g[ix],dtype=torch.long)
    rng=gen(880000+seed)
    torch.manual_seed(770000+seed)
    if b=='net':
        net=Response()
        opt=torch.optim.Adam(net.parameters(),lr=.022)
    counts=torch.zeros(32)
    for j in range(1,100000):
        (names,v,z,r),_=sim.draw(rng,128)
        x=ordered(names,v)
        idx=torch.bucketize(z,sim.cuts)
        h=x.gather(1,sim.left[idx])*x.gather(1,sim.right[idx])*sim.direction[idx]
        y=signed(.72*signed(h.sum(1))+.18*h[:,0]+.06*r-2*torch.rand(128,generator=rng)+1)
        e=graph[cell(z)]
        f=model.products(x).gather(1,e.abs()-1)*e.sign()
        h=torch.cat([f,r[:,None]],1)
        if b=='net':
            logit=net(h)
            d=signed(logit.detach())
        else:
            d=signed(f.sum(1))
        label=drain(d,y)
        if b=='net':
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.softplus(-logit*label).mean().backward()
            opt.step()
        else:
            counts+=torch.bincount(indices(h)+16*(label>0),minlength=32)
        if (j>=steps[1] if steps else clock()[0]-start[0]>=cap):break
    if b=='net':
        p=net.eval()(patterns()).detach().sigmoid()
        weights+=fingerprint(net)
    else:
        p=direct(counts.view(2,16))
        weights+=sha(counts)
    return (g,ix,table(p)),[k,j],weights

def build(temp):
    lib=Path(temp)/'open.so'
    src=HERE.parents[2]/'extensions/discovery/src/clipr_discovery/reopen.cpp'
    subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror',
                    '-fPIC','-shared',str(src),'-o',str(lib)],check=True)
    fun=ct.CDLL(str(lib)).challenge
    fun.restype=None
    v,i=ct.c_void_p,ct.c_int
    fun.argtypes=[v,i,v,v,v,i,i,i,i,v,v]
    return fun,old.compile_lib(Path(temp)/'prev.so')

def run(funs,cfg,arm,data,out):
    obs,small,laws,_,_=data
    if arm=='slow':
        old.execute(funs[1],cfg,'full',small,laws,out)
        return
    g,ix,lik=cfg
    _,_,m,q=ARMS[arm]
    for (y,*_),w in zip(laws,out):
        funs[0](g.ctypes.data,len(g),ix.ctypes.data,obs.ctypes.data,y.ctypes.data,
                N,T,m,q*1000000,lik.ctypes.data,w.ctypes.data)

def score(data,out,arm,cfg):
    obs,_,laws,idx,graph=data
    base=cfg[0][cfg[1][obs[:,:,0]]]
    state=np.sort(base,axis=-1)
    orig=graph[1]
    middle=idx==1
    tt=np.arange(T)
    metrics={}
    for tag,w,(y,alt,area,end) in zip(SCENARIOS,out,laws):
        correct=((w&1).astype(int)*2-1)==y
        slow=arm=='slow'
        j=3 if slow else 1
        g=np.stack([((w>>s)&63).astype(int)-28 for s in [j,j+6,j+12]],2)
        off=(((w>>1)&3)>0) if slow else np.zeros_like(area)
        order=np.sort(g,axis=2)
        changed=np.any(order!=state,2)|off
        exact=np.all(order==np.sort(alt,axis=1)[:,None],2)&~off
        role=exact&(g[:,:,0]==alt[:,None,0])
        origok=np.all(order==np.sort(orig),2)&~off
        active=area&changed
        after=middle&(tt>=end)&(tt<end+128)
        hit=area&exact
        anyhit=hit.any(1)
        def delay(mask):
            return int(np.where(mask,tt-ON,end-ON).min(1).sum())
        back=after&origok&anyhit[:,None]
        metrics[tag]=dict(hits=int(correct.sum()),area=int(area.sum()),
            local=int(correct[area].sum()),matched=int(hit.sum()),
            switched=int(active.sum()),retired=int(active.any(1).sum()),
            retired_delay=delay(active),found=int(anyhit.sum()),delay=delay(hit),
            role=int(role[area].sum()),identified=int((area&role).any(1).sum()),
            back=int(back.any(1).sum()),backdelay=int(np.where(back,tt-end,128).min(1)[anyhit].sum()),
            post=int(after.sum()),tail=int(correct[after].sum()),
            false_ticks=int(changed.sum()),false_paths=int(changed.any(1).sum()),
            global_hits=0 if slow else int((hit&(((w>>19)&7)==4)).sum()))
    return metrics

def main(funs,phase,dest,source=None):
    init()
    check={} if not source else {(a['seed'],a['arm']):a for a in map(json.loads,open(source))}
    out=np.empty((len(SCENARIOS),N,T),np.uint32)
    pilot=World(730)
    sample=task(pilot,730)
    cost={}
    for arm in ARMS:
        cfg,*_=train(pilot,730,arm,0,[12,8])
        st=clock()
        run(funs,cfg,arm,sample,out)
        cost[arm]=(clock()-st)[0]
    print('pilot',cost,flush=True)
    spent=dict.fromkeys(ARMS,0.)
    with open(dest,'x') as log:
        for w,seed in enumerate(SEEDS):
            sim=World(seed)
            data=task(sim,seed)
            for arm in np.random.default_rng(seed+9000).permutation(list(ARMS)).tolist():
                ref=check.get((seed,arm))
                if source:assert ref
                steps=ref['steps'] if ref else [384,256] if phase=='fixed' else None
                cap=.90*(w+1)-spent[arm]-cost[arm]
                st=clock()
                cfg,n,model=train(sim,seed,arm,cap,steps)
                train_time=clock()-st
                times=[]
                for _ in range(3 if phase=='fixed' and not ref else 1):
                    st=clock()
                    run(funs,cfg,arm,data,out)
                    times.append((clock()-st).tolist())
                total=train_time+times[0]
                spent[arm]+=total[0]
                cost[arm]=times[0][0]
                record=dict(seed=seed,arm=arm,phase=phase,steps=n,model=model,
                            cfg=sha(*cfg),initial=cfg[0].tolist(),trace=sha(out),
                            metrics=score(data,out,arm,cfg))
                if ref:assert all(ref[a]==v for a,v in record.items()),(seed,arm)
                record.update(train=train_time.tolist(),online=times,total=total.tolist())
                print(json.dumps(record,separators=(',',':')),file=log,flush=True)
            print(phase,w+1,min(spent.values()),max(spent.values()),flush=True)
    if source: print('REPRODUCED',len(check),flush=True)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        funs=build(tmp)
        for arg in sys.argv[1:]:
            if arg.startswith('replay-'):
                phase=arg.split('-')[1]
                main(funs,phase,Path(tmp)/(phase+'.log'),phase+'.jsonl')
            else:
                assert arg in ['timed','fixed']
                main(funs,arg,arg+'.jsonl')
