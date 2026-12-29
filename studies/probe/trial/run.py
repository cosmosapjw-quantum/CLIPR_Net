"""PyTorch learning followed by finite-state CPU execution."""
import ctypes as ct
import hashlib,json,sys,subprocess,tempfile
from pathlib import Path
from time import process_time,perf_counter
import numpy as np
import torch
from clipr_discovery import diagnostic
from clipr_discovery.unpaired import G,ordered,cell,Reader,regions

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'blind/readers'))
from fit import World,gen,init,drain,signed,fingerprint

MODES='frozen rolling error top random select full dense info cycle'.split()
TAGS='steady weak major short flip'.split()
T,N=4096,24
SEEDS=range(27861,27869)
LEFT,RIGHT=np.triu_indices(8,1)
KEY={(a,b):i+1 for i,(a,b) in enumerate(zip(LEFT,RIGHT))}
def clock():
    return np.array([process_time(),perf_counter()])
def sha(*x):
    return hashlib.sha256(b''.join(np.asarray(a).tobytes() for a in x)).hexdigest()

def fit(sim,seed,kind,start,cap,count):
    torch.manual_seed(seed+500000)
    g=gen(seed+300)
    model=Reader(kind)
    if kind!='moment':
        opt=torch.optim.Adam(model.parameters(),lr=.008)
    for k in range(1,100001):
        (names,v,z,r),_=sim.draw(g,128)
        x=ordered(names,v)
        idx=torch.bucketize(z,sim.cuts)
        votes=x.gather(1,sim.left[idx])*x.gather(1,sim.right[idx])*sim.direction[idx]
        mu=.72*signed(votes.sum(1))+.18*votes[:,0]+.06*r
        if kind!='moment':
            f=model(names,v,z)
            d=signed(f.detach())
        else:
            d=r
        label=drain(d,signed(mu-2*torch.rand(128,generator=g)+1))
        if kind=='moment':
            model.sums.index_add_(0,cell(z),model.products(x)*label[:,None])
            model.n.index_add_(0,cell(z),torch.ones(128,1))
        else:
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.softplus(-label*f).mean().backward()
            opt.step()
        if (k>=count if count else process_time()-start[0]>=cap):
            break
    w=model.eval().field().detach().numpy()
    ix=regions(w).astype(np.int32)
    graphs=diagnostic.compile_votes(w,ix)
    return (graphs,ix,*diagnostic.channels()),model,k

def task(sim,seed):
    rng=np.random.default_rng(606000+seed)
    x=rng.integers(2,size=(N,T,8),dtype=np.int8)*2-1
    z=rng.uniform(-1,1,size=(N,T))
    idx=np.searchsorted(sim.cuts.numpy(),z)
    r=rng.integers(2,size=(N,T),dtype=np.int16)*2-1
    obs=np.empty((N,T,9),np.int8)
    obs[:,:,0]=((z+1)*G/2).astype(int)
    obs[:,:,1:]=rng.permuted(x*np.arange(1,9),axis=2)
    u=rng.integers(200,size=(N,T),dtype=np.int16)
    edges=sim.edges.numpy()
    graph=((edges+1)*sim.direction.numpy()).astype(int)
    fresh=sorted(set(range(8))-set(LEFT[edges[1]])-set(RIGHT[edges[1]]))
    new=KEY[tuple(fresh)]*rng.choice([-1,1])
    weak=rng.integers(1,3,size=N)
    laws=[]
    paths=np.arange(N)
    mid=idx==1
    for name in TAGS:
        alt=np.broadcast_to(graph[1],(N,3)).copy()
        if name=='flip':
            alt[paths,weak]*=-1
        elif name!='steady':
            alt[paths,0 if name=='major' else weak]=new
        end=704 if name=='short' else 3200
        affected=mid & (np.arange(T)>=640) & (np.arange(T)<end)
        truth=np.where(affected[:,:,None],alt[:,None,:],graph[idx])
        e=np.abs(truth)-1
        h=np.sign(truth)*np.take_along_axis(x,LEFT[e],2)*np.take_along_axis(x,RIGHT[e],2)
        mu=72*np.sign(h.sum(2))+18*h[:,:,0]+6*r
        y=np.where(u<100+mu,1,-1).astype(np.int8)
        laws.append((y,alt,affected,end))
    assert obs.flags.c_contiguous and all(law[0].flags.c_contiguous for law in laws)
    return obs,laws

def compile_lib(dst):
    subprocess.run(['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror',
                    '-fPIC','-shared',str(HERE/'kernel.cpp'),'-o',str(dst)],check=True)
    fun=ct.CDLL(str(dst)).scan
    ptr=ct.c_void_p
    fun.restype=None
    fun.argtypes=[ptr,ct.c_int,ptr,ptr,ptr,ct.c_int,ct.c_int,ct.c_int,ptr,ptr,ptr]
    return fun

def execute(fun,config,mode,obs,laws,out):
    a,i,l,b=config
    for (y,*_),target in zip(laws,out):
        fun(a.ctypes.data,len(a),i.ctypes.data,obs.ctypes.data,y.ctypes.data,
            N,T,MODES.index(mode),l.ctypes.data,b.ctypes.data,target.ctypes.data)

def diagnose(out,laws):
    metrics={}
    for tag,w,(y,alt,affected,end) in zip(TAGS,out,laws):
        h=(w&1).astype(int)*2-1
        mode=(w>>1)&3
        g=np.stack([((w>>s)&63).astype(int)-28 for s in (3,9,15)],2)
        correct=(h==y)
        ok=np.all(np.sort(g,axis=2)==np.sort(alt,axis=1)[:,None],axis=2)&(mode==0)
        def delay(mask):
            return int(np.where(mask&affected,np.arange(T)-640,end-640).min(1).sum())
        metrics[tag]=dict(hits=int(correct.sum()),area=int(affected.sum()),
            local=int(correct[affected].sum()),matched=int(ok[affected].sum()),
            approved=int(np.any(ok&affected,1).sum()),recovery=delay(ok),
            suspended=int((mode!=0).sum()),retired=int(np.any((mode!=0)&affected,1).sum()),
            fitting=int((mode==1).sum()),validation=int((mode==2).sum()),
            retire_delay=delay(mode!=0),tail=int(correct[:,end:].sum()))
    return metrics

def main(fn,dest,replay=None,phase='timed'):
    init()
    cfg,_,_=fit(World(1000),1000,'both',clock(),0,5)
    obs,laws=task(World(1000),1000)
    out=np.empty((5,N,T),np.uint32)
    for m in MODES:
        execute(fn,cfg,m,obs,laws,out)
    fixed=phase=='fixed'
    combos=[(k,m) for k in ['moment','both'] for m in MODES]
    spent=dict.fromkeys(combos,0.)
    readback={} if not replay else {(r['seed'],r['kind'],r['mode']):r for r in map(json.loads,open(replay))}
    with open(dest,'x') as log:
        for w,seed in enumerate(SEEDS):
            sim=World(seed)
            obs,laws=task(sim,seed)
            order=np.random.default_rng(seed+910000).permutation(len(combos))
            cache={}
            for idx in order:
                kind,mode=key=combos[idx]
                ref=readback.get((seed,kind,mode))
                if replay: assert ref
                if not fixed or kind not in cache:
                    cap=.80*(w+1)-spent[key]-(.08 if mode=='rolling' else .028)
                    st=clock()
                    cfg,model,k=fit(sim,seed,kind,st,cap,384 if fixed else ref['steps'] if ref else None)
                    train=clock()-st
                    cache[kind]=cfg,model,k,train
                cfg,model,k,train=cache[kind]
                times=[]
                for j in range(5 if fixed and not replay else 1):
                    st=clock()
                    execute(fn,cfg,mode,obs,laws,out)
                    times.append((clock()-st).tolist())
                total=train+times[0]
                spent[key]+=total[0]
                record=dict(seed=seed,kind=kind,mode=mode,phase=phase,steps=k,
                      model=fingerprint(model),table=sha(*cfg),trace=sha(out),
                      regions=len(cfg[0]),metrics=diagnose(out,laws))
                if replay:
                    assert all(ref[a]==v for a,v in record.items()),(seed,kind,mode)
                record.update(train=train.tolist(),online=times,total=total.tolist())
                print(json.dumps(record,separators=(',',':')),file=log,flush=True)
            print(phase,w+1,min(spent.values()),max(spent.values()),flush=True)
    if replay:print('REPRODUCED',len(readback),flush=True)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        scan=compile_lib(Path(tmp)/'kernel.so')
        for phase in sys.argv[1:]:
            if phase.startswith('replay-'):
                phase=phase.split('-')[1]
                main(scan,Path(tmp)/(phase+'.log'),phase+'.jsonl',phase)
            else:
                assert phase in ('fixed','timed')
                main(scan,phase+'.jsonl',phase=phase)
