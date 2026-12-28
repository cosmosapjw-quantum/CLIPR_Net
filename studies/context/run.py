"""Equal-observation checkpoints and a separate clock-capped training run. CPU only."""
import json, sys, time
import numpy as np
import torch
import torch.nn.functional as loss
from clipr_discovery.context import Field
from world import world, feedback

CASES=[('test',192),('source',192),('unique',192),('test',96),('test',384),
       ('test',768),('bridge',384),('split',384)]
B=12
T=64
CAP=4.
steps=128

def clock():
    return np.array([time.process_time(),time.perf_counter()])


def train_one(net,optimizer,seed,i):
    stats,idx,y,_=world([1000,seed,i], B,(96,192,384)[i%3],64,'train')
    logits,labels,_=feedback(net(stats),idx,y)
    L=loss.softplus(-labels*logits).mean()
    optimizer.zero_grad(set_to_none=True)
    L.backward()
    optimizer.step()
    return L.item()


def counts(out,idx,y,truth):
    F,role,address,empty,virgin=truth
    _,_,correct=feedback(out,idx,y)
    agreement=(np.where(out.numpy()>=0,1,-1)==F).all((1,2)) & address
    data={'address':address,'all':correct,'missing':correct & empty,
          'empty':empty,'new':virgin&empty,'novel':correct&empty&virgin,'exact':agreement}
    return {k:int(v.sum()) for k,v in data.items()}


@torch.no_grad()
def test(net, seed, extra=False):
    results={}
    for mode,n in CASES:
        chunks=[]
        for first in range(0,T,16):
            s,idx,y,h=world([4001,seed,CASES.index((mode,n)),first],16,n,256,mode)
            if extra:
                out,history=net(s,trace=True)
            else:
                out=net(s)
            c=counts(out,idx,y,h)
            if extra:
                c.update({'table_'+k:v for k,v in counts(s[:,0],idx,y,h).items()})
                c.update({'swap_'+k:v for k,v in counts(net(s,exchange=True),idx,y,h).items()})
                for j,(a,b,_,_) in enumerate(history):
                    selected=torch.stack((a,b),1).argmax(-1).numpy()
                    c['twin'+str(j)]=int((np.take_along_axis(h[1],selected,-1)==h[1]).sum())
            chunks.append(c)
        results[mode+str(n)]={k:sum(c[k] for c in chunks) for k in chunks[0]}
    return results


def run(seed,rounds,cap=CAP):
    torch.manual_seed(seed)
    t=clock()
    net=Field(rounds)
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    i=0
    while True:
        L=train_one(net,opt,seed,i)
        i+=1
        if i==steps:
            fixed={k:p.detach().clone() for k,p in net.state_dict().items()}
        if max(clock()-t)>=cap:
            break
    train=clock()-t
    if i<steps:
        raise RuntimeError((i,seed,rounds))
    measured=test(net,seed)
    duration=clock()-t
    learned={k:v.tolist() for k,v in net.state_dict().items()}
    diagnostic=test(net,seed,True)
    assert all(measured[m][k]==diagnostic[m][k] for m in measured for k in measured[m])
    net.load_state_dict(fixed)
    return dict(seed=seed,rounds=rounds,train=train.tolist(),elapsed=duration.tolist(),
                iterations=i,last_loss=L,params=learned,timed=diagnostic,fixed=test(net,seed,True))


def prepare():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    for rounds in range(3):
        net=Field(rounds)
        opt=torch.optim.Adam(net.parameters(),lr=.012)
        for i in range(5):
            train_one(net,opt,14,i)

if __name__=='__main__':
    prepare()
    for j in range(6):
        for offset in range(3):
            d=run(29190+j,(offset+j)%3)
            print(json.dumps(d,separators=(',',':'),allow_nan=False),flush=True)
            print(j,d['rounds'],d['iterations'],d['elapsed'],file=sys.stderr,flush=True)
