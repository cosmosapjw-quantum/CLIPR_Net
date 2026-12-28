"""New seeds and a stronger ablation. Fit a common nonlinear reader with or without learned attention."""
import json
import torch
import numpy as np
from run import train_one, counts, world, Field, clock, prepare
from check_context import optimize, profile_weights

def paired(s):
    def join(table):
        res=np.eye(12)
        _,matching=optimize(profile_weights(table.tolist()))
        for a,b in matching:
            res[a,b]=res[b,a]=1
        return res
    return torch.from_numpy(np.stack([join(t)@t@join(t.T) for t in s[:,0].numpy()]))


@torch.no_grad()
def assess(net,seed):
    blocks=[]
    for i in range(8):
        s,idx,y,h=world([295312,seed,i],16,192,256,'test')
        out=paired(s) if net is None else net(s)
        blocks.append(counts(out,idx,y,h))
    return {k:sum(b[k] for b in blocks) for k in blocks[0]}


def fit(seed,mode):
    t=clock()
    torch.manual_seed(seed)
    net=Field(int(mode!='direct'))
    if mode=='frozen':
        net.scale.requires_grad_(False)
    opt=torch.optim.Adam(net.parameters(),lr=.012)
    i=0
    while max(clock()-t)<3.8:
        train_one(net,opt,seed,i)
        i+=1
    tr=clock()-t
    scores=assess(net,seed)
    elapsed=clock()-t
    return dict(seed=seed,model=mode,train=tr.tolist(),elapsed=elapsed.tolist(),
                 steps=i,results=scores,params={k:v.tolist() for k,v in net.state_dict().items()})


if __name__=='__main__':
    prepare()
    for i in range(6):
        seed=32110+i
        for j in range(3):
            rec=fit(seed,('direct','frozen','learned')[(i+j)%3])
            print(json.dumps(rec,separators=(',',':'),allow_nan=False),flush=True)
        t=clock()
        scores=assess(None,seed)
        print(json.dumps(dict(seed=seed,model='pair-prior',results=scores,
                         elapsed=(clock()-t).tolist())),flush=True)
