"""Post hoc diagnostic with no supplied role multiplicity, noise rate or parameter training."""
from math import lgamma
import numpy as np
import torch
from confirm import assess
from run import world, counts, clock
from pathlib import Path
import json

# Ordered Bernoulli observations. The counts are sufficient, no combinatorial factor.
def merge(pos,neg):
    size=len(pos)
    N=int((pos+neg).sum())
    h=np.array([lgamma(i+.5)-lgamma(.5) for i in range(N+1)])
    g=np.array([lgamma(i+1.) for i in range(N+1)])
    def evidence(x,y):
        return (h[x]+h[y]-g[x+y]).sum(axis=-1)
    Z=np.eye(size,dtype=int)
    while len(pos)>1:
        i,j=np.triu_indices(len(pos),1)
        current=evidence(pos,neg)
        gains=evidence(pos[i]+pos[j],neg[i]+neg[j])-current[i]-current[j]
        k=gains.argmax()
        if gains[k] <= 1.e-10:
            break
        a,b=i[k],j[k]
        for arr in [pos,neg,Z]:
            arr[a]+=arr[b]
        pos,neg,Z=(np.delete(arr,b,axis=0) for arr in (pos,neg,Z))
    return Z.T@Z, len(Z)


def predict(stats):
    tables=[]
    sizes=[]
    for s,n in stats.int().numpy():
        A,l=merge((n+s)//2,(n-s)//2)
        B,r=merge((n+s).T//2,(n-s).T//2)
        sizes.extend([l,r])
        tables.append(A@s@B)
    return torch.tensor(np.stack(tables)),sizes


def run(mode):
    start=clock()
    summary=[]
    sizes=[]
    for seed in range(32110,32116):
        for i in range(8):
            # Same draws for the rank-five follow-up. Secondary distinct-role check.
            s,idx,y,h=world([295312,seed,i],16,192,256,mode)
            out,z=predict(s)
            sizes.extend(z)
            summary.append(counts(out,idx,y,h))
    result={k:sum(x[k] for x in summary) for k in summary[0]}
    result['sizes']=np.bincount(sizes,minlength=13).tolist()
    result['elapsed']=(clock()-start).tolist()
    return result

if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps({m:run(m) for m in ('test','unique')},indent=1))
