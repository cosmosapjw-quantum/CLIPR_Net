"""Discover a partition, freeze it and challenge it with independent receipts."""
import json
import math
import numpy as np
from .geometry import episodes, panel, pack, projector, rowspace

def hit(l,m):
    return -math.expm1(m*math.log1p(-1/l))

def best(l):
    return max(range(1,3*l+1),key=lambda m:hit(l,m)**2/m)

def components(a,t,m):
    d=panel(episodes(a,t,m,183071),a,5)
    keep=np.count_nonzero(d,axis=1)==2
    rank,P=projector(np.sign(d[keep]))
    diff=np.eye(P.shape[0])-P
    split=np.linalg.norm(diff[:,None,:]-diff[None,:,:],axis=-1)>1.e-7
    return rank,P,split,keep,d

def run(dump=None):
    _,a,t,_=pack(5)
    F,l=a.shape
    rows=[]
    for train in (17,1):
        rank,P,split,keep,d=components(a,t,train)
        m=best(l)
        T=2048
        rng=np.random.default_rng(492871)
        fibre=rng.integers(F,size=T)
        picks=a[fibre[:,None,None],rng.integers(l,size=(T,2,m))]
        # Decisions are nonadaptive. Consume the entire stream only after delay.
        y=picks==t[fibre,:,None]
        due=np.arange(y.size)+8
        assert due[-1]==y.size+7
        both=y.any(-1).all(-1)
        found=np.where(y,picks,-1).max(-1)
        crossings=int(split[tuple(found[both].T)].sum())
        upper=-math.expm1(math.log(.05)/T)/(hit(l,m)**2) if not crossings else None
        actual=split[tuple(t.T)].mean()
        ref,R=projector(rowspace(t,5))
        r0,P0=projector(d)
        rows.append(dict(train=train,complete=int(keep.sum()),inferred_rank=rank,
                         reference_rank=ref,operator_error=float(np.linalg.norm(P-R,2)),
                         raw_rank=r0,raw_mse=float(((P0-R)**2).mean()),sign_mse=float(((P-R)**2).mean()),
                         heldout_pairs=T,m=m,draws=y.size,both=int(both.sum()),crossings=crossings,
                         crossing_fraction_upper=upper,actual=float(actual)))
        if dump is not None and train==17:
            dump.extend(v.ravel().tolist() for v in (P0,P,R))
    return dict(optima=[best(l) for l in [17,41]],rows=rows)

if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
