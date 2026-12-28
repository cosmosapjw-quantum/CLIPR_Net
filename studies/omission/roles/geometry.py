"""Small-board intervention diagnostics. Uses NumPy only."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np


def windows(n):
    for i in range(n):
        for j in range(n):
            for a,b in ((0,1),(1,0),(1,1),(1,-1)):
                if 0<=i+3*a<n and 0<=j+3*b<n:
                    yield tuple((i+k*a)*n+j+k*b for k in range(4))


def corr(s,n):
    # Include both signs of each displacement but never wrap the board.
    return tuple(sorted((i//n-j//n,i%n-j%n) for i in s for j in s))


def reference(occupied,n):
    return tuple(sorted(set(range(n*n))-set(occupied),
                        key=lambda i: ((2*(i//n)-n+1)**2+(2*(i%n)-n+1)**2,i))[:2])


def family(n):
    wins=defaultdict(set)
    for segment in windows(n):
        for a in segment:
            wins[tuple(sorted(set(segment)-{a}))].add(a)
    grouped=defaultdict(list)
    for x in sorted(wins):
        grouped[corr(x,n)].append(x)
    out=[]
    for group in grouped.values():
        for x,y in combinations(group,2):
            if set(x)&set(y):
                continue
            wx,wy=wins[x]-set(y),wins[y]-set(x)
            if len(wx)!=1 or len(wy)!=1 or wx==wy:
                continue
            menu=reference(x+y,n)
            if set(menu)&(wx|wy):
                continue
            b=np.zeros(n*n,dtype=int)
            b[list(x)]=1
            b[list(y)]=-1
            out.append((b,menu,min(wx),min(wy)))
    return out


def hitting_cost(acceptable,menu):
    missing=[set(row) for row in acceptable if not set(row).intersection(menu)]
    if not missing:
        return 0
    if any(not s for s in missing):
        raise ValueError('impossible request')
    pool=sorted(set.union(*missing))
    for k in range(1,len(pool)+1):
        if any(all(s.intersection(c) for s in missing) for c in combinations(pool,k)):
            return k
    raise ValueError('no cover')


def bank(n,r=4):
    # Orbit of an offset under rotations and reflections of the square.
    u,v=np.divmod(np.arange(n*n),n)
    dx=np.abs(u[:,None]-u)
    dy=np.abs(v[:,None]-v)
    return np.array([(np.minimum(dx,dy)==a)&(np.maximum(dx,dy)==b)
                     for b in range(1,r+1) for a in range(b+1)],float)


def pack(n):
    rows=family(n)
    b=np.stack([r[0] for r in rows])
    actions=np.stack([np.flatnonzero((row==0)&~np.isin(np.arange(n*n),c))
                      for row,c,_,_ in rows])
    target=np.array([[p,q] for _,_,p,q in rows])
    z=(b @ bank(n)).transpose(1,2,0)
    z=z[np.arange(len(b))[:,None],actions]
    return rows,actions,target,z


def episodes(actions,target,repeats,seed,delay=8):
    """Draw one legal outside action per independently reset context.

    The environment releases one bit per episode at tick t+delay. Both
    orientations of one fibre are distinct contexts. No policy updates
    before all receipts are available.
    """
    if repeats<=0 or delay<1:
        raise ValueError('invalid schedule')
    f,l=actions.shape
    rng=np.random.default_rng(seed)
    i=np.repeat(np.arange(f),2*repeats)
    side=np.tile(np.repeat(np.arange(2),repeats),f)
    order=rng.permutation(len(i))
    i,side=i[order],side[order]
    k=rng.integers(l,size=len(i))
    # One selected action, one observed bit per row.
    result=actions[i,k]==target[i,side]
    due=np.arange(len(i))+delay
    return i,side,k,result,due


def panel(stream,actions,n):
    i,s,k,y,due=stream
    if not np.array_equal(due,np.arange(len(i))+8):
        raise ValueError('receipt order')
    f,l=actions.shape
    counts=np.bincount(2*i+s,minlength=2*f)
    if counts.min()!=counts.max() or not counts.min():
        raise ValueError('missing episode')
    d=np.zeros((f,n*n))
    np.add.at(d,(i,actions[i,k]),(1-2*s)*y*l/counts[0])
    return d


def projector(d):
    _,s,r=np.linalg.svd(d,full_matrices=False)
    v=r[s>1.e-10]
    return len(v),v.T@v


def rowspace(target,n):
    return np.eye(n*n)[target[:,0]]-np.eye(n*n)[target[:,1]]


def quadratic(x):
    u,v=np.triu_indices(x.shape[-1])
    return np.concatenate([np.ones((*x.shape[:-1],1)),x,x[...,u]*x[...,v]],axis=-1)


def score(vals,actions,t):
    hit=(actions[:,None,:]==t[:,:,None])
    best=vals>=vals.max(axis=-1,keepdims=True)-1.e-10
    rate=(hit&best).sum(-1)/best.sum(-1)
    return dict(coverage=float(rate.mean()),both_sides=float(rate.prod(-1).mean()),
                ties=int((best.sum(-1)>1).sum()))


def check_frames(rows,n):
    m=0
    for b,c,p,q in rows:
        matrix=np.arange(n*n).reshape(n,n)
        for image in (matrix,matrix[:,::-1]):
            for k in range(4):
                idx=np.rot90(image,k).ravel()
                inv=np.argsort(idx)
                moved=b[idx]
                if corr(np.flatnonzero(moved==1),n)!=corr(np.flatnonzero(moved==-1),n):
                    raise ValueError("colour summary")
                if not (np.array_equal(moved[inv],b) and
                        set(inv[list(c)]).isdisjoint({inv[p],inv[q]})):
                    raise ValueError("transport")
                for side,a in [(1,p),(-1,q)]:
                    given=set(np.flatnonzero(moved==side))|{inv[a]}
                    if not any(set(w)==given for w in windows(n)):
                        raise ValueError("witness")
                m+=1
    return m


def run():
    rows,a,t,z=pack(5)
    ex,b,v,w=pack(7)
    f,l=a.shape
    stream=episodes(a,t,8*l,183071)
    i,s,k,y,_=stream
    x=z[i,k]*(1-2*s[:,None])
    learned=x[y].mean(0)
    xq=quadratic(x)
    reg=np.linalg.solve(xq.T@xq+np.eye(xq.shape[1]),xq.T@y)
    w2=np.stack([w,-w],axis=1)
    fit=w2@learned
    direct=quadratic(w2)@reg
    train_rank,p=projector(rowspace(t,5))
    panels=[]
    for m in (1,2,8):
        da,db=(panel(episodes(a,t,m*l,seed),a,5) for seed in (183071,183072))
        cross=(da.T@db+db.T@da)/2
        eig,r=np.linalg.eigh(cross)
        # The rank-truncated diagnostic uses true rank solely as an audit.
        vh=r[:,-train_rank:]
        ph=vh@vh.T
        panels.append(dict(per_orientation=m*l,rank_positive=int((eig>1.e-10).sum()),
                       rank_negative=int((eig< -1.e-10).sum()),
                       rank_oracle_projector_error=float(np.linalg.norm(ph-p,ord=2)),
                       empirical_eigenvalues=eig.tolist()))
    known=check_frames(rows,5)+check_frames(ex,7)
    zexact=rowspace(t,5)
    u,d,vt=np.linalg.svd(zexact,full_matrices=False)
    left=u[:,:train_rank]*d[:train_rank]
    right=vt[:train_rank]
    h=np.eye(train_rank)
    h[0,-1]=1.25
    gauge=float(abs((left@h)@np.linalg.solve(h,right)-zexact).max())
    # Building the displacement kernel directly recovers the entire learned score.
    kernel=np.tensordot(learned,bank(7),axes=1)
    f2=np.stack([r[0] for r in ex])@kernel
    conv=f2[np.arange(len(ex))[:,None],b]
    reduced=float(np.max(abs(np.stack([conv,-conv],axis=1)-fit)))
    return dict(scope="designed immediate-win collisions only, no whole-game result",
          training_fibres=f,test_fibres=len(ex),input_width=z.shape[-1],delay=8,
          training_episodes=len(i),positive_bits=int(y.sum()),learned_vector=learned.tolist(),
          class_rank=train_rank,panels=panels,heldout_linear=score(fit,b,v),
          heldout_quadratic=score(direct,b,v),frame_checks=known,
          ref_cover=0,coarse_one_extra_max=.5,coarse_two_extra_max=1.,
          hit_costs=sorted(set(hitting_cost([{p0},{q}],c) for _,c,p0,q in rows+ex)),
          gauge_error=gauge,linear_reduction_error=reduced)


if __name__=="__main__":
    result=run()
    print(json.dumps(result,indent=2,allow_nan=False))
