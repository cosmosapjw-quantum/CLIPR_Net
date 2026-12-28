"""Alternating placement. +1 is the player about to act."""
import numpy as np
from functools import lru_cache

@lru_cache(None)
def lines(n):
    a=[]
    for y in range(n):
        for x in range(n):
            for dy,dx in ((0,1),(1,0),(1,-1),(1,1)):
                if 0<=y+3*dy<n and 0<=x+3*dx<n:
                    a.append([(y+i*dy)*n+x+i*dx for i in range(4)])
    return np.array(a)

def rollout(n,count,seed):
    rng=np.random.default_rng(seed)
    k=n*n
    paths=rng.random((count,k)).argsort(1)
    b=np.zeros((count,k),np.int8)
    obs=[]; acts=[]; who=[]; turns=[]
    alive=np.ones(count,bool)
    payoff=np.zeros(count,np.int8)
    for j in range(k):
        ix=np.where(alive)[0]
        if not len(ix):
            break
        sign=(-1)**j
        action=paths[ix,j]
        who.append(ix); turns.append(sign*np.ones(len(ix),np.int8))
        obs.append(b[ix]*sign); acts.append(action)
        b[ix,action]=sign
        if j>=6:
            win=(b[ix][:,lines(n)]==sign).all(-1).any(-1)
            alive[ix[win]]=False
            payoff[ix[win]]=sign
    payoff[alive]=rng.choice([-1,1],size=int(alive.sum()))
    return (np.concatenate(obs),np.concatenate(acts),
            np.concatenate(turns)*payoff[np.concatenate(who)],np.concatenate(who))

def rival(b,n,mode,noise):
    if mode==0:
        scores=noise
    else:
        ids=lines(n)
        pieces=b[:,ids]
        own=(pieces==1).sum(-1)
        opp=(pieces==-1).sum(-1)
        u=np.where((opp==0)&(own==3),1.e6,0.)
        u+=np.where((own==0)&(opp==3),1.e4,0.)
        if mode==2:
            u+=np.where(opp==0,4.**own,0.)+np.where(own==0,3.**opp,0.)
        inc=np.zeros((len(ids),n*n))
        np.put_along_axis(inc,ids,1,axis=1)
        scores=u@inc + noise*.001
    return np.where(b==0,scores,-np.inf).argmax(1)

def judge(b,n):
    pieces=b[:,lines(n)]
    own=(pieces==1).sum(-1)
    opp=(pieces==-1).sum(-1)
    inc=np.zeros((len(lines(n)),n*n),dtype=np.int16)
    np.put_along_axis(inc,lines(n),1,axis=1)
    win=(((own==3)&(opp==0)).astype(np.int16)@inc>0)&(b==0)
    danger=(((opp==3)&(own==0)).astype(np.int16)@inc>0)&(b==0)
    q=np.where(win,1,np.where(danger.sum(1,keepdims=True)-danger>0,-1,0))
    return np.where(b==0,q,-2)

def audit_states(n,m,seed):
    x,_,_,game=rollout(n,m,seed)
    rng=np.random.default_rng(seed+71)
    allowed=(x==0).sum(1)>=3
    p=rng.random(len(x))
    p[~allowed]=-1.
    u=np.full(m,-2.)
    np.maximum.at(u,game,p)
    ix=np.where(p==u[game])[0]
    assert len(ix)==m
    return x[ix[np.argsort(game[ix])]]
