"""Single delayed challenge of one nominated outsider. No game engine needed.

Study only: scores average the one-step effect on the *observed* contexts.
Each synthetic draw produces a single reward. Evaluation-only ground truth
is kept outside fitting and decision. Arms 2 and 3 are the withheld alternatives.
"""
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path
import gzip
import hashlib
import json
import math
import numpy as np

D = Path(__file__).resolve().parent
H, P, DELAY, STRIDE, CHECK, EXPIRE = 9600, 2048, 8, 256, 64, 2048
ALPHA, RHO = .05, 256.
K = (H+STRIDE-1)//STRIDE
PAIRS = list(combinations(range(6), 2))
SEEDS = range(63190001, 63190065)


def width(p):
    if not (0 < p < 1):
        raise ValueError("both actions require positive support")
    return 1/min(p, 1-p)


def dual(a, y, p, m1=.5, m0=.5):
    width(p)
    if a not in (0, 1) or y not in (0, 1) or not (0<=m1<=1 and 0<=m0<=1):
        raise ValueError("invalid bit or prediction")
    return m1-m0 + a*(y-m1)/p - (1-a)*(y-m0)/(1-p)


def bound(v, k=K, rho=RHO, alpha=ALPHA):
    if not (0<alpha<1 and k>=1 and rho>0 and np.isfinite(v).all() and np.all(np.asarray(v)>=0)):
        raise ValueError("invalid mixture parameters")
    return np.sqrt((rho+v)*(2*math.log(k/alpha)+np.log1p(v/rho)))


def scenes(rng,n):
    # Simulation private truth is used solely by the environment and audit.
    b = 2*rng.integers(2,size=(n,7))-1
    u=b[:,0:1].astype(float)
    x=b[:,1:].astype(float)
    sign=b[:,1]*b[:,2]
    x[:,0] = .8*u[:,0]+.6*x[:,0]
    return u,x,sign


def labels(rng,a,truth,effect):
    return (rng.random(len(a)) < .5+effect*a*truth).astype(int)


def quadratic(u,x):
    # Public features include u. With u² constant and x_1,...,x_5 binary,
    # the only nonconstant square x_0² equals 1 + 0.96 u r_0,
    # which is spanned by 1 and u x_0.
    z=np.column_stack([u,x])
    return np.column_stack([np.ones(len(z)),z]+[z[:,i]*z[:,j] for i,j in combinations(range(7),2)])


def fit(u,x,r):
    # Fit on training data only. Assess rank-one relaxation after centering.
    if np.linalg.matrix_rank(u)!=1:
        raise ValueError("unidentified nuisance")
    beta=(u.T@x)/(u[:,0]@u[:,0])
    def select(f):
        z=f-f.mean(axis=0)
        den=(z*z).sum(axis=0)
        if np.any(den<=1e-12):
            raise ValueError("collapsed direction")
        t=z.T@(r-r.mean())
        idx=int(np.argmax(t*t/den))
        return dict(idx=idx,mean=float(f[:,idx].mean()),coef=float(t[idx]/den[idx]),
                    relief=float(t[idx]**2/(den[idx]*len(r))))
    ls,_,rank,_=np.linalg.lstsq(quadratic(u,x),r,rcond=None)
    return dict(beta=beta.ravel().tolist(),direct_coef=ls.tolist(),direct_rank=int(rank),
                **{k:select(f) for k,f in banks(x,u,beta).items()})


def banks(x,u,beta):
    def pair(q):
        return np.stack([q[:,i]*q[:,j] for i,j in PAIRS],axis=1)
    h=x-u*beta
    return dict(raw_single=x,adjusted_single=h,raw_pair=pair(x),adjusted_pair=pair(h))


def nominate(fit0,u,x):
    out={}
    for k,f in banks(x,u,np.asarray(fit0['beta'])).items():
        m=fit0[k]
        out[k]=np.where(m["coef"]*(f[:,m["idx"]]-m["mean"])>=0,1,-1)
    out["complete_quadratic"]=np.where(quadratic(u,x)@np.asarray(fit0["direct_coef"])>=0,1,-1)
    return out


def discover(seed):
    rng=np.random.default_rng(seed)
    u,x,z=scenes(rng,P)
    a=2*rng.integers(2,size=P)-1
    y=labels(rng,a,z,.32)
    # Train in one batch only after the last delayed pilot label arrives.
    return fit(u,x,a*(2*y-1))


def decision(S,V,n,floor=0):
    starts=np.arange(0,n,STRIDE)
    totals=S[n]-S[starts]
    radius=bound(V[n]-V[starts])
    idx=np.flatnonzero((starts>=floor)&(np.abs(totals)>radius))
    if len(idx)==0:
        return 0,None
    j=idx[-1]
    return (1 if totals[j]>0 else -1), int(starts[j])


def trial(seed,fit0,changed,example=False,retire=True):
    rng=np.random.default_rng(seed+(100000 if changed else 200000))
    u,x,z=scenes(rng,H)
    nominees=nominate(fit0,u,x)
    q=nominees["adjusted_pair"]
    # Each channel has the same input distribution across all three segments.
    effect=np.repeat([.32,-.32,.32] if changed else [0.,0.,0.], H//3)
    # Generate uniforms from independent streams before the audit. Only one bit
    # is emitted for the chosen arm. The future is never passed to decision().
    coin=rng.random(H)
    payout=rng.random(H)
    S=np.zeros(H+1)
    V=np.zeros(H+1)
    audit_truth=np.r_[0.,np.cumsum(effect*q*z)]
    rows=[]
    bands=[]
    state=0
    floor=0
    last=0
    decisions=[]
    seen,covered=0,True
    exposure=pay=0
    states=[0,0,0]
    ratio=0.
    for t in range(H+DELAY):
        if t>=DELAY:
            # Close the prefix once, before the current action.
            n=t-DELAY+1
            old=rows[n-1]
            _,_,p,a,y=old
            S[n]=S[n-1]+dual(a,y,p)
            V[n]=V[n-1]+width(p)**2/4
            if n%CHECK==0:
                signal,start=decision(S,V,n,floor)
                if signal:
                    last=n
                    if retire:
                        floor=start
                if signal or n-last>=EXPIRE:
                    if state!=signal:
                        decisions.append([n,state,signal,start])
                    state=signal
                # Evaluation-only check of every inspected window.
                s=np.arange(0,n,STRIDE)
                b=bound(V[n]-V[s])
                e=np.abs(S[n]-S[s]-(audit_truth[n]-audit_truth[s]))
                ratio=max(ratio,float(np.max(e/b)))
                covered &= bool(np.all(e<=b))
                seen+=len(s)
                if example:
                    j=start if start is not None else 0
                    k=j//STRIDE
                    bands.append([n,state,signal,j,(S[n]-S[j])/(n-j),
                                  b[k]/(n-j),(audit_truth[n]-audit_truth[j])/(n-j)])
        if t>=H:
            continue
        p=.5+.25*state
        a=int(coin[t]<p)
        y=int(payout[t]<.5+effect[t]*q[t]*z[t]*a)
        # Record only the decision and its one realized outcome.
        rows.append((t,int((5-q[t])//2),p,a,y))
        states[state+1]+=1
        exposure+=a
        pay+=y
    # A prefix-only decision is a contrasting diagnostic on the same stream.
    prefix=np.arange(CHECK,H+1,CHECK)
    negative=bool(np.any(-S[prefix]>bound(V[prefix],k=1)))
    hits=[]
    for i,sgn in enumerate([1,-1,1]):
        left,right=3200*i,3200*(i+1)
        times=[n+DELAY-left for n,_,new,_ in decisions if new==sgn and left<n+DELAY<=right]
        hits.append(times[0] if times else None)
    r=dict(seed=seed,changed=changed,checkpoints=H//CHECK,inspected=seen,
           covered=covered,max_error_over_bound=ratio,changes=decisions,
           target_entry_lag=hits,prefix_ever_negative=negative,states=states,
           side_choices=exposure,pay=pay,
           nomination_hits={k:int(np.sum(f==z)) for k,f in nominees.items()})
    if example:
        r['bands']=bands
        payload=''.join(','.join(map(str,row))+'\n' for row in rows)
        data=payload.encode()
        r["receipts_sha256"]=hashlib.sha256(data).hexdigest()
        (D/('switch.csv.gz' if changed else 'null.csv.gz')).write_bytes(gzip.compress(data,mtime=0))
    return r


def exact():
    p=F(1,10)
    means=[F(13,20),F(7,10)]
    results=[]
    for m1,m0 in [(F(1,2),F(1,2)),(F(1,4),F(3,5))]:
        us=[]
        for a in (0,1):
            for y in (0,1):
                mass=(p if a else 1-p)*(means[a] if y else 1-means[a])
                us.append((mass,dual(a,y,p,m1,m0),(2*a-1)*(2*y-1)))
        results.append([str(sum(s*r for s,r,_ in us)),str(sum(s*g for s,_,g in us))])
    return results


def summary(rows):
    out={}
    for name,b in [('null',False),('switch',True)]:
        rr=[r for r in rows if r['changed']==b]
        if not rr:
            continue
        lags=[[r['target_entry_lag'][j] for r in rr if r['target_entry_lag'][j] is not None] for j in range(3)]
        out[name]=dict(runs=len(rr),covered=sum(r['covered'] for r in rr),
             ever_crossed=sum(bool(r['changes']) for r in rr),
             ever_negative_prefix=sum(r['prefix_ever_negative'] for r in rr),
             enter=[len(v) for v in lags],median_lag=[float(np.median(v)) if v else None for v in lags],
             max_error_over_bound=max(r['max_error_over_bound'] for r in rr),
             mean_reward=sum(r['pay'] for r in rr)/(len(rr)*H),
             nomination_rates={k:sum(r['nomination_hits'][k] for r in rr)/(len(rr)*H)
                               for k in rr[0]['nomination_hits']})
    return out


if __name__=="__main__":
    rows=[]
    unrestricted=[]
    fits=[]
    for i,seed in enumerate(SEEDS):
        f=discover(seed)
        fits.append(f)
        for b in (False,True):
            rows.append(trial(seed,f,b,i==0))
            unrestricted.append(trial(seed,f,b,retire=False))
    obj=dict(confirmation=False,context="synthetic challenge with single delayed binary reward",
             schedule=dict(H=H,delay=DELAY,check=CHECK,stride=STRIDE,K=K,rho=RHO,alpha=ALPHA,expiry=EXPIRE),
             example_fields=["t","nominee","p","action","bit"],exact=exact(),fits=fits,
             trace_fields=["n","state","signal","start","mean","radius","true_mean"],
             initial_rows=unrestricted,initial_summary=summary(unrestricted),
             changes_fields=["matured","previous","new","start"],rows=rows,summary=summary(rows))
    (D/'evidence.json').write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(obj['summary'],indent=2))
