"""Observation limits independent of the fitted readers. No network or file input."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from math import log
import json


SIGNS = (-1, 1)
NOMINAL = F(17,20)
WITNESS = F(27,40)
DELAY = 2
CLASSES = {'full': NOMINAL, 'one_edge': WITNESS}


def kl(u, v):
    """Natural units, probabilities in (0,1)."""
    return float(u) * log(u/v) + float(1-u)*log((1-u)/(1-v))


def majority(edges):
    return 1 if sum(edges) > 0 else -1


def enum(law):
    """Fixed hidden matching. Renaming objects does not change the law."""
    rows = defaultdict(lambda: [F(0),F(0)])
    for x in product(SIGNS,repeat=8):
        e=(x[0]*x[1], -x[2]*x[3], x[4]*x[5])
        old=majority(e)
        truth={'nominal':old,'reversed':-old,'other_flip':majority(e[:2]+(-e[2],))}[law]
        for r,y in product(SIGNS,repeat=2):
            mass=F(10+y*(7*truth+2*r), 20*512)
            # All diagnostics use one observed Y. The alternative comparisons
            # are possible only because answers have no causal effect on Y.
            for name,d in [('full',old),('one_edge',e[0]),('noise',x[6]*x[7]),('cheap',r)]:
                rows[name][0]+=mass
                rows[name][1]+=mass*(d==y)
                if name!='cheap':
                    row=rows[name+('_same' if r==d else '_diff')]
                    row[0]+=mass
                    row[1]+=mass*(d==y)
            if e[1]==e[2]==-e[0]:
                rows['selected'][0]+=mass
                rows['selected'][1]+=mass*(e[0]==y)
    assert all(rows[name][0]==1 for name in ('full','one_edge','noise','cheap'))
    assert rows['selected'][0]==F(1,4)
    return {k:hits/den for k,(den,hits) in rows.items()}


def channels():
    table={key:enum(key) for key in ['nominal','reversed','other_flip']}
    good,bad,alt=table.values()
    assert good['cheap']==bad['cheap']==alt['cheap']==F(3,5)
    assert good['noise']==bad['noise']==F(1,2)
    assert good['selected']==bad['full']==F(3,20)
    assert good['one_edge']==alt['one_edge'] and alt['full']==F(1,2)
    values={}
    for key,p in CLASSES.items():
        assert good[key]==p and bad[key]==1-p
        assert good[key+'_same']==p+F(1,10)
        assert bad[key+'_diff']==1-p-F(1,10)
        info={h:kl(bad[key+h],good[key+h])/2 for h in ('_same','_diff')}
        values[key]=dict(keep_both=sum(info.values()), erasing_H=kl(1-p,p),
                         retain_diff_only=info['_diff'])
        assert values[key]['keep_both']>values[key]['erasing_H']>info['_diff']
    return dict(rates={law:{k:str(v) for k,v in t.items()} for law,t in table.items()},
                information=values)


def tridiagonal(p,m):
    """From each interior site, compute exit probability at -m and mean steps.

    Independent rational elimination of (I-Q) with two right-hand sides.
    Positive drift under reversal. Wrong outcome at -m.
    """
    n=2*m-1
    a=[[F(int(i==j)) for j in range(n)]+[F(0),F(1)] for i in range(n)]
    for i,row in enumerate(a):
        if i>0:
            row[i-1]=p-1
        else:
            row[-2]=1-p
        if i<n-1:
            row[i+1]=-p
    for j in range(n):
        a[j]=[x/a[j][j] for x in a[j]]
        for i in range(n):
            if i!=j:
                a[i]=[x-a[i][j]*y for x,y in zip(a[i],a[j])]
    return a[m-1][-2:]


def equality():
    tests=[]
    for key,p in CLASSES.items():
        for m in (1,2,3,4,7):
            err,needed=tridiagonal(p,m)
            expected=1/(1+(p/(1-p))**m)
            assert err==expected and needed==m*(1-2*err)/(2*p-1)
            bound=kl(1-err,err)/kl(p,1-p)
            assert abs(float(needed)-bound)<1.e-11
            tests.append(dict(name=key, m=m, error=str(err), expected=str(needed),
                              kl_bound=bound, serial_calls=float(needed),
                              serial_tick=2*float(needed), dense_tick_and_calls=1+float(needed)))
    return tests


def first_alarm(p_up,m,probability,horizon):
    """Initial score zero, first alarm must be before last decision is made."""
    state=[F(1)]+[F(0)]*(m-1)
    for _ in range(max(horizon-DELAY,0)):
        nxt=[F(0)]*m
        for i,v in enumerate(state):
            nxt[i]+=v*(1-probability)
            nxt[max(0,i-1)]+=v*probability*(1-p_up)
            if i+1<m:
                nxt[i+1]+=v*probability*p_up
        state=nxt
    return 1-sum(state)


def monitor(p,horizon=256):
    m=1
    while first_alarm(1-p,m,F(1),horizon)>F(1,20):
        m+=1
    assert m>1
    return m


def monitoring():
    out={}
    for key,p in CLASSES.items():
        m=monitor(p)
        out[key]=dict(m=m,alpha=float(first_alarm(1-p,m,F(1),256)),
                      lower_m_alpha=float(first_alarm(1-p,m-1,F(1),256)),
                      power={str(rate):[float(first_alarm(p,m,rate,t)) for t in (16,256)]
                             for rate in (F(0),F(1,4),F(1,2),F(1))})
    return out


def local():
    p=float(NOMINAL)
    alpha=.05
    rho=kl(1-alpha,alpha)
    rows=[]
    for den in (1,2,4,16,64,256):
        mu=1./den
        joint=mu*kl(1-p,p)
        mixture=p-mu*(2*p-1)
        dropped=kl(mixture,p)
        mi=mu*kl(1-p,mixture)+(1-mu)*kl(p,mixture)
        assert abs(joint-dropped-mi)<1e-11 and mi>=-1e-13
        quad=mu*mu*(2*p-1)**2/(2*p*(1-p))
        rows.append(dict(mass=mu, keep_z=joint, drop_z=dropped, gap=mi,
                         quadratic=quad, bound_keep=rho/joint,bound_drop=rho/dropped))
    return rows


def main():
    assert __debug__
    print(json.dumps(dict(observation=channels(),symmetric=equality(),monitor=monitoring(),
                          context=local()),indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
