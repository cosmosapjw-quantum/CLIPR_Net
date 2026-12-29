"""Independent path enumeration and calendar-time simulation for the detector."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

from limits import first_alarm


def brute(horizon, m, p, rate):
    # Incoming reports as increments. A crossing of a reflected barrier
    # equals any later cumulative sum exceeding an earlier sum by >= m.
    n=max(0,horizon-2)
    probs={-1:rate*(1-p),1:rate*p,0:1-rate}
    hits=F(0)
    for path in product([-1,0,1],repeat=n):
        walk=[0]
        mass=F(1)
        for y in path:
            walk.append(walk[-1]+y)
            mass*=probs[y]
        if any(walk[j]-min(walk[:j])>=m for j in range(1,n+1)):
            hits+=mass
    return hits


def enumerate_short():
    n=0
    for horizon in (0,1,2,3,6,8):
        for m in (1,3,5):
            for p in (F(17,20),F(13,40)):
                for rate in (F(1), F(1,4)):
                    assert brute(horizon,m,p,rate)==first_alarm(p,m,rate,horizon)
                    n+=1
    return n


def calendar(generator,p_up,prob_probe,level,horizon,n):
    # All scheduled observations continue after each first alarm, but the
    # first alarm time is irreversible in this diagnostic.
    lag_queue=np.zeros((2,n),dtype=np.int16)
    current=np.zeros(n,dtype=np.int16)
    alarm=np.full(n,horizon)
    for t in range(horizon):
        slot=t%2
        current=np.maximum(0,current+lag_queue[slot])
        alarm[(current>=level)&(alarm==horizon)]=t
        selected=generator.random(n)<prob_probe
        outcome=np.where(generator.random(n)<p_up,1,-1)
        lag_queue[slot]=selected*outcome
    assert (alarm>=min(horizon,level+1)).all()
    return np.mean(alarm<horizon)


def sprt_queue(errors,level,period):
    # Count physical probes that were ever issued by the time we stop.
    issue=0
    delivered=0
    y=0
    q={}
    for t in range(2*len(errors)+1):
        if t in q:
            delivered+=1
            y+=q.pop(t)
            if abs(y)>=level:
                return t,issue,delivered
        if t%period==0 and issue<len(errors):
            q[t+2]=errors[issue]
            issue+=1
    return None


def timeline():
    rows=0
    for path in product([-1,1],repeat=9):
        dense=sprt_queue(path,3,1)
        slow=sprt_queue(path,3,2)
        if slow is None or slow[2]>=len(path):
            continue
        n=slow[2]
        assert slow==(2*n,n,n) and dense==(n+1,n+1,n)
        rows+=1
    return rows


def main():
    assert __debug__
    path=Path(__file__).with_name('evidence.json') if len(sys.argv)<2 else Path(sys.argv[1])
    d=json.loads(path.read_text())
    rng=np.random.default_rng(404219)
    N=32768
    out=dict(paths=N,seed=404219,short_checks=enumerate_short(),delayed_paths=timeline())
    tests=[]
    for tag,b,m in [('full',.85,5),('one_edge',.675,10)]:
        monitor=d['monitor'][tag]
        assert monitor['m']==m and monitor['alpha']<=.05<monitor['lower_m_alpha']
        for horizon,rate,bad in [(256,'1',False),(16,'1',True),(16,'1/4',True),
                                  (256,'1/4',True),(256,'0',True)]:
            empirical=float(calendar(rng,b if bad else 1-b,float(F(rate)),m,horizon,N))
            analytic=monitor['power'][rate][int(horizon==256)] if bad else monitor['alpha']
            tests.append(dict(reader=tag,upward_shift=bad,rate=rate,ticks=horizon,
                              observed=empirical,analytic=analytic,difference=empirical-analytic))
    out['tests']=tests
    out['max_abs']=max(abs(r['difference']) for r in tests)
    assert out['max_abs']<.015
    print(json.dumps(out,indent=2,sort_keys=True,allow_nan=False))


if __name__=='__main__':
    main()
