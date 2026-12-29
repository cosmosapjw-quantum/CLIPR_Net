"""Independent exact calculation and paired summaries. Standard library."""
import itertools
import json
import statistics
from fractions import Fraction as F
from pathlib import Path

BASE = Path(__file__).parent


def theory():
    w = (4, 8, 12)
    answers = {}
    for p in (F(0),F(1,4),F(3,5),F(1)):
        hits=reads=0
        for h in itertools.product(range(4), repeat=3):
            def acc(t,k):
                if t>=2:
                    return F(1)
                return [F(1,2),F(3,4),F(3,4),F(27,32)][t+k]
            options=[]
            for m in itertools.product(range(3), repeat=3):
                if sum(m)<=2:
                    val=sum(v*acc(t,k) for v,t,k in zip(w,h,m))
                    options.append((val-p*sum(m),-sum(m),val))
            _,cost,x=max(options)
            hits+=x
            reads-=cost
        answers[str(p)] = [str(hits/(64*24)), str(F(reads,64))]
    assert answers['0']==['2719/3072','11/8']
    return answers


def diff(a,b):
    x=[100*(v[0]/v[1]-w[0]/w[1]) for v,w in zip(a,b)]
    d=statistics.mean(x)
    h=2.5705818366*statistics.stdev(x)/len(x)**.5
    return [round(v,6) for v in (d,d-h,d+h)]


def summary(rows, start=64100):
    group={k:sorted([r for r in rows if r['model']==k],key=lambda r:r['seed'])
           for k in ('direct','transport','analytic')}
    results={'theory':theory()}
    by={}
    for k,g in group.items():
        assert [r['seed'] for r in g]==list(range(start,start+6))
        costs=[r['times'][-1] for r in g]
        entry={'cpu_wall':[round(sum(t),5) for t in zip(*costs)]}
        for col in ('updates','calibration_reads','train_reads'):
            if col in g[0]:
                entry[col]=sum(r[col] for r in g) if col=='updates' else [sum(z) for z in zip(*(r[col] for r in g))]
        for test in ('primary','none','split','greedy','unrestricted','same','checkpoint','long','noise',0,1,2):
            if isinstance(test,str) and test not in g[0]:
                continue
            a=[r[test] if isinstance(test,str) else r['prices'][test] for r in g]
            by[k,test]=a
            x=[sum(z) for z in zip(*a)]
            assert 0<=x[2]<=4096*6*2 and x[1]==sum(x[7::2]) and x[0]==sum(x[6::2])
            assert x[1]==4096*6*(32 if test=='long' else 24)
            entry[str(test)]=[round(100*x[0]/x[1],5), round(x[2]/24576,6)]
            if test=='primary':
                entry['strata']=[round(100*x[i]/x[i+1],4) for i in range(6,14,2)]
                entry['two_on_old']=x[5]
        results[k]=entry
    for t in ('primary','same','checkpoint','long','noise','none'):
        results['delta_'+t]=diff(by['transport',t],by['direct',t])
    for t in ('greedy','split','none'):
        results['analytic_vs_'+t]=diff(by['analytic','primary'],by['analytic',t])
    for k in ('direct','transport'):
        results['cal_minus_exact_'+k]=diff(by[k,'primary'],by[k,'same'])
    return results


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows=[json.loads(s) for s in (BASE/'rows.jsonl').read_text().splitlines()]
    print(json.dumps(summary(rows),indent=2,sort_keys=True))
