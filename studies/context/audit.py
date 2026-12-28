"""Summaries from 6 independent training and evaluation streams. No trial-wise error bars."""
import json
from pathlib import Path
from statistics import mean,stdev
from math import sqrt
from itertools import product

def distribution(diff):
    # Equal weight per stream, t interval as a sensitivity summary, not simultaneous coverage.
    m=mean(diff)
    radius=2.570581836*stdev(diff)/sqrt(6)
    prob=sum(abs(sum(u*v for u,v in zip(diff,p)))>=abs(sum(diff))-1e-12
             for p in product([-1,1],repeat=6))/64
    return dict(values=diff,mean=m,lo=m-radius,hi=m+radius,sign_flip=prob)

def main():
    data=[json.loads(l) for l in Path(__file__).with_name("rows.jsonl").read_text().splitlines()]
    rows=[[r for r in data if r['rounds']==j] for j in range(3)]
    for r in rows:
        assert [x['seed'] for x in r]==list(range(29190,29196))
    summary=dict(budget=[dict(cpu=sum(d['elapsed'][0] for d in r),wall=sum(d['elapsed'][1] for d in r),
       steps=sum(d['iterations'] for d in r), train=sum(d['train'][1] for d in r),
       reads=sum(sum(12*(16*(96,192,384)[i%3]+128) for i in range(d['iterations'])) for d in r))
       for r in rows])
    for phase in ('timed','fixed'):
        summary[phase]={}
        for name in data[0][phase]:
            a=[[x[phase][name] for x in r] for r in rows]
            for x,y,z in zip(*a):
                for key in ('address','empty','new','table_all','table_missing','table_novel'):
                    assert x[key]==y[key]==z[key]
                assert x['swap_all']==x['all'] and x['swap_missing']==x['missing']
            total=[{k:sum(x[k] for x in r) for k in r[0]} for r in a]
            def gap(index,control,k='missing',den='empty'):
                return distribution([100*(x[k]-y[k])/(x[den] if den else 64*256)
                         for x,y in zip(a[index],a[control])])
            record=dict(totals=total,one=gap(1,0),two=gap(2,0),revision=gap(2,1),
                all_one=gap(1,0,'all',None),all_two=gap(2,0,'all',None),
                all_revision=gap(2,1,'all',None))
            summary[phase][name]=record
    return summary

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    print(json.dumps(main(),indent=1,allow_nan=False))
