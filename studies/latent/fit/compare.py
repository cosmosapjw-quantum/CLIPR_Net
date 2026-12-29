"""Paired time-controlled secondary checks. Run here with python compare.py."""
import json
from statistics import mean, stdev
from pathlib import Path

root=Path(__file__).parent
def rows(path):
    return list(map(json.loads,(root/path).read_text().splitlines()))

def report():
    projected={r['seed']: r['test'] for r in rows('rows.jsonl')
               if r['kind']=='projected' and r['budget']=='timed'}
    assert list(projected)==list(range(81100,81106))
    out={}
    for flag, name in enumerate(['raw','compressed']):
        a=[r for r in rows('control.jsonl') if r['compressed']==flag]
        assert [v['seed'] for v in a]==list(projected)
        scores=[100*r['hits']/8192 for r in a]
        d=[100*projected[r['seed']]/8192-s for r,s in zip(a,scores)]
        m=mean(d)
        h=2.5705818366*stdev(d)/6**.5
        out[name]=dict(task=mean(scores),unasked=100*mean(v['nominal'][1] for v in a)/(3*8192),
            cpu_wall=[sum(s) for s in zip(*(v['total'] for v in a))],
            steps=[r['steps'] for r in a],projected_minus_control=[m,m-h,m+h])
    return out

if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,indent=1))
