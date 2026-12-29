"""Summarize at the world level."""
from pathlib import Path
from statistics import mean,stdev
import json

def paired(x):
    m=mean(x)
    h=stdev(x)*2.5705818356/6**.5
    return [round(a,5) for a in (m,m-h,m+h)]

def report():
    rows=list(map(json.loads,Path(__file__).with_name('rows.jsonl').read_text().splitlines()))
    assert len(rows)==72
    result={}
    for phase in ('fixed','timed'):
        stats=result[phase]={}
        scores={}
        for k in ('direct','se','attention','both','raw','moment'):
            r=sorted([v for v in rows if v['phase']==phase and v['kind']==k],key=lambda v:v['seed'])
            assert [v['seed'] for v in r]==list(range(15100,15106))
            if phase=='fixed':assert all(v['steps']==256 for v in r)
            a=stats[k]=dict(cpu=sum(v['times'][0] for v in r),wall=sum(v['times'][1] for v in r),
                          batches=sum(v['steps'] for v in r),segments=[v['regions'] for v in r])
            for key in ['mass','support','hd','hits','agreement','flat_attention','flat_se','max','least']:
                if key in r[0]:
                    a[key]=mean(v[key] for v in r)*(1 if key in ('mass','support','hd') else 100/8192)
            scores[k]=[v['hits']*100/8192 for v in r]
            if k!='direct':
                a['vs_direct']=paired([x-y for x,y in zip(scores[k],scores['direct'])])
        for k,b in [('attention','se'),('se','attention')]:
            stats[k+'_effect']=paired([(x+y-u-v)/2 for x,y,u,v in zip(scores[k],scores['both'],scores[b],scores['direct'])])
    return result

if __name__=='__main__':
    print(json.dumps(report(),indent=1,allow_nan=False))
