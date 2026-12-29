"""Unit of replication is a newly sampled world, not a tick."""
import json
from statistics import mean, stdev, median
from pathlib import Path
from math import sqrt

def ci(x):
    assert len(x)==8
    d=2.364624252*stdev(x)/sqrt(len(x))
    a=mean(x)
    return [round(y,6) for y in (a,a-d,a+d)]
def panel(filename):
    rows=list(map(json.loads,Path(filename).read_text().splitlines()))
    assert len(rows)==160
    fixed='fixed' in filename
    trace={}
    scores={}
    for row in rows:
        key=row['kind']+'.'+row['mode']
        assert row['phase']==('fixed' if fixed else 'timed')
        z=trace.setdefault(key,{})
        assert row['seed'] not in z
        t=row['metrics']
        assert len(t)==5 and len(row['online'])==(5 if fixed else 1)
        weak=t['weak']
        a=dict(accuracy=sum(s['hits'] for s in t.values())*100/(4096*24*5),
               corrected=weak['matched']*100/weak['area'],visited=weak['approved']*100/24,
               wait=weak['recovery']/24,retire=weak['retire_delay']/24,
               steadyoff=t['steady']['suspended']*100/(4096*24),cpu=row['total'][0],wall=row['total'][1],
               cpu_ms=median(d[0] for d in row['online'])*1000,
               wall_ms=median(d[1] for d in row['online'])*1000,steps=row['steps'],regions=row['regions'])
        for k,s in t.items():
            a[k]=s['hits']*100/(4096*24)
            a[k+'_area']=s['local']*100/s['area']
            a[k+'_graph']=s['matched']*100/s['area']
        z[row['seed']]=a
    assert len(trace)==20
    if fixed:
        for kind in ('moment','both'):
            for w in range(27861,27869):
                assert len({r['model'] for r in rows if r['kind']==kind and r['seed']==w})==1
    for key,z in sorted(trace.items()):
        assert sorted(z)==list(range(27861,27869))
        scores[key]={a:round((sum if a in ('cpu','wall','steps') else mean)(v[a] for v in z.values()),6)
            for a in next(iter(z.values()))}
    paired={}
    for k in trace:
        if not k.endswith(('.select','.info','.full','.rolling')):continue
        for j in trace:
            if k==j or not (k.split('.')[0]==j.split('.')[0] or j.startswith('moment.')):continue
            paired[k+'-'+j]={a:ci([trace[k][w][a]-trace[j][w][a] for w in trace[k]]) for a in
                   ('accuracy','weak','weak_area','major','flip','short','steady','corrected','visited','wait','retire','cpu_ms','wall_ms')}
    return {'means':scores,'paired':paired}

if __name__=='__main__':
    result={x:panel(x+'.jsonl') for x in ['timed','fixed']}
    for x,p in result.items():
        print(x,'mean accuracy, weak, signed coverage, ever correct, steady suspended, ms CPU / wall, s all CPU/wall')
        for k,r in p['means'].items():
            print(k,*[round(r[z],3) for z in ('accuracy','weak','corrected','visited','steadyoff','cpu_ms','wall_ms','cpu','wall')])
    secs=[r['cpu'] for r in result['timed']['means'].values()]
    result['spread']=max(secs)/min(secs)-1
    result['matched']=result['spread']<=.03
    print(json.dumps({k:result[k] for k in ('spread','matched')}))
    Path('summary.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=1)+'\n')
