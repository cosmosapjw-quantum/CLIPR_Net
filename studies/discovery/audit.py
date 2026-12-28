"""Aggregate from per-task results and check the equality of each paired decision."""
from pathlib import Path
import json
from statistics import median
import math

root = Path(__file__).parent

def load(x):
    return json.loads((root/x).read_text())


def table(name, second):
    d=load(name)
    out={}
    for k in (512,4096,16384):
        f=[x for x in d["fixed"] if x["K"]==k]
        assert len(f)==32
        pair={}
        for x in f:
            assert x['discovery_reads']==2*960*(k//4)
            assert x['exposures']==960 and x['score']==x['wins']/512
            assert x['compared']<=k*k and x['fallback']==0
            assert x['accepted']==(x['prediction'] is not None and x['confirmed']>=30)
            if x['method']==second:
                assert x['compared']==k*k
            pair.setdefault(x['seed'],{})[x['method']]=x
        assert len(pair)==16
        for a in pair.values():
            for key in ['prediction','confirmed','wins','found','oriented','accepted','later_reads']:
                assert a['bands'][key]==a[second][key]
        t=[x for x in d['timed'] if x['K']==k]
        assert len(t)==4
        for rep in (0,1):
            l,r=[x for x in t if x['rep']==rep]
            if 'first' in l:
                n=min(len(l['first']),len(r['first']))
                assert n and l['first'][:n]==r['first'][:n]
        rows={}
        for method in ('bands',second):
            a=[x for x in f if x['method']==method]
            b=[x for x in t if x['method']==method]
            assert len(a)==16 and len(b)==2
            totals={name:sum(x[name] for x in b) for name in ['done','correct','wins','accepted']}
            rows[method]=dict(
                median_ms=[round(median(x['cpu_wall'][j] for x in a)*1000,5) for j in (0,1)],
                compared=sum(x['compared'] for x in a),wins=sum(x['wins'] for x in a),
                accepted=sum(x['accepted'] for x in a),throughput=totals,
                clock=[sum(x['cpu_wall'][j] for x in b) for j in (0,1)],
                overrun=max(max(x['cpu_wall'])-d['budget'] for x in b))
        rows['matched_ratios']=[max(v)/min(v) for v in zip(rows['bands']['clock'],rows[second]['clock'])]
        rows['both_within_5pct']=max(rows['matched_ratios'])<=1.05
        rows['faster_pairs']=sum(a['bands']['cpu_wall'][1]<a[second]['cpu_wall'][1] for a in pair.values())
        out[k]=rows
    return out


if __name__=='__main__':
    assert __debug__
    p=load('trials.json')['clean']
    n=p['n']
    z=1.95996398454
    a=p['found']/n
    half=z*math.sqrt(a*(1-a)/n+z*z/(4*n*n))
    p['wilson95']=[(a+z*z/(2*n)+v*half)/(1+z*z/n) for v in [-1,1]]
    print(json.dumps(dict(clean=p,initial=table('trials.json','dense'),
                          revised=table('tiled.json','tiled')),indent=1))
