"""Score trajectories. Only the six independently drawn worlds enter interval widths."""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT=Path(__file__).parent
W=range(81100,81106)
METHODS=['always','never','recent','adaptive']
READERS=['generic','projected','compressed']
PANELS=['steady','zero','reverse','brief','mixed']

def rows(p):
    return list(map(json.loads,p.read_text().splitlines()))

def interval(values):
    v=mean(values)
    z=2.5705818366*stdev(values)/len(values)**.5
    return [round(x,5) for x in (v,v-z,v+z)]

def report():
    r=rows(ROOT/'rows.jsonl')
    data={(x['seed'],x['reader'],x['panel'],x['mode']):x for x in r}
    assert len(data)==len(r)==360
    f=ROOT.parent/'fit'
    fits=[x for x in rows(f/'rows.jsonl') if x['budget']=='timed' and x['kind']!='dense']
    times={(a['seed'],a['kind']):a for a in fits}
    times.update({(a['seed'],'compressed'):dict(**a,fit=a['train']) for a in rows(f/'control.jsonl') if a['compressed']})
    out={}
    for k in READERS:
        out[k]={'training':list(map(sum,zip(*(times[s,k]['fit'] for s in W))))}
        for p in PANELS:
            block=16 if p=='brief' else 256
            n=(640+block)*64
            dst=out[k][p]={}
            for m in METHODS:
                v=[data[s,k,p,m] for s in W]
                for s,x in zip(W,v):
                    assert x['weight']==times[s,k]['digest']
                    base=data[s,k,'steady',m]
                    assert x['first']==base['first']
                    if p=='mixed':
                        assert x['high']['trace']==base['high']['trace']
                    if m=='never':
                        assert x['trace']==data[s,'generic',p,m]['trace']
                    if m in ('always','never'):
                        assert x['calls']==n*(m=='always')
                    assert x['total']==n and 0<=x['hits']<=n
                    assert x['calls']==sum(sum(x[g]['calls']) for g in ('low','high'))
                def rate(key):
                    return mean(x[key] for x in v)*100/n
                g=['low'] if p=='mixed' else ['low','high']
                def delays(key):
                    tot,miss,wait=map(sum,zip(*(x[h][key] for x in v for h in g)))
                    return [tot,miss,wait/tot if tot else None]
                z=dst[m]=dict(acc=rate('hits'),paid=rate('calls'),
                    net5=rate('hits')-.05*rate('calls'),
                    cpu_wall=list(map(sum,zip(*(x['times'] for x in v)))),
                    early=sum(x['early'] for x in v),ever=sum(x['ever'] for x in v))
                if m not in ('always','never') and p!='steady':
                    z.update(off=delays('off'),back=delays('back'))
                    z['changed_use']=sum(x[h]['calls'][1] for x in v for h in g)*100/(32*len(g)*6*block)
                    if p=='mixed':
                        z['unaffected_use']=sum(x['high']['calls'][1] for x in v)*100/(32*6*block)
            for m in METHODS[:3]:
                dst['vs_'+m]=interval([100*(x['hits']-data[s,k,p,m]['hits'])/n for s,x in zip(W,v)])
            dst['vs_mixture']=interval([100*(x['hits']-x['calls']/n*data[s,k,p,'always']['hits']
                -(1-x['calls']/n)*data[s,k,p,'never']['hits'])/n for s,x in zip(W,v)])
            z=dst['adaptive']
            z['price_parity_always']=(dst['always']['acc']-z['acc'])/(100-z['paid']) if z['paid']<100 else None
            z['price_parity_cheap']=(z['acc']-dst['never']['acc'])/z['paid'] if z['paid'] else None
    return out

if __name__=='__main__':
    assert __debug__
    print(json.dumps(report(),indent=1,allow_nan=False))
