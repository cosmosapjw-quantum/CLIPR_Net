"""World-paired effects, measured time, calls and separately replayed state delays."""
from pathlib import Path
from statistics import mean,stdev
import json,sys
ROOT=Path(__file__).parent
W=range(46100,46106)
def keyed(path):
    rows=list(map(json.loads,(ROOT/path).read_text().splitlines()))
    d={(v['kind'],v['mode'],v['seed']):v for v in rows}
    assert len(rows)==len(d)==102
    return d

def ci(d):
    x=mean(d)
    h=2.5705818366*stdev(d)/6**.5
    return [round(v,6) for v in (x,x-h,x+h)]

def report(full=True):
    trials=keyed('runs.jsonl')
    times=keyed('latency.jsonl') if full else None
    out={}
    for k in ('direct','se','both','moment'):
        for m in (['always','passive','probe','orient']+(['pooled'] if k=='moment' else [])):
            arm=out[k+'_'+m]={}
            r=[trials[k,m,s] for s in W]
            cpu,wall=map(sum,zip(*(x['total'] for x in r)))
            arm.update(cpu=cpu,wall=wall,matched=abs(cpu/9.9-1)<=.02,
                       fit=sum(x['fit'][0] for x in r),cells=[x['cells'] for x in r],
                       batches=sum(x['steps'] for x in r))
            for p in ('stable','reverse','brief','partial'):
                records=[x['results'][p] for x in r]
                n=48*(480 if p=='brief' else 784)
                for entry in records:
                    size,pay,thin,suspended,hit=entry['total']
                    assert size==n and 0<=hit<=size and pay+thin<=size
                    if m in ('always','orient'):assert pay==n
                    if m in ('passive','pooled'):assert pay+thin==n
                    if m in ('always','orient','probe'):assert thin==0
                a=arm[p]=dict(online=sum(x['times'][p][0] for x in r))
                for key in ('total','inside','outside','ret'):
                    size,pay,thin,suspended,hit=map(sum,zip(*(v[key] for v in records)))
                    if not size:continue
                    a[key]=dict(n=size,accuracy=100*hit/size,paid=100*pay/size,thin=100*thin/size,off=100*suspended/size)
                for ref in ('always','probe','orient'):
                    a['vs_'+ref]=ci([(x['total'][-1]-trials[k,ref,s]['results'][p]['total'][-1])*100/n
                                     for s,x in zip(W,records)])
                if m=='passive':
                    a['vs_moment']=ci([(x['total'][-1]-trials['moment',m,s]['results'][p]['total'][-1])*100/n
                                     for s,x in zip(W,records)])
                if times:
                    if p=='stable':
                        a['ever_at_anchor']=sum(times[k,m,s][p]['ever'] for s in W)
                    else:
                        for key in ('off','back'):
                            count,miss,wait=map(sum,zip(*(times[k,m,s][p][key] for s in W)))
                            a[key]=[count,miss,wait/count if count else None]
    return out

if __name__=='__main__':
    print(json.dumps(report('--preliminary' not in sys.argv),indent=1,allow_nan=False))
