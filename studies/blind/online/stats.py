"""Independent aggregate fields for the secondary shift study."""
from pathlib import Path
import json
from audit import ci

def report():
    W=range(64100,64106)
    tab=list(map(json.loads,Path(__file__).with_name('stress.jsonl').read_text().splitlines()))
    rows={(r['kind'],r['mode'],r['seed']):r for r in tab}
    assert len(rows)==len(tab)==72
    out={}
    for k in ['moment','se']:
        for m in ['always','orient','passive','thirds','loss','fine_loss']:
            v=[rows[k,m,s] for s in W]
            cpu,wall=map(sum,zip(*(r['total'] for r in v)))
            z=out[k+'_'+m]=dict(cpu=cpu,wall=wall,ok=abs(cpu/7.2-1)<=.02,steps=sum(r['steps'] for r in v))
            for p in ['rewire','part','steady']:
                q=z[p]={}
                for key in ['total','inside','outside']:
                    n,pay,thin,off,hit=map(sum,zip(*(r['results'][p][key] for r in v)))
                    if n:
                        q[key]=[round(x*100/n,6) for x in (hit,pay,thin,off)]
                for ref in ['always','orient','passive']:
                    q['vs_'+ref]=ci([100*(r['results'][p]['total'][-1]-rows[k,ref,s]['results'][p]['total'][-1])/(784*48)
                                     for s,r in zip(W,v)])
    return out

if __name__=='__main__':
    print(json.dumps(report(),indent=1))
