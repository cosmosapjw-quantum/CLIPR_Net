"""Constrained vs empirical calibration, time traces and independent gate checks."""
import json
import itertools
from audit import BASE, summary, diff


def check():
    raw = []
    for key,start,name in [('rows',64100,'summary'),('confirm',74400,'confirm')]:
        raw = [json.loads(s) for s in (BASE/(key+'.jsonl')).read_text().splitlines()]
        assert len(raw)==18
        assert summary(raw,start)==json.loads((BASE/(name+'.json')).read_text())
        for r in raw:
            if r['model']=='transport':
                assert r['coefficients'][0]<=-1.
            if r['model']!='analytic':
                assert r['train_reads'][2]==r['updates']*48*24
    out={}
    for label in ('direct','transport'):
        g=[r for r in raw if r['model']==label]
        risk=extra=0
        for r in g:
            rates=r['rates']
            oldp=r['error']
            assert 0<=oldp<=.5
            # Independently integrate over the 4^3 publicly visible states.
            for state in itertools.product(range(4),repeat=3):
                def choose(table):
                    options=[]
                    for a in itertools.product(range(3),repeat=3):
                        if sum(a)>2:
                            continue
                        score=sum(w*(table[t][s]-table[t][0]) for w,t,s in zip((4,8,12),state,a))
                        options.append((-score,sum(a),a))
                    return min(options)[-1]
                exact=[[.5,.75,.75],[.75,.75,27/32],[1]*3,[1]*3]
                assert choose(rates)==choose(exact)
        unrestricted=[r['unrestricted'] for r in g]
        chosen=[r['primary'] for r in g]
        out[label]=dict(accuracy_change=diff(chosen,unrestricted),
                        reads=[sum(z[2] for z in panel) for panel in [unrestricted,chosen]],
                        correct=[sum(z[0] for z in panel) for panel in [unrestricted,chosen]],
                        updates=[r['updates'] for r in g])
    z=json.loads((BASE/'gate.json').read_text())
    out['paths']={k:list(map(sum,zip(*t))) for k,t in z.items()}
    out['vs_largest']=diff(*([[r[0],98304] for r in z[k]] for k in ('selected','largest')))
    return out


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(check(),indent=2,sort_keys=True))
