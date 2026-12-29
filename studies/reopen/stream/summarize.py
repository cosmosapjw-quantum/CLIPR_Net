from pathlib import Path
import json
import numpy as np

def load(phase):
    d={}
    for line in open(phase+'.jsonl'):
        r=json.loads(line)
        d.setdefault(r['arm'],[]).append(r)
    second=phase.startswith("second-")
    start=49670 if second else 38171
    assert len(d)==(6 if second else 10) and all([j['seed'] for j in r]==list(range(start,start+8)) for r in d.values())
    if phase=="second-fixed":
        for learner in ['neural','direct']:
            for a,b in zip(d[learner+'mix'],d[learner+'11']):
                assert a['cfg']==b['cfg']
                for k,m in a['metrics'].items():
                    ref=b['metrics'][k]
                    assert m['hits']-ref['hits']==m['net']
                    assert m['local']-ref['local']==m['localnet']
                    assert all(m[j]==ref[j] for j in ('matched','switched','found','role','back'))
    return d

def aggregate(phase):
    d=load(phase)
    totals={}
    for a,rows in d.items():
        t=totals[a]={}
        t['total']=np.sum([r['total'] for r in rows],0).tolist()
        t['train']=np.sum([r['train'] for r in rows],0).tolist()
        t['steps']=np.sum([r['steps'] for r in rows],0).tolist()
        t['online']=np.sum([np.median(r['online'],0) for r in rows],0).tolist()
        for name in rows[0]['metrics']:
            s=t[name]={k:sum(r['metrics'][name][k] for r in rows) for k in rows[0]['metrics'][name]}
            s['acc']=100*s['local']/s['area']
            s['all']=100*s['hits']/(192*1280)
            s['coverage']=100*s['matched']/s['area']
            s['postacc']=100*s['tail']/s['post']
        t['pooled']=np.mean([t[k]['all'] for k in rows[0]['metrics']])
    draws=np.random.default_rng(19932).integers(8,size=(20000,8))
    def paired(a,b,k,f):
        def counts(x):
            r=d[x]
            if f=='pooled':
                return np.array([sum(i['hits'] for i in s['metrics'].values()) for s in r]),np.full(8,24*1280*9)
            u=[s['metrics'][k] for s in r]
            return np.array([v[f] for v in u]),np.array([v['area'] if f in ['local','matched'] else 24 for v in u])
        x,n=counts(a)
        y,m=counts(b)
        assert (n==m).all()
        v=100*(x-y)
        return [v.sum()/n.sum(),*np.quantile(v[draws].sum(1)/n[draws].sum(1),[.025,.975])]
    contrast={a+'-'+b:{f:paired(a,b,'w64',f) for f in ['found','matched','local','pooled']} for a,b in ([('neuralmix','directmix'),('neuralmix','neural11'),('directmix','direct11'),('neuralmix','neural8'),('neural11','neural8')] if phase.startswith('second-') else [
      ('neural','direct'),('fast','direct5'),('fast','slow'),('neural','slow'),('neural','local'),
      ('fast','neural'),('attention','direct'),('neural','anchor')])}
    return dict(arms=totals,contrasts=contrast)

if __name__=='__main__':
    x={p:aggregate(p) for p in ('timed','fixed','second-timed','second-fixed')}
    print(json.dumps(x,indent=2))
