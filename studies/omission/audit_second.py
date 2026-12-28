"""Verify independent second-stage rankings and paired budget comparisons."""
from .recount import D, paired, replay, two, audit_states
import numpy as np
import json,gzip
from pathlib import Path
import sys

def verify(path):
    if not __debug__:raise RuntimeError("Do not disable assertions")
    lock=json.loads((D/'second_lock.json').read_bytes())
    arms=('local','product','unrestricted')
    m=lock['states']
    ps=lock['pairs']
    assert len(list(path.glob('*.json.gz')))==len(lock['seeds'])*6
    cells={}
    for n in (5,7):
        for a in arms:cells[n,a]=[]
        for s in lock['seeds']:
            seed=s+10000*n
            obs=audit_states(n,m,seed+7001)
            q=np.array([two(b,n) for b in obs])
            for a in arms:
                with gzip.open(path/f'{s}_{n}_{a}.json.gz') as f:r=json.load(f)
                assert (n,seed,a)==(r['n'],r['seed'],r['arm'])
                assert 0<r['fit']<r['cpu'] and r['fit']>=lock['seconds']-lock['reserve'][str(n)][a] and r['steps']>0
                replay(r['moves'],r['rewards'],seed,n,ps)
                r['vs']=(1+np.array(r['rewards']).reshape(3,-1).mean(1))/2
                assert abs(r['vs'].mean()-r['score'])<1.e-12
                sel=np.array(r['choices'])
                assert len(sel)==m and 0<=min(sel) and max(sel)<n*n
                chosen=q[np.arange(m),sel]
                assert (chosen>=-1).all() and r['loss']==(q.max(1)-chosen).sum()
                if a=='unrestricted':
                    assert not r['loss'] and r['proposal'] is None and r["old"] is None
                else:
                    p=np.array(r['proposal'])
                    assert p.shape==(m,3) and (np.diff(np.sort(p,axis=1),axis=1)>0).all()
                    assert p.min()>=0 and p.max()<n*n and not obs[np.arange(m)[:,None],p].any()
                    assert (sel[:,None]==p).any(1).all()
                    assert np.array_equal(chosen,q[np.arange(m)[:,None],p].max(1))
                    if a=='local': init=p[:,:2];ck=r['old']
                    assert np.array_equal(init,p[:,:2]) and r['old']==ck
                    old=q[np.arange(m)[:,None],init].max(1)
                    assert (chosen-old).sum()==r['audit']['gain']
                    r['gain']=(chosen-old).mean()
                    r['extra']=(sel==p[:,2]).mean()
                    if a=='product':
                        r['broken']=r['audit']['permuted_gain']/m
                r['regret']=r['loss']/m
                cells[n,a].append(r)
    def get(n,a,k):return np.array([x[k] for x in cells[n,a]])
    def delta(a,k):
        return paired(np.mean([get(n,'product',k)-get(n,a,k) for n in (5,7)],0))
    results={}
    ratios={}
    for n in (5,7):
        results[str(n)]={}
        for a in arms:
            keys=['wall','cpu','fit','diag','steps','params','score','vs','regret']
            if a!='unrestricted': keys+=['gain','extra']
            if a=='product': keys+=['broken']
            results[str(n)][a]={k:get(n,a,k).mean(0).tolist() for k in keys}
        ratios[str(n)]={}
        for k in ('cpu','wall'):
            v=np.array([np.quantile(get(n,a,k),[.5,.9]) for a in arms])
            ratios[str(n)][k]=(v.max(0)/v.min(0)).tolist()
    misses=sum(x['cpu']>lock['cpu_cap'] for rs in cells.values() for x in rs)
    ok={k:all(v[k][0]<=lock['median_ratio'] and v[k][1]<=lock['p90_ratio'] for v in ratios.values()) for k in ['cpu','wall']}
    ok['cpu'] &= misses==0
    effects={'vs_local_score':delta('local','score'),'vs_local_gain':delta('local','gain'),
             'vs_unrestricted_score':delta('unrestricted','score')}
    return dict(sizes=results,ratios=ratios,misses=misses,eligible=ok,delta=effects,
                games=len(lock['seeds'])*36*ps,positions=len(lock['seeds'])*2*m,
                passed=bool(ok['cpu'] and all(v[1]>0 for v in effects.values())))

if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else D/'second_runs'),indent=2,allow_nan=False))
