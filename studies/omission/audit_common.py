"""Recompute third experiment wins and menu effects without any learned weights."""
from .recount import D, paired, replay, two, audit_states
import numpy as np
from pathlib import Path
import json, gzip, sys

def verify(path):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cfg=json.loads((D/'common_lock.json').read_bytes())
    n=9
    m=cfg['states']
    ix=np.arange(m)
    arms=('local','product','unrestricted')
    rows={a:[] for a in arms}
    assert len(list(path.glob('*.json.gz')))==len(cfg['seeds'])*3
    for s in cfg['seeds']:
        seed=s+10000*n
        obs=audit_states(n,m,seed+7001)
        q=np.array([two(b,n) for b in obs])
        for a in arms:
            r=json.loads(gzip.decompress((path/f'{s}_{n}_{a}.json.gz').read_bytes()))
            assert (r['seed'],r['arm'],r['n'])==(seed,a,n)
            assert r['steps']>0 and cfg['seconds']-cfg['reserve']['9'][a]<=r['fit']<r['cpu']
            replay(r['moves'],r['rewards'],seed,n,cfg['pairs'])
            r['vs']=(1+np.array(r['rewards']).reshape(3,-1).mean(1))/2
            assert abs(r['vs'].mean()-r['score'])<1.e-12
            sel=np.asarray(r['choices'])
            assert sel.shape==(m,) and sel.min()>=0 and sel.max()<n*n
            v=q[ix,sel]
            assert v.min()>=-1 and (q.max(1)-v).sum()==r['loss']
            r['regret']=r['loss']/m
            if a=='unrestricted':
                assert r['loss']==0 and r['proposal'] is None and r['old'] is None
            else:
                p=np.asarray(r['proposal'])
                if a=='local':
                    old=p[:,:2]
                    key=r['old']
                def evaluate(P,S):
                    assert P.shape==(m,3) and P.min()>=0 and P.max()<n*n
                    assert np.array_equal(P[:,:2],old) and key==r['old']
                    assert (np.diff(np.sort(P,axis=1),axis=1)>0).all()
                    assert not obs[ix[:,None],P].any()
                    assert (P==S[:,None]).any(1).all()
                    assert np.array_equal(q[ix,S],q[ix[:,None],P].max(1))
                    return q[ix,S]-q[ix[:,None],old].max(1)
                g=evaluate(p,sel)
                assert g.sum()==r['audit']['gain']
                r['gain']=g.mean()
                if a=='product':
                    z=r['audit']
                    alt=np.array(z['alt'])
                    d=evaluate(alt,np.array(z['other']))
                    assert d.sum()==z['permuted_gain']
                    assert z['changed']==(p[:,2]!=alt[:,2]).sum()
                    r['disturbed']=d.mean()
                    r['changed']=z['changed']/m
            rows[a].append(r)
    def get(a,k):
        return np.array([r[k] for r in rows[a]])
    ratios={}
    results={}
    for a in arms:
        keys=['params','score','vs','regret','steps','cpu','wall','fit','diag']
        if a!='unrestricted':
            keys+=['gain']
        if a=='product':
            keys+=['disturbed','changed']
        results[a]={k:get(a,k).mean(0).tolist() for k in keys}
    for clock in ('cpu','wall'):
        v=np.array([np.quantile(get(a,clock),[.5,.9]) for a in arms])
        ratios[clock]=(v.max(0)/v.min(0)).tolist()
    ok={k:v[0]<=cfg['median_ratio'] and v[1]<=cfg['p90_ratio'] for k,v in ratios.items()}
    misses=sum(int((get(a,'cpu')>cfg['cpu_cap']).sum()) for a in arms)
    ok['cpu'] &= not misses
    effects={a+'_'+k:paired(get('product',k)-get(a,k)) for a,k in
             [('local','gain'),('local','score'),('unrestricted','score')]}
    return dict(sizes=results,ratios=ratios,misses=misses,eligible=ok,delta=effects,
                passed=all(ok.values()) and all(v[1]>0 for v in effects.values()),
                games=18*cfg['pairs']*len(cfg['seeds']),positions=m*len(cfg['seeds']))

if __name__=='__main__':
    print(json.dumps(verify(Path(sys.argv[1]) if len(sys.argv)>1 else D/'common_runs'),indent=2,allow_nan=False))
