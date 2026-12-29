"""Small independent checks. Optional audit of the archived JSON."""
from itertools import product,combinations_with_replacement
import json
import sys
from pathlib import Path
import numpy as np
import transfer as tr


def run():
    levels=(-1.,-.5,0.,.5,1.)
    rows=[]
    for (c,b,a),(r,t) in product(combinations_with_replacement(levels,3), product(levels,repeat=2)):
        p=tr.qr.Visible((),(a,b,c),(0,1,2))
        rows.append(tr.qr.Record(p,(r,t),()))
    models,_,n=tr.fit(rows)
    hits=0
    active=0
    by_info={}
    # Group all rows by allowed observations. Vary the hidden nominee.
    for rec in rows:
        first,second=rec.nominee
        a,b,c=rec.public.w
        track=[]
        def read():
            track.append(1)
            return first
        act,other=tr.decide(rec.public,read,models)
        assert len(track)==1
        key=a,b,c,first
        assert by_info.setdefault(key,act)==act
        assert act['always']==(max((min(a,first),b,c))>min(a,first))
        assert not act['stay']
        for method in ('relative_pc','relative_full'):
            assert act[method]==other[method]
        active+=int(act['always'])
        hits+=1
    assert n==active
    # A different calculation of ridge coefficients by the augmented least squares system.
    examples=[r for r in rows if r.winner(1)==1]
    X=np.asarray([r.public.w+(min(r.nominee[0],r.public.w[0]),) for r in examples])
    y=np.asarray([min(r.nominee[1],r.public.w[1])-v[3] for r,v in zip(examples,X)])
    for relative in (True,False):
        z=X.copy()
        if relative:
            z=z@ (np.eye(4)-np.ones((4,4))/4)
        z=z-z.mean(axis=0)
        scale=np.linalg.norm(z)/np.sqrt(len(z))
        z=z/scale
        eig,U=np.linalg.eigh(z.T@z)
        for m,W in [('pc',U[:,-1:]),('full',np.eye(4))]:
            A=z@W
            sol=np.linalg.lstsq(np.vstack((A,np.eye(A.shape[1]))),np.r_[y-y.mean(),np.zeros(A.shape[1])],rcond=None)[0]
            _,coef,c=models[('relative_' if relative else '')+m]
            assert np.allclose(z@coef*scale+c,A@sol+y.mean(),atol=1.e-11,rtol=0.)
    print('Synthetic cases',hits,'observational classes',len(by_info),'eligible',n)


def audit(d):
    assert tr.FROZEN==d['theory']
    prior=json.loads((tr.ROOT/'bridge'/'games'/'reversals.json').read_text())
    for k,r in d['results'].items():
        src,dst=k.split('-')
        assert [f['seed'] for f in r['folds']]==list(tr.qr.SEEDS)
        for f,old in zip(r['folds'],prior[src]['folds']):
            assert f['fit']==old['train_switched']
        for method in tr.MODES:
            t=r['totals'][method]
            for name in ('accept','plus','minus','proxy','full','tail','reversal','offset_flip'):
                assert abs(t[name]-sum(x['scores'][method][name] for x in r['folds']))<1.e-10
            assert abs(t['full']-t['proxy']-t['tail'])<1.e-10
            assert t['plus']+t['minus']<=t['accept']<=r['totals']['always']['accept']
            if method.startswith('relative_'):
                assert t['offset_flip']==0
        assert r['totals']['stay']['accept']==0
        assert abs(r['totals']['always']['full']-prior[dst]['total']['split']['full'])<1.e-10
        assert r['totals']['always']['accept']==prior[dst]['total']['split']['new']
    print('Archive checks',len(d['results']),'experiments')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
    if len(sys.argv)>1:
        audit(json.loads(Path(sys.argv[1]).read_text()))
