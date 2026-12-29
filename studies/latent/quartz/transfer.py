"""One observed nomination per eligible archived position. Requires NumPy."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'context'/'games'))
import quartz_roles as qr

FROZEN = 'ebdfedc44294812367ec77ad6d2825a4da1fd2ada2c60d6391ba5d449ae40dc5'
MODES = ('stay','always','mean','pc','full','relative_pc','relative_full')


def inputs(public, first):
    a,b,c = public.w[:3]
    z = min(first,a)
    return (a,b,c,z), z < b


def design(x, relative):
    return x - x.mean(axis=1,keepdims=True) if relative else x


def fit(records):
    assert all(not r.reference for r in records)
    rows = []
    for r in records:
        v,active = inputs(r.public, r.nominee[0])
        if active:
            rows.append((v,min(v[1],r.nominee[1])-v[3]))
    assert len(rows) > 4
    x = np.array([v for v,g in rows],dtype=float)
    gain = np.array([g for v,g in rows],dtype=float)
    m = gain.mean()
    models = {'mean':(np.zeros(4),np.zeros(4),m)}
    variation = {}
    for relative,prefix in ((False,''),(True,'relative_')):
        z = design(x,relative)
        center = z.mean(axis=0)
        z = z - center
        scale = np.sqrt(np.sum(z*z)/len(z))
        assert scale>0
        z = z/scale
        _,s,v = np.linalg.svd(z,full_matrices=False)
        assert s[0] > s[1]
        variation[prefix+'pc'] = float(s[0]**2/(s@s))
        for label,basis in [('pc',v[:1].T),('full',np.eye(4))]:
            t = z@basis
            coef = np.linalg.solve(t.T@t+np.eye(t.shape[1]), t.T@(gain-m))
            slope = basis@coef/scale
            models[prefix+label]=(center,slope,m)
            # Independent SVD ridge calculation in retained coordinates.
            u,d,w = np.linalg.svd(t,full_matrices=False)
            alt = w.T @ ((d/(1+d*d))*(u.T@(gain-m)))
            assert np.allclose(alt,coef,rtol=1e-9,atol=1e-12)
    return models,variation,len(rows)


def decide(public,read,models):
    # No second nominee, full minimum, fold ID or game identity here.
    v,active = inputs(public,read())
    action = dict(stay=False,always=active)
    shifted = dict(action)
    for key,(mean,bias,c) in models.items():
        d = design(np.asarray([v],dtype=float),key.startswith('relative_'))[0]
        action[key] = bool(active and (d-mean)@bias+c>0)
        shifted_d = design(np.asarray([v],dtype=float)+.25,key.startswith('relative_'))[0]
        shifted[key] = bool(active and (shifted_d-mean)@bias+c>0)
    return action,shifted


def tally(train, test):
    models,variance,n = fit(train)
    calls = []
    locked = []
    for i,r in enumerate(test):
        def pay():
            assert len(calls) == i
            calls.append(i)
            return r.nominee[0]
        locked.append(decide(r.public,pay,models))
    assert calls == list(range(len(test)))
    stats = {}
    for key in MODES:
        used = flip = pos = neg = failures = 0
        proxy = full = correction = 0.
        for (act,sh),r in zip(locked,test):
            assert act['always']==(r.winner(1)==1)
            flip += int(act[key]!=sh[key])
            if not act[key]:
                continue
            assert act['always']
            used += 1
            z,y = [min(v,w) for v,w in zip(r.nominee,r.public.w)]
            a,b = r.reference[:2]
            assert a <= z and b <= y
            proxy += y-z
            full += b-a
            correction += (z-a)-(y-b)
            pos += int(b>a)
            neg += int(b<a)
            failures += int(y>z and b<a)
        assert abs(full-proxy-correction)<1.e-10
        stats[key]=dict(accept=used,offset_flip=flip,plus=pos,minus=neg,
                        reversal=failures,proxy=proxy,full=full,tail=correction)
    return dict(n=len(test), fit=n, pc_fraction=variance, scores=stats)


def main(path):
    assert hashlib.sha256(Path(__file__).with_name('THEORY.md').read_bytes()).hexdigest()==FROZEN
    train,test,details=qr.load(path/'tools')
    old=json.loads((ROOT/'bridge'/'games'/'reversals.json').read_text())
    assert old['details']==details
    out=dict(theory=FROZEN,quartz=qr.QUARTZ,details=details,results={})
    for src in ('g15','o8'):
        for dst in ('g15','o8'):
            folds=[]
            for s in qr.SEEDS:
                train_rows=[r for j in qr.SEEDS if j!=s for r in train[src,j]]
                row=tally(train_rows,test[dst,s])
                folds.append(dict(seed=s,**row))
            totals={}
            for key in MODES:
                stats=[f['scores'][key] for f in folds]
                total={k:sum(t[k] for t in stats) for k in stats[0]}
                paired=[t['full']-f['scores']['always']['full'] for t,f in zip(stats,folds)]
                total.update(vs_always=sum(paired),won=sum(d>0 for d in paired),
                             lost=sum(d<0 for d in paired))
                totals[key]=total
            for k in ('full','proxy'):
                assert abs(old[dst]['total']['split'][k]-totals['always'][k])<1.e-10
            assert sum(r['n'] for r in folds)==details[dst]['test_retained']
            fractions={k:[min(f['pc_fraction'][k] for f in folds),
                          max(f['pc_fraction'][k] for f in folds)]
                         for k in ('pc','relative_pc')}
            out['results'][src+'-'+dst]=dict(folds=folds,totals=totals,variance=fractions)
    print(json.dumps(out,sort_keys=True,indent=1,allow_nan=False))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions for data validation.')
    main(Path(sys.argv[1]))
