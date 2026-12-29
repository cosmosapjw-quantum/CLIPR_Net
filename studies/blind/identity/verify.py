"""Separate scalar integration over context and every object assignment."""
from bisect import bisect_right
from itertools import combinations, product
from pathlib import Path
import hashlib
import json
import numpy as np
from reference import fit, release, pair_features

HOME=Path(__file__).resolve().parent
EDGES=list(combinations(range(8),2))
VALUES=list(product((-1,1),repeat=8))


def integrated(row, level):
    points=sorted(set([-1.,1.]+row["cuts"]+level["cuts"]))
    answer=signs=graphs=mass=0.
    for lo,hi in zip(points,points[1:]):
        z=(lo+hi)*.5
        t=bisect_right(row["cuts"],z)
        active=level["refit_profile"][bisect_right(level["cuts"],z)]
        weights=dict(zip(row["support"][t],row["weights"][t]))
        m=(hi-lo)*.5
        mass+=m
        graphs+=m*all(weights.get(k,0)==v for k,v in enumerate(active))
        for x in VALUES:
            def edge(k):
                i,j=EDGES[k]
                return x[i]*x[j]
            votes=[w*edge(k) for k,w in weights.items()]
            true=sorted(votes)[1]
            score=sum(w*edge(k) for k,w in enumerate(active))
            for cheap in (-1,1):
                pred=cheap if not score else (1 if score>0 else -1)
                signs+=m/512*(pred==true)
                answer+=m/512*(.5+.35*true*pred+.1*cheap*pred)
    assert abs(mass-1)<1.e-14
    return np.array([graphs,signs,answer])


def negative_checks():
    names=np.repeat(np.arange(8)[None],len(VALUES),axis=0)
    x=np.array(VALUES)
    perm=[4,7,5,3,1,0,2,6]
    assert np.array_equal(pair_features(names,x),pair_features(names[:,perm],x[:,perm]))
    assert np.array_equal(release(np.array([1,-1,-1]),np.array([-1,-1,1,0,1])),[1,1,-1])
    for reports in ([-1,1,1],[-1,0],[-1,-1,2]):
        try:
            release(np.array([1]),np.array(reports))
        except ValueError:
            continue
        raise AssertionError("invalid report was accepted")
    try:
        pair_features(names[:,[0,0,2,3,4,5,6,7]],x)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate name")
    count=128
    z=np.repeat((np.arange(count)+.5)*2/count-1,len(x))
    all_x=np.tile(x,(count,1))
    all_names=np.tile(names,(count,1))
    d=np.ones(len(z),dtype=int)
    y=all_x[:,0]*all_x[:,1]
    def obtain(outcome):
        return fit(all_names,all_x,z,d,np.r_[-1,-1,(outcome==d).astype(int)])
    cuts,graph=obtain(y)
    assert len(cuts)==0 and graph[0,0]==1 and np.count_nonzero(graph)==1
    cuts,graph=obtain(y*np.where(z<0,1,-1))
    assert list(cuts)==[0.] and list(graph[:,0])==[1,-1] and np.count_nonzero(graph)==2
    cuts,graph=obtain(y*all_x[:,2]*all_x[:,3])
    assert not len(cuts) and np.count_nonzero(graph)==0


def verify():
    raw=(HOME/'measurements.json').read_bytes()
    data=json.loads(raw)
    assert data['plan']==hashlib.sha256((HOME/'THEORY.md').read_bytes()).hexdigest()
    assert [r['seed'] for r in data['worlds']]==list(range(42001,42009))
    negative_checks()
    out=[]
    for idx,target in enumerate(data["summary"]):
        rows=[r["metrics"][idx] for r in data["worlds"]]
        assert all(x["n"]==target["n"] for x in rows)
        agg=np.mean([integrated(r,row) for r,row in zip(data["worlds"],rows)],axis=0)
        observed=np.array([sum(l[q] for l in rows)/(len(rows)*data["heldout"]) for q in ("graphs","signs","hits")])
        assert np.allclose(observed,[target[k] for k in ("graphs","signs","hits")],rtol=0,atol=5.1e-8)
        assert abs(agg-observed).max()<.01
        out.append(dict(n=target["n"],exact_rates=agg.round(9).tolist(),
                        max_difference=round(float(abs(agg-observed).max()),9)))
    print(json.dumps(dict(input=hashlib.sha256(raw).hexdigest(),integrals=out),sort_keys=True))


if __name__=="__main__":
    assert __debug__
    verify()
