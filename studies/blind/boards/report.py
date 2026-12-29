"""Compute all summaries from packed decisions and pinned independent label reconstruction."""
import json
import gzip
from pathlib import Path
import sys
import numpy as np
from archives import load, archive

ROOT=Path(__file__).parent
SEEDS=list(range(41020,41024))
BASE=['cnn','graph','transformer','capsule','capsule_se','capsule_attn']
FAST=['transformer','capsule_attn']


def recheck(quartz,game,panels):
    # No repetitions in the pinned archive. A changed archive would require a fresh split.
    side={'g15':15,'o8':8}[game]
    for test,(x,q,partial,full) in enumerate(panels):
        k=0
        rnd=np.random.default_rng(37000+10*side+test)
        for s in archive.SEEDS:
            stem=f'{game}-{s}'
            root=Path(quartz)/'tools'
            candidates=([json.loads(line)['v'] for line in
                         gzip.open(root/'access/evidence'/(stem+'-reference.jsonl.gz'))]
                        if test else [v for _,v in json.loads((root/'reply/evidence'/(stem+'-fit.json')).read_text())['examples']])
            for v in candidates:
                keep=[a for a in v if a['key'] in range(side**2) and a['total']>3]
                if len(keep)<2:
                    continue
                p=rnd.choice(len(keep),2,replace=False)
                tie=2*int(rnd.integers(2))-1
                a,b=[keep[j] for j in p]
                assert [a['key'],b['key']]==q[k].tolist()
                for col in range(test+1):
                    u,vv=[e['values'] if col else e['values'][:4] for e in (a,b)]
                    z=np.min(np.asarray(u,np.float32))-np.min(np.asarray(vv,np.float32))
                    triple=[partial,full][col][k].tolist()
                    assert triple==[int(np.sign(z)) if z else tie,int(z!=0)]
                k+=1
        assert k==len(x)


def unpack(r,key,n):
    a=np.unpackbits(np.frombuffer(bytes.fromhex(r[key]),dtype=np.uint8)).astype(int)
    assert n<=len(a)<n+8 and not a[n:].any()
    return 2*a[:n]-1


def groups(rows,mode,n,p,f):
    out={}
    for family in BASE+['pointwise']+[k+'_fused' for k in FAST]:
        z=[r for r in rows if r['family']==family and r['regime']==mode]
        assert [r['seed'] for r in z]==SEEDS
        if mode=='fixed':
            assert [r['steps'] for r in z]==[40]*4
        pred=np.stack([unpack(r,'signs',n) for r in z])
        times=np.asarray([r['total'] for r in z])
        d=out[family]=dict(steps=[r['steps'] for r in z],params=z[0]['parameters'],
                 cpu=times[:,0].sum(),wall=times[:,1].sum(),
                 matched=bool(abs(times[:,0].sum()/5.6-1)<=.05) if mode=='timed' else None)
        for name,labels in [('score',p),('full',f)]:
            y,valid=labels.numpy().T
            assert [r[name] for r in z]==(pred==y).sum(1).tolist()
            d[name]=100*(pred==y).mean()
            d[name+'_strict']=100*(pred[:,valid>0]==y[valid>0]).mean()
            d[name+'_balanced']=50*sum((pred[:,y==a]==a).mean() for a in (-1,1))
        d['accuracy']=((pred==p.numpy()[:,0]).mean(1)*100).tolist()
        for key in ('no_lift','flat'):
            if key in z[0]:
                ablated=np.stack([unpack(r,key,n) for r in z])
                d[key]=100*(ablated==p.numpy()[:,0]).mean()
                d[key+'_changed']=100*(ablated!=pred).mean()
    for family,d in out.items():
        diff=np.array(d['accuracy'])-np.array(out['cnn']['accuracy'])
        d['vs_cnn']=diff.tolist()
    return out


def summarize(quartz):
    assert __debug__
    rows=[]
    for name,families in [('rows',BASE),('fused',FAST),('point',['pointwise'])]:
        a=list(map(json.loads,(ROOT/(name+'.jsonl')).read_text().splitlines()))
        assert len(a)==4*len(SEEDS)*len(families)
        for r in a:
            assert r['family'] in families
            if name=='fused':
                r['family']+='_fused'
            rows.append(r)
    data={}
    for tag in ('g15','o8'):
        panel,notes=load(quartz,tag)
        assert notes['reply']['repeated']==notes['access']['repeated']==0
        recheck(quartz,tag,panel)
        (x,q,p,f)=panel[1]
        by_game=[r for r in rows if r['game']==tag]
        data[tag]=dict(archive=notes)
        for mode in ('fixed','timed'):
            data[tag][mode]=groups(by_game,mode,len(x),p,f)
    return data


if __name__=='__main__':
    print(json.dumps(summarize(sys.argv[1]),allow_nan=False,indent=1))
