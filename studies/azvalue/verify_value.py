"""Independent retrospective replay. Neither this module nor outcome tables feed training."""
import csv
import hashlib
import json
import lzma
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent/'azopen').is_dir() else HERE.parent/'prior'
sys.path.insert(0, str(ROOT/'azopen'))
import run as a

def offline(seed):
    with np.load(HERE/'after.npz') as offline:
        tab=offline[str(seed)]
    states = tab[:,0]
    assert np.array_equal(states,a.TEST)
    strata = np.zeros(6561,dtype=int)
    strata[states] = tab[:,1]
    j = np.full(6561,-1,dtype=np.int8)
    j[states] = tab[:,2]
    default, normal, reverse = np.zeros((3,6561),dtype=np.int8)
    default[states] = tab[:,4]
    normal[states] = tab[np.arange(len(tab)),3+j[states]]
    reverse[states] = tab[np.arange(len(tab)),5-j[states]]
    rng = np.random.default_rng(seed+319800)
    for b in range(72):
        state = rng.choice(a.TEST,96)
        ix = rng.permutation(96)
        y1 = reverse if 12<=b%36<24 else normal
        yield j[state], strata[state], ix, y1[state], default[state]

def replay(data, run):
    name = run['mode']
    records = []
    dig = hashlib.sha256()
    future_gain = []
    ceilings = np.zeros(3)
    uplift = np.zeros(2)
    sizes = np.zeros(2)
    assert len(run['blocks']) == 72
    for b, ((j,c,ix,y1,y0), (wins, calls, *_)) in enumerate(zip(data,run['blocks'],strict=True)):
        # Reconstruct the delayed gate via a loop over rows, using only the two probe arms.
        bucket = [0,0]
        for probes in records[max(0,b-7):max(0,b-1)]:
            for label, s in probes:
                bucket[label] += s
        if name=='six':
            use = np.zeros(96,dtype=bool)
        elif name=='all':
            use = np.ones(96,dtype=bool)
        else:
            use = dict(high=c>0, pooled=np.full(96,sum(bucket)>0),
                       conditional=np.asarray(bucket)[c]>0)[name]
            use[ix[:12]], use[ix[12:24]] = True, False
        scores = np.where(use,y1,y0)
        k = np.where(use,j,1).astype(np.int8)
        assert calls == int(use.sum()) and wins == int((scores>0).sum()),(run["seed"],name,b,calls,use.sum(),wins,(scores>0).sum())
        dig.update(use.astype(np.int8).tobytes()+k.tobytes()+scores.tobytes())
        if name not in ('six','all'):
            records.append([(c[h],int(scores[h])*(1 if rank<12 else -1))
                            for rank,h in enumerate(ix[:24])])
        # No updates below are visible to the policy.
        ids = ix[24:]
        delta = (y1[ids].astype(int)-y0[ids])//2
        group = c[ids]
        counts = np.bincount(group,minlength=2)
        val = np.bincount(group, weights=delta, minlength=2)
        ceilings += [max(0,val.sum()), np.maximum(val,0).sum(), np.maximum(delta,0).sum()]
        uplift += val
        sizes += counts
        future_gain.append(int(np.dot(use[ids].astype(int),delta)))
    assert dig.hexdigest() == run['digest']
    rows = np.array(run['blocks'])
    result = dict(seed=run['seed'], mode=name, wins=int(rows[:,0].sum()),
                  pct=100*rows[:,0].sum()/6912,calls=int(rows[:,1].sum()),
                  cpu=rows[-1,2], elapsed=rows[-1,3], prep=run['prep'],
                  gate_ms=1e3*run['gate'], forward_ms=1e3*run['routed'],
                  extra=sum(future_gain), pool_ceiling=ceilings[0], group_ceiling=ceilings[1],
                  board_ceiling=ceilings[2], low_pct=100*uplift[0]/sizes[0],
                  high_pct=100*uplift[1]/sizes[1])
    for i,tag in [(2,'cpu'),(3,'elapsed')]:
        keep = rows[:,i]<=1.5
        assert np.all(np.diff(rows[:,i])>0)
        result[tag+'_games'] = int(96*keep.sum())
        result[tag+'_wins'] = int(rows[keep,0].sum())
    return result

def interval(x):
    w = x.std(ddof=1)*t.ppf(.975,len(x)-1)/np.sqrt(len(x))
    return [x.mean(),x.mean()-w,x.mean()+w]

if __name__=='__main__':
    runs = json.loads(lzma.decompress((HERE/'times.json.xz').read_bytes()))
    tags = ['six','all','high','pooled','conditional']
    assert sorted((row['seed'],row['mode']) for row in runs)==sorted((s,n) for n in tags for s in a.SEEDS)
    rows=[]
    for seed in a.SEEDS:
        data = list(offline(seed))
        rows.extend(replay(data,run) for run in runs if run['seed']==seed)
    keys = list(rows[0])[2:]
    means={}
    x = {}
    for name in tags:
        x[name] = {k:np.array([float(row[k]) for row in rows if row['mode']==name]) for k in keys}
        means[name] = {k:z.mean() for k,z in x[name].items()}
    contrasts = {name:{k:interval(x['conditional'][k]-x[name][k]) for k in keys}
                 for name in tags[:-1]}
    with open(HERE/'scores.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print('verified',len(rows)*6912,'game assignments, splits and outcomes')
    (HERE/'summary.json').write_text(json.dumps(dict(means=means,contrasts=contrasts),indent=2,allow_nan=False)+'\n')
