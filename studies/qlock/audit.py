"""Audit the archived raw pulse means, aggregated calls and inclusive wall-time prefixes."""
from itertools import product
from pathlib import Path
import json
import lzma
import numpy as np

ROOT = Path(__file__).resolve().parent
SEEDS, STYLES, MODES = (613,614,615), ('mlp','cnn','full'), ('P','All','Lock')
CAPS = (1.25, 2.50)
N = 128
R = 3


def metrics(x):
    tr, mode = x['train'], x['mode']
    assert tr['nF'] == 1089 and tr['P'] > 0 and tr['F'] > 0
    assert tr['nP'] == dict(mlp=14601, cnn=7097, full=10672)[x['style']] and all(np.isfinite(list(tr.values())))
    train = tr['P'] + (0 if mode == 'P' else tr['F'])
    data = np.array(x['blocks'])
    assert data.shape == (32,4)
    time, wins, calls, changed = data.T
    assert (np.diff(np.r_[0,time])>0).all()
    dw, df = (np.diff(np.r_[0,z]) for z in (wins,changed))
    assert np.all((0 <= dw)&(dw <= 8*N))
    assert np.all((0 <= df)&(df <= 7*N))
    assert np.all(data[:,1:]==np.floor(data[:,1:]))
    assert np.isfinite(data).all()
    duration = time[-1]
    assert 0 <= x['forward'] <= x['control'] <= duration - x['pattern']
    assert (x['forward'] == 0) == (mode == 'P')
    # Recompute the decision sequence from previously released pulse scores only.
    if mode == 'Lock':
        events=np.array(x['pulses'])
        assert events.shape==(32,5)
        due,left,right,disagree,hit = events.T
        assert np.array_equal(due,8*np.arange(32)+2)
        assert np.all(np.floor(events[:,3:]) == events[:,3:])
        assert np.all((0 <= hit)&(hit <= disagree)&(disagree <= N))
        assert np.all(64*(np.abs(left)+np.abs(right)) <= disagree + 9*hit)
        gate = (left+right)>0
        # First tick = pulse, second = old gate, six next = new gate.
        predicted = np.cumsum(1 + np.r_[0,gate[:-1]].astype(int) + 6*gate)
        assert np.array_equal(predicted,calls)
        assert np.all(df<=N*(np.r_[0,gate[:-1]].astype(int)+6*gate))
    else:
        assert not x['pulses']
        assert np.array_equal(calls,8*np.arange(1,33)*(mode=="All"))
        if mode=='P':
            assert changed[-1]==0
    sample = dict(win=100*wins[-1]/(256*N), calls=calls[-1], flips=changed[-1],
                  episode=duration, charged=train+duration, wins_per_s=wins[-1]/(train+duration),
                  control_ms=1000*x['control'], f_ms=1000*x['forward'],
                  p_ms=1000*x['pattern'])
    for i,cut in enumerate(CAPS):
        ok=np.where(train+time<=cut)[0]
        sample['n'+str(i)] = len(ok)*8*N
        sample['w'+str(i)] = wins[ok[-1]] if len(ok) else 0
    if mode=='Lock':
        # A positive score in a fold triggers evaluation of the opposite fold.
        l=(left>0).astype(float)
        r=(right>0).astype(float)
        apparent=(left*l+right*r)/2
        honest=(left*r+right*l)/2
        gain=(left+right)/2
        np.testing.assert_allclose(apparent-honest,(l-r)*(left-right)/2)
        assert np.all(apparent>=honest-1e-13)
        sample.update(apparent=100*apparent.mean(), cross=100*honest.mean(),
                      optimism=100*(apparent-honest).mean(),
                      insample=100*(gain[:-1]*gate[:-1]).mean(),
                      delayed=100*(gain[1:]*gate[:-1]).mean(),
                      discrepancies=disagree.sum(), nonzero=hit.sum(),
                      approved=gate.sum())
    return sample


def interval(z):
    z=np.array(z)
    d=4.30265272975*np.std(z,ddof=1)/np.sqrt(3)
    return [round(float(k),6) for k in [z.mean(),z.mean()-d,z.mean()+d]]


def evidence(episodes):
    """One-sided monitor of 128-lane pulse benefit, ordered by training and test seeds.

    Conditional on each complete set of predecision predictions, proposal pairs and
    states, fresh actions are independent. A disagreeing lane has variance at most
    18 and centred magnitude <=10. See paper.tex for the resulting exponential bound.
    """
    stream = np.concatenate([np.array(row['pulses']) for row in episodes])
    score = 64 * (stream[:, 1] + stream[:, 2])
    discord = stream[:, 3]
    lam = np.array([.0025, .01, .04])
    kappa = .18 * (np.expm1(10 * lam) - 10 * lam)
    increments = score[:, None] * lam - discord[:, None] * kappa
    log_e = np.logaddexp.reduce(increments.cumsum(0), axis=1) - np.log(len(lam))
    assert np.isfinite(log_e).all()
    peak = max(0., log_e.max())
    return dict(pulses=len(stream), max_e=round(float(np.exp(peak)),6),
                terminal_e=round(float(np.exp(log_e[-1])),6),
                crosses_60=bool(peak >= np.log(60.)))


def check(raw):
    runs=raw["runs"]
    rows={(x['seed'],x['style'],x['mode'],x['test']-72000-10*x['seed']):x for x in runs}
    assert len(runs) == len(rows) == 81
    a={k: metrics(v) for k,v in rows.items()}
    out=dict(versions=[raw['torch'],raw['cuda']],fits={},groups={},contrasts={}, sequential={})
    for k in STYLES:
        out['sequential'][k]=evidence([rows[s,k,'Lock',r] for s,r in product(SEEDS,range(R))])
        out["fits"][k]=[rows[s,k,'P',0]['train'] for s in SEEDS]
        for s,m,r in product(SEEDS,MODES,range(R)):
            assert rows[s,k,m,r]['train']==rows[s,k,'P',0]['train']
    stats={}
    for k,m in product(STYLES,MODES):
        name=k+'_'+m
        means={key:[float(np.mean([a[s,k,m,r][key] for r in range(R)])) for s in SEEDS]
               for key in a[613,k,m,0]}
        stats[name]=means
        out["groups"][name]=dict(average={key:round(float(np.mean(v)),6) for key,v in means.items()},
                                per_fit={key:[round(v,6) for v in means[key]]
                                         for key in ['win','charged','w0','w1']})
        if m=='Lock':
            out["contrasts"][name+'_optimism']=interval(means['optimism'])
            out["contrasts"][name+'_delayed']=interval(means['delayed'])
    for A,B in [(k+'_'+m,k+'_P') for k in STYLES for m in ('All','Lock')]+[
            (k+'_'+m,'mlp_'+m) for k in ('cnn','full') for m in MODES]+[
            ('full_'+m,'cnn_'+m) for m in MODES]+[(k+'_Lock',k+'_All') for k in STYLES]:
        out["contrasts"][A+'-'+B]={key:interval(np.subtract(stats[A][key],stats[B][key]))
                                      for key in ['win','charged','w0','w1']}
    return out


if __name__=='__main__':
    with lzma.open(ROOT/'lock.json.xz','rt') as f:
        print(json.dumps(check(json.load(f)),indent=2,allow_nan=False))
