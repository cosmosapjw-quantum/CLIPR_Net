"""Proxy value versus all-reply value, two paid reads per pair of positions."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'context'/'games'))
import quartz_roles as qr

POLICIES = ('split', 'third', 'switch', 'ridge')
FIELDS = ('new', 'both', 'returns', 'proxy', 'full', 'tail_correction',
          'plus_pairs', 'minus_pairs', 'proxy_over_split', 'full_over_split')


def proxy(r):
    return tuple(min(a, b) for a, b in zip(r.public.w, r.nominee)) + r.public.w[2:]


def increments(r):
    """Training labels from the two nominees only."""
    z, y, w = proxy(r)[:3]
    a, b = r.pattern()
    first = int(z < r.public.w[1])
    g = (first * (y-z), first * max(0., max(z,w)-y))
    q = proxy(r)
    assert np.allclose(g, (q[a]-q[0], q[b]-q[a]), atol=1e-12, rtol=0.)
    return g


def conditional(p, z):
    # Called only on a switch. Feature in [0,1] with a separate flag for ties.
    a, b = p.w[1:3]
    assert z < a
    return p.x + (int(z < b), int(z == b), (a-max(z,b))/(a-z))


def fit(rows):
    assert all(not r.reference for r in rows)
    def ridge(x, y):
        X = np.asarray(x)
        return np.linalg.solve(X.T@X + np.eye(X.shape[1]), X.T@np.asarray(y))
    first = ridge([r.public.x for r in rows], [increments(r)[0] for r in rows])
    alive = [r for r in rows if r.winner(1) == 1]
    assert alive
    second = ridge([conditional(r.public, r.nominee[0]) for r in alive],
                   [increments(r)[1] for r in alive])
    return first, second, len(alive)


def decide(public, read, rule, coefs):
    if rule == 'split':
        read(0, 0)
        read(1, 0)
        return (1,1)
    i = int(public[1].x[1] < public[0].x[1])
    p, other = public[i], public[1-i]
    z = min(p.w[0], read(i, 0))
    follow = z < p.w[1]
    if rule == 'third':
        follow = z < p.w[2]
    elif rule == 'ridge' and follow:
        g1 = np.dot(other.x, coefs[0])
        g2 = max(0., np.dot(conditional(p, z), coefs[1]))
        follow = g2 > g1
    else:
        assert rule in ('switch', 'ridge')
    read(i, 1) if follow else read(1-i, 0)
    return ((2,0) if i == 0 else (0,2)) if follow else (1,1)


def lock(pair, coefs):
    decisions = {}
    for rule in POLICIES:
        seen = []
        def pay(i, j):
            assert i in (0,1) and j in (0,1) and (i,j) not in seen
            assert j == 0 or (i,0) in seen
            seen.append((i,j))
            return pair[i].nominee[j]
        a = decide([r.public for r in pair], pay, rule, coefs)
        assert len(seen) == 2 and sorted(seen) == [(i,j) for i,k in enumerate(a) for j in range(k)]
        decisions[rule] = a
    return decisions


def delta(r, i, j):
    q, f = proxy(r), r.reference
    u, v = q[j]-q[i], f[j]-f[i]
    d = (q[i]-f[i]) - (q[j]-f[j])
    assert q[i] >= f[i] and q[j] >= f[j] and abs(u+d-v) < 1.e-12
    return u, v, d


def zero(names):
    return {key:0 for key in names}


def tally(rows, test):
    c = fit(rows)
    assert len(test)%2 == 0
    pairs = [test[k:k+2] for k in range(0,len(test),2)]
    decisions = [lock(pair,c) for pair in pairs]
    # Only scoring sees all-reply values. Keep distinct the isolated effect of
    # a second read on one board and the displaced first read on the other.
    value = {rule:zero(FIELDS) for rule in POLICIES}
    audit = {kind:zero(('n','positive','negative','strict_reversal','tie_harm','proxy','full'))
             for kind in ('return','third')}
    for pair, plans in zip(pairs, decisions):
        for r in pair:
            increments(r)
            a, b = r.pattern()
            if a == b:
                continue
            assert a == 1
            v = audit['return' if b == 0 else 'third']
            u, h, _ = delta(r,a,b)
            assert u >= 0
            v['n'] += 1
            v['positive'] += int(h>0)
            v['negative'] += int(h<0)
            v['strict_reversal'] += int(u>0 and h<0)
            v['tie_harm'] += int(u==0 and h<0)
            v['proxy'] += u
            v['full'] += h
        for rule, plan in plans.items():
            v = value[rule]
            v['both'] += int(2 in plan)
            du = dh = 0.
            for r, k in zip(pair,plan):
                j = r.winner(k)
                u,h,d = delta(r,0,j)
                v['new'] += sum(qr.incremental(r.pattern())[:k])
                v['returns'] += int(k==2 and r.pattern()==(1,0))
                v['proxy'] += u
                v['full'] += h
                v['tail_correction'] += d
                a,b,_ = delta(r,r.winner(1),j)
                du += a
                dh += b
            v['plus_pairs'] += int(dh>0)
            v['minus_pairs'] += int(dh<0)
            v['proxy_over_split'] += du
            v['full_over_split'] += dh
    return dict(n=len(test), train=len(rows), train_switched=c[2], audit=audit, value=value)


def add(all_rows):
    return {k:sum(r[k] for r in all_rows) for k in all_rows[0]}


def main(path):
    train, test, details = qr.load(path/'tools')
    out = dict(revision=qr.QUARTZ, manifests=qr.MANIFESTS, details=details)
    old = json.loads((Path(qr.__file__).with_suffix('.json')).read_text())
    for game in ('g15','o8'):
        folds = []
        for s in qr.SEEDS:
            rows = [r for j in qr.SEEDS if j != s for r in train[game,j]]
            f = tally(rows, test[game,s])
            folds.append(dict(seed=s,**f))
        total = {rule:add([f['value'][rule] for f in folds]) for rule in POLICIES}
        for k, v in total.items():
            for field in ('proxy','full'):
                expected = v[field] - total['split'][field]
                assert abs(v[field+'_over_split']-expected) < 1.e-10
            if k in ('split','third'):
                b = old['summary'][game+'_to_'+game]['split' if k=='split' else 'gap']
                assert v['new']==b['new'] and abs(v['full']-b['gain'])<1.e-10
        audit = {t:add([f['audit'][t] for f in folds]) for t in ('return','third')}
        out[game] = dict(total=total, audit=audit, folds=folds)
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    print(json.dumps(main(Path(sys.argv[1])),indent=1,sort_keys=True,allow_nan=False))
