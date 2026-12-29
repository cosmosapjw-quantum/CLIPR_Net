"""Simulation, exact finite identities and held-out measurements for node A."""
from itertools import product, combinations
from math import log
from pathlib import Path
import hashlib
import json
import numpy as np
from reference import EDGES, L, R, fit, predict

HERE = Path(__file__).resolve().parent
N = (4096, 32768, 131072)
HOLDOUT = 16384


def matchings():
    return np.array([e for e in combinations(range(len(EDGES)), 3)
                     if len(set(EDGES[list(e)].ravel())) == 6])


def exhaustive():
    x = np.array(list(product((-1, 1), repeat=8)), dtype=np.int16)
    e = matchings()
    signs = np.array(list(product((-1, 1), repeat=3)), dtype=np.int16)
    assert e.shape == (420, 3)
    g = np.zeros((len(e)*len(signs), len(EDGES)), dtype=np.int16)
    g[np.arange(len(g))[:, None], np.repeat(e, len(signs), axis=0)] = np.tile(signs, (len(e), 1))
    p = x[:, L]*x[:, R]
    votes = p[:, e]*signs[:, None, None, :]
    # The axes are multiplier, example, matching, vote.
    direct = np.sign(votes.sum(-1)).transpose(1, 2, 0).reshape(len(x), -1).astype(np.int16)
    assert np.array_equal(direct, np.sign(p @ g.T))
    assert (direct.T @ x == 0).all()
    assert np.array_equal(direct.T @ p, 128*g)
    assert len(np.unique(g, axis=0)) == len(g)
    # Under the uniform law, all first matchings are equivalent by permuting
    # names and flipping individual input signs. Check every second matching.
    overlap = direct[:, 0] @ direct
    six = np.array([sorted(EDGES[m].ravel()) for m in e])
    same = np.repeat((six == six[0]).all(1), len(signs))
    tau = np.tile(signs.prod(1), len(e))
    assert np.array_equal(overlap, 64*(g[0] @ g.T + same*tau[0]*tau))
    distance = ((256-overlap)//2)[len(signs):]
    assert (distance.min(), distance.max()) == (64, 192)
    assert (direct[:, 0] != direct[:, 1]).sum() == 128
    # Loss of support can make a nontrivial edge exchange invisible.
    a = np.sign(x[:, 0]*x[:, 2] + x[:, 1]*x[:, 3] + x[:, 4]*x[:, 5])
    b = np.sign(x[:, 1]*x[:, 2] + x[:, 0]*x[:, 3] + x[:, 4]*x[:, 5])
    alias = x[:, 0] == x[:, 1]
    assert np.array_equal(a[alias], b[alias]) and (a != b).any()
    fourth = x[:, :4].prod(1)
    assert not (fourth @ p).any() and not (-fourth @ p).any()
    def kl(a,b):
        return a*log(a/b)+(1-a)*log((1-a)/(1-b))
    K=.5*(kl(.95,.25)+kl(.75,.05))
    assert abs(K-.35*log(57)) < 1.e-14
    lower = int(np.ceil(kl(.95,.05)/(.025*K)))
    assert lower == 75
    return dict(signed_graphs=len(g), configurations=len(x), evaluated=int(direct.size),
                distances=sorted(map(int,np.unique(distance))), hidden_by_alias=int((a != b).sum()),
                alias_rows=int(alias.sum()), active_KL=round(K,9), lower_bound_bits=lower)


def generate(g, n, cuts, support, weights):
    z = g.uniform(-1, 1, n)
    segment = np.searchsorted(cuts, z, side='right')
    x = g.choice(np.array([-1, 1], dtype=np.int8), (n, 8))
    votes = np.zeros(n, dtype=int)
    for k in range(3):
        votes += x[np.arange(n), support[segment,k,0]]*x[np.arange(n), support[segment,k,1]]*weights[segment,k]
    truth = np.sign(votes)
    cheap = g.choice(np.array([-1, 1], dtype=np.int8), n)
    y = np.where(g.integers(0, 20, size=n) < 10+7*truth+2*cheap, 1, -1)
    names = g.permuted(np.tile(np.arange(8), (n, 1)), axis=1)
    values = np.take_along_axis(x, names, axis=1)
    return (names, values, z, cheap), (y, truth, segment)


def simulate(m, seed):
    g, train, test = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(3))
    cuts = g.uniform([-.55, .2], [-.2, .55])
    edges = m[g.choice(len(m), 3, replace=False)]
    weights = g.choice([-1, 1], (3, 3))
    profile = np.zeros((3, len(EDGES)), dtype=int)
    profile[np.arange(3)[:,None], edges] = weights
    public, (outcome, _, _) = generate(train, max(N), cuts, EDGES[edges], weights)
    held, (labels, truth, group) = generate(test, HOLDOUT, cuts, EDGES[edges], weights)
    actual = profile[group]
    metrics=[]
    for n in N:
        # Cheap decisions never depend on a current or pending report.
        reports = np.full(n+2, -1, dtype=np.int8)
        reports[2:] = (public[-1][:n] == outcome[:n])
        model = fit(*(a[:n] for a in public), reports)
        pred, graph = predict(model, *held)
        e = model[0]
        metrics.append(dict(n=n, hits=int((pred == labels).sum()), signs=int((pred == truth).sum()),
                        graphs=int((graph == actual).all(1).sum()), cuts=e.tolist(),
                        max_error=float(np.max(np.abs(e-cuts))) if len(e) == 2 else None,
                        refit_profile=model[1].tolist()))
    return dict(seed=seed, cuts=cuts.tolist(), support=edges.tolist(), weights=weights.tolist(),
                cheap=int((held[-1] == labels).sum()), true=int((truth == labels).sum()), metrics=metrics)


def summary(worlds):
    out=[]
    for i,n in enumerate(N):
        rows=[r['metrics'][i] for r in worlds]
        err=[r['max_error'] for r in rows if r['max_error'] is not None]
        rates={k:round(sum(r[k] for r in rows)/(len(rows)*HOLDOUT),7) for k in ('hits','signs','graphs')}
        out.append(dict(n=n, n_correct_count=len(err), cut_max=max(err) if err else None,
                        n_extra=sum(max(0,len(r['cuts'])-2) for r in rows),
                        n_missing=sum(max(0,2-len(r['cuts'])) for r in rows), **rates))
    return out


if __name__ == '__main__':
    if not __debug__:
        raise ValueError("run with assertions")
    exact = exhaustive()
    space = matchings()
    panel = [simulate(space,s) for s in range(42001,42009)]
    stats = dict(plan=hashlib.sha256((HERE/'THEORY.md').read_bytes()).hexdigest(), exhaustive=exact,
                 heldout=HOLDOUT, summary=summary(panel), worlds=panel)
    print(json.dumps(stats, sort_keys=True, allow_nan=False, separators=(',',':')))
