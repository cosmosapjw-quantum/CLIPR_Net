"""One terminal feedback, twelve simulations, and one optional change of root PUCT."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k] = '1'
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.dont_write_bytecode = True
ENGINE = Path(__file__).resolve().parents[1]/'azopen'/'engine'
sys.path.insert(0, str(ENGINE))
import board8 as b
import numpy as np
import torch

NTRAIN, NTEST = 768, 512
NAMES = ('fixed', 'wide', 'summary', 'roles')


def clock():
    return np.array([time.process_time(), time.perf_counter()])


def search(s, p, v, choose):
    """Reproduce board8.Search, retaining the same tree after path six."""
    def node(i):
        return [i, 0, [0]*8, [0.]*8, [None]*8]
    root = node(s)
    branch = 0
    edges = 0
    reads = 1
    for t in range(12):
        if t == 6:
            before = tuple(root[2])
            branch = choose(s, before)
        cur = root
        path = []
        while True:
            u, n, visits, sums, children = cur
            c = 3. if cur is root and branch else 1.5
            scale = c*math.sqrt(n+1)
            best = -1
            top = -math.inf
            for a in b.LEGAL[u]:
                count = visits[a]
                score = (sums[a]/count if count else 0.)+p[u][a]*scale/(1+count)
                if score > top:
                    best, top = a, score
            edges += 1
            path.append((cur, best))
            new = b.NEXT[u][best]
            if new == 0:
                val = -1.
                break
            if children[best] is None:
                children[best] = node(new)
                reads += 1
                val = v[new]
                break
            cur = children[best]
        for parent, a in reversed(path):
            val = -val
            parent[1] += 1
            parent[2][a] += 1
            parent[3][a] += val
    hist = root[2]
    assert sum(before) == 6 and sum(hist) == 12
    return hist.index(max(hist)), hist, before, branch, edges, reads


def feature(s, h, p, v, roles, bound):
    freq = np.asarray(h)/6.
    prior = p[s]
    d = freq-prior
    y = d @ roles[s] if bound else d
    return (len(b.LEGAL[s])/8., v[s], prior.max(), freq.max(),
            freq@prior, np.abs(d).sum()/2., y@y)


def train(records, p, v, roles, bound):
    """Ridge on an unbiased randomized difference. Never inspect the unplayed arm."""
    x = torch.tensor([feature(s, h, p, v, roles, bound) for s,h,_,_ in records])
    y = torch.tensor([float(2*(2*k-1)*z) for _,_,k,z in records])
    avg = x.mean(0)
    sd = x.std(0, unbiased=False).clamp_min(1.e-6)
    xx = (x-avg)/sd
    w = torch.linalg.solve(xx.T@xx+.01*len(y)*torch.eye(x.shape[1]), xx.T@(y-y.mean()))
    slopes = (w/sd).numpy()
    intercept = float(y.mean()-avg@(w/sd))

    def policy(s, h):
        return int(np.dot(feature(s,h,p,v,roles,bound),slopes)+intercept > 0.)
    return policy, [intercept]+slopes.tolist()


def digest(x):
    return hashlib.sha256(np.asarray(x,dtype='<i4').tobytes()).hexdigest()


def run(seed):
    rg = np.random.default_rng(seed+1900500)
    start = clock()
    net = b.Net()
    with np.load(ENGINE/'frozen.npz',allow_pickle=False) as f:
        net.load_state_dict({k:torch.from_numpy(f[str(seed)+'.'+k]) for k in net.state_dict()})
    net.eval().requires_grad_(False)
    logits, v, _, roles = b.lookup(net)
    prob = logits.softmax(1).numpy()
    p = prob.tolist()
    setup = clock()-start
    direct = lambda s,h: 0
    # Independent test of the unmodified algorithm, outside the deployment charge.
    ref = b.Search(p,v)
    for raw in b.TE[::37]:
        s = int(raw)
        assert search(s,p,v,direct)[:2] == ref(s)

    t = clock()
    tr = b.Search(p,v)
    records = []
    for raw in rg.choice(b.TR, NTRAIN):
        s = int(raw)
        k = int(rg.integers(2))
        a, _, h, _, _, _ = search(s,p,v,lambda s,h:k)
        z = b.play(tr,s,a)
        records.append((s,h,k,z))
    training = clock()-t
    policies = {'fixed':direct, 'wide':lambda s,h:1}
    coefficients = {}
    fit = {}
    for name in rg.permutation(['summary','roles']).tolist():
        t = clock()
        policies[name], coefficients[name] = train(records,prob,v,roles,name=='roles')
        fit[name] = clock()-t
    test = rg.choice(b.TE, NTEST, replace=False)
    logs = {}
    stats = {}
    order = rg.permutation(NAMES).tolist()
    for name in order:
        arows = []
        t = clock()
        tr2 = b.Search(p,v)
        for raw in test:
            s = int(raw)
            a, hist, h, branch, edges, reads = search(s,p,v,policies[name])
            z = b.play(tr2,s,a)
            arows.append([s,a,z,branch,edges,reads,*hist])
        service = clock()-t
        logs[name] = np.asarray(arows)
        total = setup+service
        if name in fit:
            total = total+training+fit[name]
        stats[name] = dict(service=service.tolist(), full=total.tolist(),
                           continuation_calls=tr2.calls, continuation_visits=tr2.sims,
                           continuation_edges=tr2.edges, continuation_reads=tr2.evals)
    exact = b.solve()
    for name, arr in logs.items():
        s,a,z,k,e,rd = arr.T[:6]
        stats[name].update(wins=int(sum(z>0)), wide=int(k.sum()), edges=int(sum(e)),
                           reads=int(sum(rd)), optimal=int(sum(-exact[b.STEP[s,a]]==exact[s])),
                           digest=digest(arr))
        assert np.array_equal(test,s)
    assert np.array_equal(logs['roles'][:,1],
                          np.where(logs['roles'][:,3],logs['wide'][:,1],logs['fixed'][:,1]))
    assert np.array_equal(logs['summary'][:,1],
                          np.where(logs['summary'][:,3],logs['wide'][:,1],logs['fixed'][:,1]))
    summary, roles_log = logs['summary'], logs['roles']
    paired = dict(changed=int(sum(summary[:,1]!=roles_log[:,1])),
                  different_gate=int(sum(summary[:,3]!=roles_log[:,3])),
                  helped=int(sum(summary[:,2]<roles_log[:,2])),
                  harmed=int(sum(summary[:,2]>roles_log[:,2])),
                  attainable=int(sum(logs['wide'][:,2]!=logs['fixed'][:,2])))
    return dict(seed=seed, setup=setup.tolist(), train=training.tolist(),
                training_followups=tr.calls, order=order, fits={k:t.tolist() for k,t in fit.items()},
                records=digest([[s,*h,k,z] for s,h,k,z in records]),
                test=digest(test), parity=len(b.TE[::37]), weights=coefficients,
                paired=paired, stats=stats)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    expected = json.loads((ENGINE/'provenance.json').read_text())['frozen']
    assert hashlib.sha256((ENGINE/'frozen.npz').read_bytes()).hexdigest() == expected
    torch.manual_seed(7432)
    cases = [run(s) for s in range(1250,1258)]
    totals = {}
    for name in NAMES:
        series = [r['stats'][name] for r in cases]
        totals[name] = {k:np.sum([s[k] for s in series],axis=0).tolist()
                        for k in series[0] if k!='digest'}
    contrasts = {}
    for name in NAMES[:-1]:
        gap = np.array([r['stats']['roles']['wins']-r['stats'][name]['wins']
                        for r in cases])/NTEST
        half = 2.364624251593*gap.std(ddof=1)/math.sqrt(8)
        ratio = np.array(totals['roles']['full'])/np.array(totals[name]['full'])
        contrasts[name] = dict(delta=gap.mean(), ci=[gap.mean()-half,gap.mean()+half],
                               ratio=ratio.tolist(), matched=bool(np.maximum(ratio,1/ratio).max()<=1.05))
    print(json.dumps(dict(source=expected, python=sys.version, numpy=np.__version__,
                          torch=str(torch.__version__), clock=['cpu','wall'], threads=torch.get_num_threads(),
                          ntrain=NTRAIN, ntest=NTEST, trials=cases, totals=totals,
                          roles_minus=contrasts, paired={k:sum(x['paired'][k] for x in cases)
                          for k in cases[0]['paired']}),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
