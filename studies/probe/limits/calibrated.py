"""Single compressed report with delayed feedback. NumPy, Python >=3.10."""
from itertools import product
from math import log
import json
import numpy as np

ALPHA, T, N = .05, 258, 16384
K = log(1/ALPHA)
P, Q = .68, .5
ONE, ZERO = log(Q/P), log((1-Q)/(1-P))


def exact():
    """Full 8-identity sign enumeration, 2 cheap signs, exact weights /200."""
    result = {}
    for name in ('null', 'b', 'c', 'flip'):
        counts = [0]*4
        for row in product((-1,1), repeat=9):
            a,b,c,f = (row[i]*row[i+1] for i in range(0,8,2))
            w = (b if b==c else -a)
            u = f if name=='b' else -b if name=='flip' else b
            v = f if name=='c' else c
            mu = 72*(1 if a+u+v>0 else -1)+18*a+6*row[-1]
            for j,z in enumerate([a,b,c,w]):
                counts[j] += 100+mu*z
        result[name] = [x/(512*200) for x in counts]
    return result


def fixed(rate, n=T-2):
    """First crossing by arrival n via an absorbing success count."""
    alive = np.array([1.])
    crossed = 0.
    for i in range(1,n+1):
        new = np.zeros(i+1)
        new[1:] += rate*alive
        new[:-1] += (1-rate)*alive
        hit = i*ZERO+np.arange(i+1)*(ONE-ZERO) >= K
        crossed += new[hit].sum()
        new[hit] = 0.
        alive = new
    assert abs(crossed+alive.sum()-1)<1.e-12
    return float(crossed)


class Agent:
    """State excludes all labels in transit and hidden coefficients."""
    def __init__(self, mode, n):
        self.mode = mode
        self.one = mode in ('b', 'misuse', 'strong', 'adjusted')
        self.row = np.arange(n)
        self.logw = np.zeros((n,2))
        self.when = np.full(n,T)
        self.issued = np.zeros(n, dtype=int)

    def choose(self,t):
        if self.one:
            return np.zeros(len(self.row), dtype=np.int8)
        if self.mode=='alternate' or t%4==0:
            k = t%2 if self.mode=='alternate' else (t//4)%2
            return np.full(len(self.row), k, dtype=np.int8)
        return (self.logw[:,1]>self.logw[:,0]).astype(np.int8)

    def retain(self,t,j,a,b,c):
        self.issued += (t<self.when)
        if self.mode in ('misuse','adjusted'):
            return np.where(b==c,b,-a)
        if self.mode=='strong':
            return a
        return np.where(j==0,b,c)

    def release(self,t,j,g,d,bit):
        assert t>=2
        # Under the true channel for these two policies q=p.
        if self.mode in ('strong','adjusted'):
            return
        y = d*(2*bit-1)
        self.logw[self.row,j] += np.where(g==y,ONE,ZERO)
        level = (self.logw[:,0] if self.one else
                 np.logaddexp(self.logw[:,0],self.logw[:,1])-log(2.))
        self.when[(self.when==T)&(level>=K)] = t

    def metrics(self):
        assert np.array_equal(self.when,self.issued)
        return dict(alarms=int((self.when<T).sum()),
                    rate=float((self.when<T).mean()),
                    mean_issued=float(self.when.mean()))


def simulate(law, seed):
    rng = np.random.default_rng(seed)
    agents = [Agent(m,N) for m in ('strong','b','alternate','adaptive','misuse','adjusted')]
    queue = [None,None]
    for t in range(T):
        if t>=2:
            d,bit,memo = queue[t%2]
            for agent,(j,g) in zip(agents,memo):
                agent.release(t,j,g,d,bit)
        choices = [agent.choose(t) for agent in agents]
        x = 2*rng.integers(2,size=(9,N),dtype=np.int8)-1
        d = x[8]
        a,b,c,f = x[:8:2]*x[1:8:2]
        memo = [(j,agent.retain(t,j,a,b,c)) for agent,j in zip(agents,choices)]
        # Single committed d shared across diagnostics. Simulator alone sees Y.
        u = dict(null=b,b=f,c=b,flip=-b)[law]
        v = f if law=='c' else c
        p200 = 100+72*np.sign(a+u+v).astype(np.int16)+18*a+6*d
        assert p200.min()>=4 and p200.max()<=196
        y = 2*(rng.integers(200,size=N)<p200)-1
        queue[t%2] = (d,d==y,memo)
    return {agent.mode:agent.metrics() for agent in agents}


def main():
    rates = exact()
    out = dict(paths=N, ticks=T, lag=2, alpha=ALPHA, exact_success=rates, experiment={})
    cache = {p: fixed(p) for p in (.68,.5,.32,.455)}
    for i,law in enumerate(rates):
        seed = 43511+i
        r = simulate(law,seed)
        for mode,idx in [('b',1),('misuse',3)]:
            r[mode]['exact_cross'] = cache[rates[law][idx]]
            assert abs(r[mode]['rate']-r[mode]['exact_cross']) < .02
        out['experiment'][law] = dict(seed=seed,policies=r)
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
