"""Independent scalar checks for delayed, compressed observation and full dissent.

Run python reference.py from this directory. Requires g++ and NumPy.
The check never learns a graph from hidden labels. It initializes with an
oracle graph only to isolate the online state transitions.
"""
import ctypes
import itertools
import json
from pathlib import Path
import random
import subprocess
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
EDGES = [None] + list(itertools.combinations(range(1, 9), 2))
SIGN = (-1, 1)
SELECT, FULL = 5, 6
INITIAL = [[1, -14, 23], [-1, 14, -23]]
OTHER = -28
LOOKUP = np.array([0,1,1,0],np.int32)


def channels():
    """Eager counts conditional on delivered records, ordered by code and success."""
    counts = np.zeros((11, 2, 4), int)
    prob = np.zeros(11)
    for votes in itertools.product(SIGN, repeat=4):
        d = sorted(votes[:3])[1]
        split = next((i for i,v in enumerate(votes[:3]) if v != d), 3)
        codes = [0, 7+split]+[1+2*i+int(v==d) for i,v in enumerate(votes[:3])]
        prob[codes] += 1/16
        for j in range(4):
            other = list(votes[:3])
            if j:
                other[j-1] = votes[-1]
            value = d*(72*sorted(other)[1]+18*other[0])
            for c in codes:
                counts[c,0,j] += 100-value
                counts[c,1,j] += 100+value
    assert (counts>0).all()
    lr = np.log(counts[:,:,1:]/counts[:,:,:1])
    info = (lr*counts[:,:,1:]*prob[:,None,None]/counts.sum(axis=1)[:,None,1:]).sum(axis=1)
    best = info[1:7].reshape(3,2,3).sum(axis=1).argmax(axis=0)
    assert best.tolist()==[0,2,1]
    return np.ascontiguousarray(lr), np.array(best,np.int32)


def vote(x,k):
    i,j = EDGES[abs(k)]
    return x[i]*x[j]*(1 if k>0 else -1)


def random_panel(paths, ticks):
    rng = random.Random(900713)
    data = np.zeros((paths,ticks,9),np.int8)
    outcomes = np.zeros((paths,ticks),np.int8)
    for p,t in itertools.product(range(paths),range(ticks)):
        cell = rng.randrange(4)
        region = LOOKUP[cell]
        g = INITIAL[region].copy()
        if region==0 and 150<=t<ticks-360 and p%4:
            j = p//4%3
            if p%4==1:
                g[j] = OTHER
            elif p%4==2:
                g[j] *= -1
            else:
                g = [-OTHER, -1, 14]  # multiple simultaneous changes
        x = {i:rng.choice(SIGN) for i in range(1,9)}
        v = [vote(x,j) for j in g]
        threshold = 100+72*sorted(v)[1]+18*v[0]+6*rng.choice(SIGN)
        outcomes[p,t] = 1 if rng.randrange(200)<threshold else -1
        perm = [i*x[i] for i in x]
        rng.shuffle(perm)
        data[p,t] = [cell]+perm
    return data,outcomes


def lead(a):
    return min(i for i,value in enumerate(a) if value >= max(a)-1e-11)


class Record:
    def __init__(self,graph):
        self.g = list(graph)
        self.slot = 0
        self.dense = self.retry = False
        self.calls = 0
        self.epoch = -1
        self.reset(0)

    def reset(self,status):
        self.epoch += 1
        self.status = status
        self.score = [0.,0.,0.]
        self.log = []

    def fit(self):
        g = self.g.copy()
        available = set(range(1,9))
        if not self.dense:
            anchors = [j for i,j in enumerate(g) if i!=self.slot]
            for j in anchors:
                available.difference_update(EDGES[abs(j)])
            selected = [(x,y) for x,y in self.log if vote(x,anchors[0])!=vote(x,anchors[1])]
        else:
            selected = self.log
        for slot in range(3) if self.dense else [self.slot]:
            values = {}
            for i,j in itertools.combinations(sorted(available),2):
                e = EDGES.index((i,j))
                values[e] = sum(y*x[i]*x[j] for x,y in selected)
            best = min(values,key=lambda j:(-abs(values[j]),j))
            g[slot] = best if values[best]>=0 else -best
            available.difference_update(EDGES[best])
        return g

    def release(self,e,y,lr,stats):
        epoch,answer,code,x = e
        if self.epoch != epoch:
            stats['expired'] += 1
            return
        ok = int(y==answer)
        y = answer*(2*ok-1)
        if self.status==0:
            self.score = [max(0.,s+lr[code,ok,j]) for j,s in enumerate(self.score)]
            if max(self.score)>=9-1e-11:
                self.slot = lead(self.score)
                self.dense = self.retry
                stats['dense' if self.dense else 'sparse'] += 1
                self.reset(1)
        elif self.status==1:
            self.log.append((x,y))
            if len(self.log)==(128 if self.dense else 64):
                self.proposed = self.fit()
                if self.proposed == self.g:
                    self.retry = True
                    self.reset(0)
                else:
                    self.reset(2)
        else:
            self.log.append(None if not code else code==y)
            tested = [v for v in self.log if v is not None]
            if len(tested)==16 or len(self.log)==128:
                self.retry = len(tested)<16 or sum(tested)<12
                if not self.retry:
                    self.g = self.proposed
                    stats['adopt'] += 1
                self.reset(0)


def scalar(data,y,mode,lr,best):
    z = np.zeros_like(y,dtype=np.uint32)
    stats = dict(adopt=0,dense=0,sparse=0,expired=0)
    for p,rows in enumerate(data.tolist()):
        records = [Record(g) for g in INITIAL]
        seed = 73023+p
        queue = {}
        for t,row in enumerate(rows):
            if t in queue:
                old,event = queue.pop(t)
                old.release(event,int(y[p,t-2]),lr,stats)
            s = records[LOOKUP[row[0]]]
            idx = None
            if s.status==0 and mode==SELECT:
                s.calls += 1
                if s.calls%8:
                    idx = int(best[lead(s.score)])
                else:
                    seed ^= (seed<<13)&0xffffffff
                    seed ^= seed>>17
                    seed ^= (seed<<5)&0xffffffff
                    idx = seed%3
            x = {abs(k):(1 if k>0 else -1) for k in row[1:]}
            votes = [vote(x,e) for e in s.g]
            d = sorted(votes)[1]
            if s.status==0:
                if mode==FULL:
                    code = 7+next((j for j,v in enumerate(votes) if v!=d),3)
                else:
                    code = 1+2*idx+int(votes[idx]==d)
            else:
                code = 0
                if s.status==2:
                    maybe = sorted(vote(x,e) for e in s.proposed)[1]
                    if maybe!=d:
                        code = maybe
                d = next(v for i,v in enumerate(votes) if i!=s.slot)
            queue[t+2] = s,(s.epoch,d,code,x if s.status==1 else None)
            value = int(d>0)+2*s.status+sum((v+28)*2**(3+6*j) for j,v in enumerate(s.g))
            z[p,t] = value+((code+6)<<21)+(s.slot<<26)+(int(s.dense)<<28)
    return z,stats


def run():
    lr,best = channels()
    import sys
    sys.path.insert(0, str(ROOT.parents[2]/'extensions'/'discovery'/'src'))
    from clipr_discovery import diagnostic
    deployed,policy = diagnostic.channels()
    err = float(np.max(np.abs(lr-deployed)))
    assert err < 1e-12 and np.array_equal(best,policy)
    initial = np.array(INITIAL,np.int32)
    data,y = random_panel(12,1536)
    result = {'table_max_error':err}
    with tempfile.TemporaryDirectory() as d:
        so = Path(d)/'reference.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(ROOT/'kernel.cpp'),'-o',str(so)],check=True)
        scan = ctypes.CDLL(str(so)).scan
        v,k = ctypes.c_void_p,ctypes.c_int
        scan.argtypes = [v,k,v,v,v,k,k,k,v,v,v]
        scan.restype = None
        def cpp(mode,target,table=lr,selection=best):
            z = np.zeros_like(target,dtype=np.uint32)
            scan(initial.ctypes.data,2,LOOKUP.ctypes.data,data.ctypes.data,target.ctypes.data,
                 *target.shape,mode,table.ctypes.data,selection.ctypes.data,z.ctypes.data)
            return z
        for mode in [SELECT,FULL]:
            got = cpp(mode,y)
            assert np.array_equal(cpp(mode,y,deployed,policy),got)
            ref,stats = scalar(data,y,mode,lr,best)
            if not np.array_equal(got,ref):
                p,t = np.argwhere(got!=ref)[0]
                raise AssertionError((mode,p,t,got[p,t],ref[p,t]))
            assert min(stats.values())>0
            for t in [0,151,368,974,1534]:
                changed = y.copy()
                changed[:,t:] *= -1
                assert np.array_equal(cpp(mode,changed)[:,:t+2],got[:,:t+2])
            result[str(mode)] = dict(rows=y.size,prefix_tests=5,**stats)
    print(json.dumps(result,sort_keys=True))


if __name__=='__main__':
    run()
