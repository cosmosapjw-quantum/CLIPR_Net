import unittest
from itertools import product, combinations
import numpy as np
from clipr_discovery import screen, Candidate, reachable


def oracle(x,z,y,d):
    groups=int(len(x)**.5)
    h=x.shape[-1]
    options=[]
    for block in range(len(x)):
        for i,j,s in product(range(h),range(h),(-1,1)):
            e=int((s*x[block,:,i]*z[block,:,j]!=y[block]).sum())
            if e<=d:
                options.append((e,block//groups*h+i,block%groups*h+j,s))
    if not options:
        return None
    e,i,j,s=min(options)
    return Candidate(i,j,s,e)


class Check(unittest.TestCase):
    def test_exhaustive(self):
        # Fix labels to +1 by flipping right signs, exhaustive over both columns.
        for data in product((-1,1),repeat=8):
            x,z=np.array(data).reshape(2,1,2,2)
            y=np.ones((1,2))
            self.assertEqual(screen(x,z,y).candidate,oracle(x,z,y,0))

    def test_exact(self):
        rng=np.random.default_rng(20261228)
        for rows in [1,2,3,7,13,32,60,63,64]:
            for d in sorted({0,(rows-1)//2,min((rows-1)//2,2)}):
                x,z=rng.choice([-1,1],(2,4,rows,4))
                y=rng.choice([-1,1],(4,rows))
                y[3]=-x[3,:,1]*z[3,:,2]
                y[3,:d]*=-1
                expect=oracle(x,z,y,d)
                for method in ('dense','bands','tiled'):
                    for cap in (1,262144):
                        a=screen(x,z,y,errors=d,method=method,max_hits=cap)
                        self.assertEqual(a.candidate,expect)
                        self.assertLessEqual(a.verified,a.pairs)

    def test_boundary(self):
        x=np.ones((1,8,3))
        y=x[:,:,0]
        self.assertEqual(screen(x,x,y,max_hits=1).fallback_blocks,1)
        for kw in ({'errors':4},{'errors':-1},{'errors':0.0},{'method':'any'},{'max_hits':0}):
            with self.assertRaises(ValueError):
                screen(x,x,y,**kw)
        for bad in (x*0,x*np.nan,x*np.inf,x.astype(bool),x[:0],x[0],np.repeat(x,2,0)):
            with self.assertRaises(ValueError):
                screen(bad,bad,y)
        self.assertIsNone(screen(x,x,np.array([[-1]+[1]*7])).candidate)

    def test_lazy(self):
        w=[1,.95,.8,.7]
        z=[.9,.7,0,0]
        seen=[]
        self.assertEqual(reachable(w,range(4),lambda i: seen.append(i) or z[i]),(0,1))
        self.assertEqual(seen,[0])
        self.assertEqual(reachable([2,2,2],[],lambda _:self.fail()),(0,))
        with self.assertRaises(ValueError):
            reachable(w,range(4),lambda i:float('nan'))

    def test_all_subsets(self):
        rng=np.random.default_rng(86)
        for _ in range(200):
            w=rng.integers(-1,3,size=5).tolist()
            z=rng.integers(-2,4,size=5).tolist()
            eligible=np.flatnonzero(rng.integers(0,2,size=5)).tolist()
            b=w.index(max(w))
            wins=set()
            for k in range(len(eligible)+1):
                for subset in combinations(eligible,k):
                    wins.add(max(range(5),key=lambda i:(
                        min(z[i],w[i]) if i in subset else w[i],i==b,-i)))
            self.assertSetEqual(wins,set(reachable(w,eligible,z.__getitem__)))

    def test_fit(self):
        from clipr_discovery.model import fit
        from clipr_discovery.trial import release
        x=np.ones((1,5,1),dtype=int)
        y=np.array([[1,-1,-1,-1,-1]])
        answer=np.array([[1,-1,1,1,-1]])
        for lag in [0,2,8]:
            self.assertTrue((release(answer,y,lag)==y).all())
        res,net=fit(x,x,y,errors=1)
        self.assertEqual(res.candidate,Candidate(0,0,-1,1))
        self.assertAlmostEqual(float(net.scale.detach()),-.6,places=6)
        self.assertEqual(net.predict([1,-1],[1,1]).tolist(),[-1,1])

    def test_reversed_and_stop(self):
        from clipr_discovery.model import fit
        x = np.ones((1, 7, 2), dtype=float)
        y = -x[...,0]
        r, model = fit(x[:,::-1], x[:,::-1], y[:,::-1])
        self.assertEqual(r.candidate, Candidate(0, 0, -1, 0))
        self.assertEqual(model.predict(np.array([1.,-1.])[::-1], [1,1]).tolist(), [1,-1])
        def stop():
            raise TimeoutError
        for mode in ('tiled','bands','dense'):
            with self.assertRaises(TimeoutError):
                screen(x, x, y, method=mode, check=stop)

    def test_delayed_controls(self):
        from clipr_discovery.trial import run
        for name in ('stable','absent','reverse'):
            a=run(381,K=64,h=32,rows=48,errors=0,noise=0,condition=name)
            self.assertEqual(a['accepted'],name=='stable')
            self.assertEqual(a['discovery_reads'],12288)
            if name=='stable':
                self.assertEqual(a['wins'],512)
            if name=='reverse':
                self.assertTrue(a['oriented'])
                self.assertEqual(a['confirmed'],0)


if __name__=="__main__":
    unittest.main()
