"""Independent receipt replay, exact controls and adversarial checks."""
import gzip
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import unittest
import numpy as np

if __package__:
    from . import challenge as c
else:
    import challenge as c


D=Path(__file__).resolve().parent


def replay(data):
    # Use integer arithmetic for thrice the centered reward and exact
    # variance increments. Compare a direct log wealth threshold.
    seq=[s.split(',') for s in data.decode().splitlines()]
    if len(seq)!=9600:
        raise ValueError('wrong horizon')
    signal=state=last=floor=0
    trace=[]
    totals=[0]
    variances=[0]
    for t in range(9608):
        if t>=8:
            n=t-7
            j,nom,p,a,y=seq[n-1]
            a,y=int(a),int(y)
            p=F(p)
            if (int(j)!=n-1 or a not in (0,1) or y not in (0,1) or int(nom) not in (2,3)):
                raise ValueError('bad receipt')
            gain=F(3*(2*a-1)*(2*y-1),2)/(p if a else 1-p)
            if gain.denominator!=1:
                raise ValueError('invalid gain')
            totals.append(totals[-1]+gain.numerator)
            variances.append(variances[-1]+(1 if p==F(1,2) else 4))
            if n%64==0:
                signal=0
                first=None
                for k in reversed(range(floor,n,256)):
                    q=256+variances[n]-variances[k]
                    s=(totals[n]-totals[k])/3.
                    ratio=math.log(256/q)*.5+s*s/(2*q)
                    if ratio>math.log(38/.05):
                        signal=1 if s>0 else -1
                        first=k
                        break
                if signal:
                    last=n
                    floor=first
                if signal or n-last>=2048:
                    if state!=signal:
                        trace.append([n,state,signal,first])
                    state=signal
        if t<9600 and F(seq[t][2])!=F(2+state,4):
            raise ValueError('probability changed or chronology wrong')
    return trace


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=json.loads((D/'evidence.json').read_text())

    def test_range_and_exact_mean(self):
        self.assertEqual(c.exact(),[['1/20','-23/100']]*2)
        for p in [F(i,10) for i in range(1,10)]:
            for m0,m1 in product([F(0),F(1,4),F(1,2),F(1)],repeat=2):
                z=[c.dual(a,y,p,m1,m0) for a,y in product((0,1),repeat=2)]
                self.assertGreaterEqual(max(z)-min(z),c.width(p))
                if m0==m1==F(1,2):
                    self.assertEqual(max(z)-min(z),c.width(p))
        for bad in (0,1,-.1,math.nan):
            with self.assertRaises(ValueError):
                c.dual(0,0,bad)

    def test_gaussian_mixture(self):
        x=np.linspace(-2,2,65537)
        for s,v in [(5.,7.),(1.,2.),(-2.,5.)]:
            r=16.
            h=np.exp(x*s-(r+v)*x*x/2)*math.sqrt(r/(2*math.pi))
            integral=(h.sum()-.5*(h[0]+h[-1]))*(x[1]-x[0])
            self.assertAlmostEqual(integral,math.sqrt(r/(r+v))*math.exp(s*s/(2*(r+v))),places=10)

    def test_all_128_observable_scenes(self):
        bits=np.array(list(product((-1.,1.),repeat=7)))
        u=bits[:,0:1]
        x=bits[:,1:].copy()
        z=x[:,0]*x[:,1]
        x[:,0]=.8*u[:,0]+.6*x[:,0]
        np.testing.assert_allclose((x[:,0]-.8*u[:,0])*x[:,1]/.6,z)
        for f in self.e['fits']:
            pred=c.nominate(f,u,x)
            for k in ['adjusted_pair','complete_quadratic']:
                np.testing.assert_array_equal(pred[k],z)
            for k in ['raw_single','adjusted_single','raw_pair']:
                self.assertEqual(np.sum(pred[k]==z),64)

    def test_first_trace_both_worlds(self):
        for i,name in enumerate(['null','switch']):
            r=self.e['rows'][i]
            data=gzip.decompress((D/(name+'.csv.gz')).read_bytes())
            self.assertEqual(sha256(data).hexdigest(),r['receipts_sha256'])
            self.assertEqual(replay(data),r['changes'])
            with self.assertRaises(ValueError):
                replay(data.replace(b',0.5,',b',0.75,',1))
            with self.assertRaises(ValueError):
                replay(data.split(b'\n',1)[1])

    def test_coverage_identity(self):
        n=0
        for trial in self.e['rows']:
            self.assertEqual(trial['inspected'],2888)
            self.assertEqual(trial['covered'],trial['max_error_over_bound']<=1)
            self.assertEqual(sum(trial['states']),9600)
            n+=1
        self.assertEqual(n,128)
        self.assertEqual(c.summary(self.e['rows']),self.e['summary'])

    def test_retirement(self):
        for r in self.e['rows']:
            starts=[x[3] for x in r['changes'] if x[3] is not None]
            self.assertEqual(starts,sorted(starts))
        self.assertTrue(any(len(r['changes'])>3 for r in self.e['initial_rows']))
        self.assertEqual(c.summary(self.e['initial_rows']),self.e['initial_summary'])

    def test_direct_policy_collapses_without_overlap(self):
        with self.assertRaises(ValueError):
            c.fit(np.zeros((5,1)),np.eye(5,6),np.ones(5))
        with self.assertRaises(ValueError):
            c.fit(np.ones((5,1)),np.zeros((5,6)),np.ones(5))

    def test_fresh_nonoverlap_and_rollback(self):
        d=json.loads((D/"fresh.json").read_text())
        a=d["rows"]["unrestricted"]
        b=d["rows"]["retired"]
        self.assertEqual(len(a),64)
        self.assertEqual(len(b),64)
        self.assertEqual(len({r["seed"] for r in a}),64)
        self.assertTrue(set(c.SEEDS).isdisjoint({r["seed"] for r in a}))
        count=0
        for r,g in zip(a,b):
            self.assertEqual(r["seed"],g["seed"])
            self.assertEqual([m[2] for m in g["changes"]],[1,-1,1])
            self.assertTrue(r["covered"] and g["covered"])
            self.assertFalse(r["prefix_ever_negative"] or g["prefix_ever_negative"])
            if len(r["changes"])>3:
                count+=1
                self.assertTrue(any(y[3]<x[3] for x,y in zip(r["changes"],r["changes"][1:])))
        self.assertEqual(count,8)

    def test_moving_average_bias_sharp(self):
        # Across a length-n window, a linear trend attains the Lipschitz bound.
        for n in (1,2,4,64):
            for d in (0,1,8):
                slope=.001
                self.assertAlmostEqual(slope*(n+d)-np.mean(slope*np.arange(1,n+1)),
                                       slope*(d+(n-1)/2))


if __name__=='__main__':
    unittest.main()
