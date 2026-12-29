"""Check the directional bias with independent scalar integration and sampling."""
import math
import numpy as np
from moment import analytic


def check():
    # Deterministic asymmetric singular values and no fitted bases.
    sigma=np.array([.8,.6])
    w=np.diag(sigma.tolist()+[0.]*6)
    g=np.random.default_rng(171)
    largest=0.
    for n in (2,6,12):
        moment=analytic(w,.7,n,128)
        xy=g.normal(size=(3,8192,n,2))
        x,y=xy[:2]
        products=(x*y).sum(1)/math.sqrt(n)
        scores=products@sigma
        truth=.7*np.sign(scores)
        estimated=(truth[:,None]*products).mean(0)
        gap=np.max(np.abs(np.diag(moment)[:2]-estimated))
        largest=max(gap,largest)
        assert np.all(gap < .04)
        assert moment[0,0]/.8 < moment[1,1]/.6
        # Independent evaluation by circle quadrature of conditional ratio.
        ts=(np.arange(10000)+.5)*math.pi/20000.
        u=np.sin(ts)**2
        mass=np.sin(2*ts)**(n-1)
        def ratio(r):
            q=mass/np.sqrt(u+(1-u)*r*r)
            return r*(q@(1-u))/(q@u)
        lo,hi=0.,1.
        for _ in range(44):
            mid=(lo+hi)/2
            if ratio(mid)<moment[1,1]/moment[0,0]:
                lo=mid
            else:
                hi=mid
        assert abs(mid-.75)<1.e-7
    print("bias, inversion and fresh sample checked",round(float(largest),6))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check()
